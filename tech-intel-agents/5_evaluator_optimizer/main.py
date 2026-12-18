"""Summary Improver — Evaluator-Optimizer Pattern."""

import argparse, json, os, re, time
from pathlib import Path
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from tavily import TavilyClient
load_dotenv()
FAST_MODEL = os.getenv("FAST_MODEL", "llama-3.1-8b-instant")
STRONG_MODEL = os.getenv("STRONG_MODEL", "llama-3.3-70b-versatile")
MAX_ITERATIONS = 4
console, client = Console(), Groq(api_key=os.getenv("GROQ_API_KEY"))

# Separated Generator & Evaluator prompt constants
GENERATOR_PROMPT = "Write a crisp, factual ~150-word summary (130-165 words) strictly supported by the sources."
REVISION_PROMPT = "Revise the draft to fix ALL evaluator feedback while staying ~150 words and strictly faithful to the sources."
EVALUATOR_PROMPT = (
    "Score the draft 1-10 on accuracy (supported by sources), clarity, brevity (~150 words), and overall. "
    'Return ONLY JSON: {"accuracy": int, "clarity": int, "brevity": int, "overall": int, '
    '"passed": bool, "feedback": ["specific actionable issue"]}. passed = (overall >= 8 and accuracy >= 8).'
)
def llm(prompt: str, system: str = "", model: str = STRONG_MODEL, temp: float = 0.3, json_mode: bool = False):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    kw = {"model": model, "messages": msgs, "temperature": temp, **({"response_format": {"type": "json_object"}} if json_mode else {})}
    for i in range(3):
        try:
            raw = client.chat.completions.create(**kw).choices[0].message.content or ""
            return json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip())) if json_mode else raw
        except RateLimitError:
            if i == 2: raise
            time.sleep(2 ** i)
        except (json.JSONDecodeError, BadRequestError):
            if not json_mode: raise
            kw.pop("response_format", None)
            raw = client.chat.completions.create(**kw).choices[0].message.content or ""
            return json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))


def web_search(query: str, max_results: int = 5) -> str:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if key:
        rows = [{"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
                for r in TavilyClient(api_key=key).search(query, max_results=max_results).get("results", [])]
    else:
        try:
            rows = [{"title": r.get("title", ""), "url": r.get("href", ""), "content": r.get("body", "")}
                    for r in DDGS().text(query, max_results=max_results)]
        except DDGSException:
            rows = []
    return "\n\n".join(f"[{i}] {r['title']}\nURL: {r['url']}\n{r['content']}" for i, r in enumerate(rows, 1))
def run_evaluator_optimizer(topic: str) -> None:
    console.rule(f"[bold cyan]Summary Improver: {topic}[/bold cyan]")
    sources = web_search(topic, 5)
    records, draft, feedback = [], None, None

    for i in range(1, MAX_ITERATIONS + 1):
        if draft is None:
            draft = llm(f"Topic: {topic}\n\nSources:\n{sources}", GENERATOR_PROMPT, STRONG_MODEL).strip()
        else:
            fb = "\n".join(f"- {x}" for x in (feedback or []))
            draft = llm(f"Topic: {topic}\n\nSources:\n{sources}\n\nDraft:\n{draft}\n\nFeedback:\n{fb}", REVISION_PROMPT, STRONG_MODEL).strip()

        raw = llm(f"Topic: {topic} ({len(draft.split())} words)\n\nSources:\n{sources}\n\nDraft:\n{draft}", EVALUATOR_PROMPT, FAST_MODEL, 0.0, True)
        sc = {k: max(1, min(10, int(round(float(raw.get(k, 1)))))) for k in ("accuracy", "clarity", "brevity", "overall")}
        passed = sc["overall"] >= 8 and sc["accuracy"] >= 8
        feedback = [str(x).strip() for x in (raw.get("feedback") or []) if str(x).strip()]
        records.append({"iter": i, "words": len(draft.split()), "draft": draft, **sc, "passed": passed, "feedback": feedback})

        console.print(Panel(f"[bold]Draft ({len(draft.split())}w):[/bold]\n{draft}\n\n[bold]Scores:[/bold] Acc={sc['accuracy']} Clar={sc['clarity']} Brev={sc['brevity']} Overall={sc['overall']} Passed={passed}\n[bold]Feedback:[/bold] {feedback or 'None'}",
            title=f"Iteration {i}/{MAX_ITERATIONS}", border_style="green" if passed else "yellow"))
        if passed: break

    tbl = Table(title="Score Progression", show_lines=True)
    for col in ("Iter", "Words", "Accuracy", "Clarity", "Brevity", "Overall", "Passed"): tbl.add_column(col, justify="center")
    for r in records: tbl.add_row(str(r["iter"]), str(r["words"]), str(r["accuracy"]), str(r["clarity"]), str(r["brevity"]), str(r["overall"]), "Yes" if r["passed"] else "No")
    console.print(tbl)

    best = records[-1] if records[-1]["passed"] else max(records, key=lambda r: (r["overall"], r["accuracy"]))
    if not records[-1]["passed"]:
        console.print(f"[yellow]Max iterations ({MAX_ITERATIONS}) reached; returning best draft (Iter {best['iter']}, overall={best['overall']}).[/yellow]")

    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", topic.lower()).strip("_")
    s_path, l_path = out_dir / f"{slug}_summary.md", out_dir / f"{slug}_iterations.md"
    s_path.write_text(f"# {topic}\n\n{best['draft']}\n", encoding="utf-8")
    l_path.write_text("\n\n".join(f"## Iter {r['iter']} (Overall {r['overall']}/10)\n{r['draft']}\nFeedback: {r['feedback']}" for r in records), encoding="utf-8")
    console.print(Panel(Markdown(s_path.read_text(encoding="utf-8")), title="Final Summary", border_style="green"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("topic")
    run_evaluator_optimizer(p.parse_args().topic)
