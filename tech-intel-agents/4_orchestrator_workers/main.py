"""Tech Trend Report Writer — Orchestrator-Workers Pattern.

Unlike Parallelization (hardcoded subtasks), the Orchestrator LLM decides the
report's sections and search queries dynamically at runtime, delegates them to
concurrent workers, and then synthesizes the final report.
"""

import argparse, asyncio, json, os, re
from pathlib import Path
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from groq import AsyncGroq, BadRequestError, RateLimitError
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from tavily import TavilyClient

load_dotenv()
FAST_MODEL = os.getenv("FAST_MODEL", "llama-3.1-8b-instant")
STRONG_MODEL = os.getenv("STRONG_MODEL", "llama-3.3-70b-versatile")
console, client = Console(), AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

async def allm(prompt: str, system: str = "", model: str = STRONG_MODEL, json_mode: bool = False):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    kw = {"model": model, "messages": msgs, "temperature": 0.3, **({"response_format": {"type": "json_object"}} if json_mode else {})}
    for i in range(3):
        try:
            raw = (await client.chat.completions.create(**kw)).choices[0].message.content or ""
            return json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip())) if json_mode else raw
        except RateLimitError:
            if i == 2: raise
            await asyncio.sleep(2 ** i)
        except (json.JSONDecodeError, BadRequestError):
            if not json_mode: raise
            kw.pop("response_format", None)
            raw = (await client.chat.completions.create(**kw)).choices[0].message.content or ""
            return json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))


def web_search(query: str, max_results: int = 4) -> tuple[str, list[str]]:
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
    ctx = "\n\n".join(f"[{i}] {r['title']}\nURL: {r['url']}\n{r['content']}" for i, r in enumerate(rows, 1))
    return ctx, list(dict.fromkeys(r["url"] for r in rows if r["url"]))

def _validate_plan(raw: object) -> list[dict]:
    secs = raw.get("sections") if isinstance(raw, dict) else None
    if not isinstance(secs, list) or not (3 <= len(secs) <= 6) or any(not (s.get("title") and s.get("goal") and s.get("search_queries")) for s in secs):
        raise ValueError("Plan must have 3-6 sections with title, goal, and search_queries.")
    return secs

async def run_worker(topic: str, sec: dict) -> dict:
    res = await asyncio.gather(*(asyncio.to_thread(web_search, q, 3) for q in sec["search_queries"]))
    ctx = "\n\n".join(c for c, _ in res)
    urls = list(dict.fromkeys(u for _, us in res for u in us))
    sys_p = "Write ONE section (150-250 words) with inline Markdown links [Source](url). No intro/conclusion."
    body = (await allm(f"Topic: {topic}\nSection: {sec['title']}\nGoal: {sec['goal']}\n\n{ctx}", sys_p, FAST_MODEL)).strip()
    return {"title": sec["title"], "body": body, "urls": urls}

async def run_orchestrator_workers(topic: str) -> None:
    console.rule(f"[bold cyan]Tech Trend Report Writer: {topic}[/bold cyan]")
    ctx, _ = await asyncio.to_thread(web_search, topic, 4)
    plan_sys = 'Plan 3-6 tailored sections. Return JSON: {"sections": [{"title": "...", "goal": "...", "search_queries": ["..."]}]}'
    try:
        sections = _validate_plan(await allm(f"Topic: {topic}\n\n{ctx}", plan_sys, STRONG_MODEL, True))
    except ValueError as err:
        sections = _validate_plan(await allm(f"Topic: {topic}\nFix: {err}\n\n{ctx}", plan_sys, STRONG_MODEL, True))

    tbl = Table(title=f"Orchestrator Plan: {topic}", show_lines=True)
    for col in ("#", "Title", "Goal", "Queries"): tbl.add_column(col)
    for i, s in enumerate(sections, 1): tbl.add_row(str(i), s["title"], s["goal"], "\n".join(s["search_queries"]))
    console.print(tbl)

    written = await asyncio.gather(*(run_worker(topic, s) for s in sections))
    urls = list(dict.fromkeys(u for w in written for u in w["urls"]))[:15]
    body = "\n\n".join(f"## {w['title']}\n{w['body']}" for w in written)
    synth_sys = "Assemble a Markdown report with `# Title`, `## Introduction`, `## Key Takeaways` (bullets), all sections, `## Conclusion`, and `## References`."
    report = (await allm(f"Topic: {topic}\n\n{body}\n\nRefs:\n" + "\n".join(f"- {u}" for u in urls), synth_sys, STRONG_MODEL)).strip()

    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{re.sub(r'[^a-zA-Z0-9]+', '_', topic.lower()).strip('_')}_report.md"
    out.write_text(report, encoding="utf-8")
    console.print(Markdown(report))
    console.print(f"[green]Saved report ({len(written)} sections) to {out}[/green]")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("topic")
    asyncio.run(run_orchestrator_workers(p.parse_args().topic))
