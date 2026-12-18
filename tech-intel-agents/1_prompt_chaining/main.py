"""Tech News Digest Builder — Prompt Chaining Pattern."""

import argparse, json, os, re, time
from datetime import date
from pathlib import Path
import feedparser
from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError
from rich.console import Console
from rich.panel import Panel

load_dotenv()
FAST_MODEL = os.getenv("FAST_MODEL", "llama-3.1-8b-instant")
STRONG_MODEL = os.getenv("STRONG_MODEL", "llama-3.3-70b-versatile")
FEEDS = ["https://techcrunch.com/feed/", "https://www.theverge.com/rss/index.xml",
         "https://feeds.arstechnica.com/arstechnica/index", "https://news.ycombinator.com/rss"]
console, client = Console(), Groq(api_key=os.getenv("GROQ_API_KEY"))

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


def log_step(name: str, inp: str, out: str) -> None:
    console.print(Panel(f"[yellow]Input:[/yellow] {inp}\n[green]Output:[/green] {out}", title=name, border_style="blue"))

def step_fetch(limit: int) -> list[dict]:
    items = []
    for url in FEEDS:
        parsed = feedparser.parse(url)
        src = parsed.feed.get("title", url)
        for e in parsed.get("entries", [])[:limit]:
            summary = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", e.get("summary") or e.get("description") or "")).strip()
            items.append({"title": e.get("title", ""), "link": e.get("link", ""), "summary": summary,
                          "published": e.get("published") or e.get("updated") or "", "source": src})
    log_step("Step 1: FETCH", f"{len(FEEDS)} feeds, limit={limit}", f"Fetched {len(items)} articles")
    return items

def step_extract(articles: list[dict], today: str) -> list[dict]:
    sys_p = "Return JSON: {headline, company, key_fact, category, is_tech (bool), is_recent (bool, within 7 days)}."
    out = []
    for a in articles:
        d = llm(f"Today: {today}\nPublished: {a['published']}\nTitle: {a['title']}\nSummary: {a['summary']}", sys_p, FAST_MODEL, 0.1, True)
        if isinstance(d, dict):
            out.append({**d, "link": a["link"], "source": a["source"]})
    log_step("Step 2: EXTRACT", f"{len(articles)} articles", f"Extracted {len(out)} JSON records")
    return out

def step_gate(items: list[dict]) -> list[dict]:
    """GATE: Drop non-tech or stale items; stop if fewer than 3 survive."""
    kept = [x for x in items if x.get("is_tech") and x.get("is_recent")]
    log_step("Step 3: GATE", f"{len(items)} items (min=3)", f"{len(kept)} survived, {len(items)-len(kept)} dropped")
    return kept

def step_summarize(items: list[dict]) -> list[dict]:
    out = [{**i, "summary2": llm(f"{i.get('headline')} | {i.get('company')} | {i.get('key_fact')}",
           "Write exactly 2 informative sentences summarizing this tech news item.").strip()} for i in items]
    log_step("Step 4: SUMMARIZE", f"{len(items)} items", f"Generated {len(out)} summaries")
    return out

def step_newsletter(items: list[dict], today: str) -> str:
    body = "\n\n".join(f"- {i.get('headline')} [{i.get('category')}] ({i.get('source')}: {i.get('link')})\n  {i.get('summary2')}" for i in items)
    md = llm(f"Date: {today}\n\n{body}", "Write a daily Markdown newsletter with a title, '## Top Story', and category sections with links.", STRONG_MODEL, 0.4).strip()
    log_step("Step 5: NEWSLETTER", f"{len(items)} stories", f"Markdown newsletter ({len(md)} chars)")
    return md

def run_chain(limit: int = 5) -> None:
    today = date.today().isoformat()
    console.rule("[bold cyan]Tech News Digest Builder (Prompt Chaining)[/bold cyan]")
    # CHAIN: Fetch -> Extract -> Gate -> Summarize -> Newsletter
    articles = step_fetch(limit)
    extracted = step_extract(articles, today)       # HAND-OFF 1 -> 2
    survivors = step_gate(extracted)                # HAND-OFF 2 -> 3 (GATE)
    if len(survivors) < 3:
        console.print(f"[red]Gate stopped chain: only {len(survivors)} items survived (min 3).[/red]")
        return
    md = step_newsletter(step_summarize(survivors), today)  # HAND-OFF 3 -> 4 -> 5
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"digest_{today}.md"
    out.write_text(md, encoding="utf-8")
    console.print(f"[green]Saved digest ({len(survivors)} stories) to {out}[/green]")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=5)
    run_chain(p.parse_args().limit)
