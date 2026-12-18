"""Company Multi-Angle Analyzer — Parallelization Pattern (Sectioning)."""

import argparse, asyncio, os, re, time
from pathlib import Path
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from groq import AsyncGroq, RateLimitError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from tavily import TavilyClient

load_dotenv()
FAST_MODEL = os.getenv("FAST_MODEL", "llama-3.1-8b-instant")
STRONG_MODEL = os.getenv("STRONG_MODEL", "llama-3.3-70b-versatile")
console, client = Console(), AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

async def allm(prompt: str, system: str = "", model: str = STRONG_MODEL) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    for i in range(3):
        try:
            return (await client.chat.completions.create(model=model, messages=msgs, temperature=0.3)).choices[0].message.content or ""
        except RateLimitError:
            if i == 2: raise
            await asyncio.sleep(2 ** i)
    return ""


def web_search(query: str, max_results: int = 5) -> tuple[str, list[str]]:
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


async def _worker(name: str, query: str, sys_p: str, company: str) -> dict:
    t0 = time.perf_counter()
    try:
        ctx, urls = await asyncio.to_thread(web_search, query, 5)
        md = (await allm(f"Company: {company}\n\n{ctx}", sys_p, FAST_MODEL)).strip()
        dt = time.perf_counter() - t0
        console.print(Panel(f"[green]Done in {dt:.2f}s[/green] | {md[:150]}...", title=f"Worker: {name}", border_style="blue"))
        return {"name": name, "md": md, "urls": urls, "time": dt, "error": None}
    except Exception as exc:
        dt = time.perf_counter() - t0
        console.print(Panel(f"[red]Failed in {dt:.2f}s:[/red] {exc}", title=f"Worker: {name}", border_style="red"))
        return {"name": name, "md": "", "urls": [], "time": dt, "error": str(exc)}

async def products_worker(c: str) -> dict:
    return await _worker("Products & Tech Stack", f"{c} products services tech stack", "Summarize core products, services, and tech stack in Markdown.", c)

async def financials_worker(c: str) -> dict:
    return await _worker("Financials & Funding", f"{c} revenue funding valuation", "Summarize revenue, funding rounds, and valuation in Markdown.", c)

async def competitors_worker(c: str) -> dict:
    return await _worker("Competitors & Positioning", f"{c} top competitors market positioning", "List top 3-5 competitors and positioning in Markdown.", c)

async def news_worker(c: str) -> dict:
    return await _worker("Recent News (30 Days)", f"{c} latest news December 2026", "Summarize notable news from the last 30 days in Markdown.", c)

async def run_parallel(company: str) -> None:
    console.rule(f"[bold cyan]Company Multi-Angle Analyzer: {company}[/bold cyan]")
    # PARALLEL FAN-OUT: Run all 4 independent workers concurrently
    t0 = time.perf_counter()
    results = await asyncio.gather(products_worker(company), financials_worker(company), competitors_worker(company), news_worker(company))
    wall = time.perf_counter() - t0

    w_sum = sum(r["time"] for r in results)
    timing = f"Parallel wall-clock: {wall:.2f}s | Sum of workers: {w_sum:.2f}s | Speedup: {w_sum / max(wall, 1e-6):.2f}x"
    console.print(Panel(timing, title="Parallel Execution Timing", border_style="green"))

    # FAN-IN: Aggregate sections into one brief, flagging contradictions or missing sections
    missing = [f"{r['name']} ({r['error']})" for r in results if r["error"]]
    urls = list(dict.fromkeys(u for r in results for u in r["urls"]))
    sections = "\n\n".join(f"### {r['name']}\n{r['md'] or '[MISSING: ' + str(r['error']) + ']'}" for r in results)
    sys_p = "Merge into a Markdown brief with title, '## Executive Summary', '## Contradictions & Data Gaps' (note any contradictions or missing sections), and '## Sources'."
    brief = (await allm(f"Company: {company}\nMissing: {', '.join(missing) or 'None'}\n\n{sections}\n\nSources:\n" + "\n".join(f"- {u}" for u in urls), sys_p, STRONG_MODEL)).strip()

    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{re.sub(r'[^a-zA-Z0-9]+', '_', company.lower()).strip('_')}_brief.md"
    out.write_text(brief, encoding="utf-8")
    console.print(Markdown(brief))
    console.print(f"[green]Saved brief to {out} ({timing})[/green]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("company")
    asyncio.run(run_parallel(p.parse_args().company))
