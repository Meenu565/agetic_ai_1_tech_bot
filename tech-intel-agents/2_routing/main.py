"""Tech Query Router — Routing Pattern."""

import json, os, re, time
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from tavily import TavilyClient

load_dotenv()
FAST_MODEL = os.getenv("FAST_MODEL", "llama-3.1-8b-instant")
STRONG_MODEL = os.getenv("STRONG_MODEL", "llama-3.3-70b-versatile")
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


def _search_handler(q: str, sq: str, sys_p: str, temp: float = 0.3) -> tuple[str, list[str]]:
    ctx, urls = web_search(sq, 5)
    return llm(f"Question: {q}\n\nSources:\n{ctx}", sys_p, STRONG_MODEL, temp), urls

def handle_company_profile(q: str) -> tuple[str, list[str]]:
    return _search_handler(q, f"{q} founders products funding business model", "Summarize founders, products, funding, and business model.")

def handle_latest_news(q: str) -> tuple[str, list[str]]:
    return _search_handler(q, f"{q} latest news 2026", "Write a concise, dated bullet summary of the latest news.")

def handle_financials(q: str) -> tuple[str, list[str]]:
    return _search_handler(q, f"{q} revenue valuation funding rounds", "Summarize revenue, valuation, and funding. Note that data may be outdated.", 0.2)

def handle_product_comparison(q: str) -> tuple[str, list[str]]:
    pair = llm(q, 'Return JSON {"product_a": "...", "product_b": "..."}', FAST_MODEL, 0.0, True)
    a, b = str(pair.get("product_a", "")).strip(), str(pair.get("product_b", "")).strip()
    ctx1, u1 = web_search(f"{a} features pricing" if a else q, 3)
    ctx2, u2 = web_search(f"{b} features pricing" if b else q, 3)
    ans = llm(f"Question: {q}\n\n{ctx1}\n\n{ctx2}", "Produce a Markdown comparison table for both products.", STRONG_MODEL)
    return ans, list(dict.fromkeys(u1 + u2))

def handle_general_tech(q: str) -> tuple[str, list[str]]:
    return llm(q, "Answer clearly and concisely using your own knowledge.", STRONG_MODEL), []


# ROUTE TABLE: route name -> handler function (adding a route is one line)
ROUTES = {"company_profile": handle_company_profile, "latest_news": handle_latest_news, "financials": handle_financials,
          "product_comparison": handle_product_comparison, "general_tech": handle_general_tech}


def process_query(query: str) -> dict:
    res = llm(query, f"Classify into ONE of: {', '.join(ROUTES)}. Return JSON: {{route, confidence (0-1), reason}}.", FAST_MODEL, 0.0, True)
    route, conf, reason = str(res.get("route", "general_tech")).strip(), float(res.get("confidence", 0.0) or 0.0), str(res.get("reason", ""))
    if route not in ROUTES or conf < 0.6:
        route, reason = "general_tech", f"Fallback to general_tech (conf={conf:.2f}): {reason}"
    answer, urls = ROUTES[route](query)
    console.print(Panel(f"[cyan]Route:[/cyan] {route}  [yellow]Conf:[/yellow] {conf:.2f}\n[green]Why:[/green] {reason}", title="Routing Decision"))
    console.print(Markdown(answer))
    if urls:
        console.print("\n[bold]Sources:[/bold]\n" + "\n".join(f"  - {u}" for u in urls))
    return {"route": route, "confidence": conf, "reason": reason, "answer": answer, "urls": urls}


if __name__ == "__main__":
    console.print("[bold cyan]Tech Query Router[/bold cyan] — type a question or 'exit' to quit.\n")
    while (q := console.input("[bold yellow]Query>[/bold yellow] ").strip()).lower() not in {"exit", "quit"}:
        if q: process_query(q)
    console.print("Goodbye!")
