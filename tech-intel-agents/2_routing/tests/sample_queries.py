"""Sample test queries covering all 5 routes in Tech Query Router."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python tests/sample_queries.py` from 2_routing/.
_ROUTING_DIR = Path(__file__).resolve().parent.parent
if str(_ROUTING_DIR) not in sys.path:
    sys.path.insert(0, str(_ROUTING_DIR))

from main import process_query  # noqa: E402

SAMPLE_QUERIES: list[dict[str, str]] = [
    {
        "expected_route": "company_profile",
        "query": "Tell me about Anthropic: who founded it, what products do they make, and what is their business model?",
    },
    {
        "expected_route": "latest_news",
        "query": "What is the latest news on OpenAI this week?",
    },
    {
        "expected_route": "financials",
        "query": "What is Databricks' current valuation, revenue, and latest funding round?",
    },
    {
        "expected_route": "product_comparison",
        "query": "Compare Cursor vs GitHub Copilot for software development.",
    },
    {
        "expected_route": "general_tech",
        "query": "How does retrieval-augmented generation (RAG) reduce LLM hallucinations?",
    },
    {
        "expected_route": "general_tech",
        "query": "Explain the difference between TCP and UDP in simple terms.",
    },
]


if __name__ == "__main__":
    for idx, item in enumerate(SAMPLE_QUERIES, start=1):
        print(f"\n=== Sample {idx} (expected: {item['expected_route']}) ===")
        process_query(item["query"])
