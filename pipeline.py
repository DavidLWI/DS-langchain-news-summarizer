"""LangChain pipeline: news fetching, summarization, and per-article chat."""

import json
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def _get_llm(**kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Credibility scoring (domain-based, no LLM call)
# ---------------------------------------------------------------------------

_CREDIBILITY: dict[str, int] = {
    "reuters.com": 95, "apnews.com": 95,
    "bloomberg.com": 92, "ft.com": 92,
    "wsj.com": 90, "economist.com": 90,
    "nytimes.com": 88, "washingtonpost.com": 87,
    "bbc.com": 87, "bbc.co.uk": 87,
    "cnbc.com": 82, "marketwatch.com": 80,
    "thestreet.com": 75, "barrons.com": 82,
    "fortune.com": 75, "businessinsider.com": 72,
    "yahoofinance.com": 68, "finance.yahoo.com": 68,
    "seekingalpha.com": 62, "investing.com": 65,
    "zerohedge.com": 40, "reddit.com": 35,
    "x.com": 35, "twitter.com": 35,
}

def credibility_score(url: str) -> int:
    """Return credibility score 0-100 for a URL's domain."""
    try:
        domain = urlparse(url).netloc.lstrip("www.")
        # Try full domain, then parent domain
        return _CREDIBILITY.get(domain) or _CREDIBILITY.get(
            ".".join(domain.split(".")[-2:]), 55
        )
    except Exception:
        return 55


# ---------------------------------------------------------------------------
# News fetching: Tavily (preferred) → DuckDuckGo fallback
# ---------------------------------------------------------------------------

_CATEGORY_QUERIES: dict[str, str] = {
    "US Trading News": "US stock market Wall Street Fed economy",
    "Technology News": "technology news",
    "World News": "world news breaking international",
}


def _fetch_with_tavily(query: str, max_results: int = 8) -> list[dict]:
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    resp = client.search(query, max_results=max_results, topic="news", search_depth="advanced", time_range="day")
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
        for r in resp.get("results", [])
    ]


def _fetch_with_ddg(query: str, max_results: int = 8) -> list[dict]:
    from ddgs import DDGS

    def _parse(r):
        return {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("body", "")}

    with DDGS() as ddgs:
        for timelimit in ("d", "w", None):
            try:
                results = [_parse(r) for r in ddgs.news(query, max_results=max_results, timelimit=timelimit)]
                if results:
                    return results
            except Exception:
                continue
    return []


def fetch_news(category: str, custom_query: str = "") -> list[dict]:
    """Fetch raw news results for a category. Returns list of {title, url, content}."""
    query = custom_query if custom_query else _CATEGORY_QUERIES.get(category, category + " news today 2026")
    use_tavily = bool(os.environ.get("TAVILY_API_KEY"))
    try:
        return _fetch_with_tavily(query) if use_tavily else _fetch_with_ddg(query)
    except Exception:
        # Fallback to DDG if Tavily fails
        return _fetch_with_ddg(query)


# ---------------------------------------------------------------------------
# Summarization: one DeepSeek call per article
# ---------------------------------------------------------------------------

_SUMMARY_INSTRUCTION = {
    "concise": "Write a concise 3-5 sentence summary covering who, what, and why it matters.",
    "beginner": (
        "Explain this news for a reader with zero background knowledge. "
        "Define any technical terms or jargon. Introduce the key players and why they matter. "
        "Explain the broader context and why this development is significant. Write 6-9 sentences."
    ),
}

_SUMMARIZE_PROMPT = """\
You are a news analyst. Summarize the following news article for a reader interested in {category}.

Title: {title}
URL: {url}
Content: {content}

Respond ONLY with valid JSON (no markdown, no code fences). All text values must be written in {language}:
{{
  "summary": "<{instruction}>",
  "sentiment": "<positive|negative|neutral>",
  "sentiment_reason": "<one sentence explaining the sentiment>",
  "published_date": "<date/time string from the content, or 'Today' if unclear>"
}}"""


def summarize_news(raw_items: list[dict], category: str, language: str = "繁體中文", mode: str = "concise", on_progress=None) -> list[dict]:
    """
    Summarize each raw news item with DeepSeek.
    on_progress(i, title) is called before each article if provided.
    Returns list of enriched dicts with all display fields.
    """
    llm = _get_llm(model_kwargs={"response_format": {"type": "json_object"}})
    results = []
    for i, item in enumerate(raw_items):
        if on_progress:
            on_progress(i, item["title"])
        prompt = _SUMMARIZE_PROMPT.format(
            category=category,
            language=language,
            instruction=_SUMMARY_INSTRUCTION.get(mode, _SUMMARY_INSTRUCTION["concise"]),
            title=item["title"],
            url=item["url"],
            content=item["content"][:2000],  # Trim to control tokens
        )
        try:
            response = llm.invoke(prompt)
            data = json.loads(response.content)
        except Exception:
            data = {
                "summary": item["content"][:300],
                "sentiment": "neutral",
                "sentiment_reason": "Could not analyze",
                "published_date": "Unknown",
            }
        results.append({
            "id": i,
            "title": item["title"],
            "url": item["url"],
            "summary": data.get("summary", ""),
            "sentiment": data.get("sentiment", "neutral"),
            "sentiment_reason": data.get("sentiment_reason", ""),
            "published_date": data.get("published_date", "Today"),
            "credibility": credibility_score(item["url"]),
            "source": urlparse(item["url"]).netloc.lstrip("www.") or "Unknown",
        })
    return results


# ---------------------------------------------------------------------------
# Overview: single call summarizing all items
# ---------------------------------------------------------------------------

_OVERVIEW_PROMPT = """\
You are a senior news editor. Write a single paragraph that gives a high-level overview of today's most important {category} stories based on the headlines below. Respond in {language}.
{style_note}
Headlines:
{headlines}"""

_OVERVIEW_STYLE = {
    "concise": "Be direct and informative. 4-6 sentences.",
    "beginner": "Assume the reader has no background knowledge. Briefly explain the significance of these stories and any key concepts. 6-8 sentences.",
}


def generate_overview(news_items: list[dict], category: str, language: str = "繁體中文", mode: str = "concise") -> str:
    """Generate a top-level paragraph summarizing all news items."""
    headlines = "\n".join(f"- {item['title']}" for item in news_items)
    llm = _get_llm()
    resp = llm.invoke(_OVERVIEW_PROMPT.format(
        category=category, language=language,
        style_note=_OVERVIEW_STYLE.get(mode, _OVERVIEW_STYLE["concise"]),
        headlines=headlines,
    ))
    return resp.content


# ---------------------------------------------------------------------------
# Per-article chat (streaming)
# ---------------------------------------------------------------------------

_CHAT_SYSTEM = """\
You are a helpful news analyst discussing a specific news story with a reader.

Article: {title}
Source: {source}
Published: {published_date}
Summary: {summary}

Answer questions about this story, provide context, analysis, or implications. Be concise and accurate. If asked about something unrelated to this story, gently redirect. Always respond in {language}."""


def chat_about_news(article: dict, history: list[dict], user_message: str, language: str = "繁體中文"):
    """
    Yield streamed response tokens for a chat message about a specific article.
    history: list of {"role": "user"|"assistant", "content": str}
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    system = _CHAT_SYSTEM.format(
        title=article["title"],
        source=article["source"],
        published_date=article["published_date"],
        summary=article["summary"],
        language=language,
    )
    messages = [SystemMessage(content=system)]
    for msg in history:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    messages.append(HumanMessage(content=user_message))

    llm = _get_llm(streaming=True)
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
