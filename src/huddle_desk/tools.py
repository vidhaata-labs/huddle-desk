"""Search providers as LangChain tools.

Each tool returns a list of ``{"url": str, "content": str}`` dicts, so every
provider has the same output shape. Clients are built per call, from settings.
"""

from __future__ import annotations

from crw import CrwClient
from langchain_core.tools import BaseTool, tool
from langchain_tavily import TavilySearch

from huddle_desk.config import get_settings


@tool
def tavily_search(query: str, max_results: int = 3) -> list[dict]:
    """Search the web with Tavily and return url/content pairs."""
    settings = get_settings()
    client = TavilySearch(max_results=max_results, tavily_api_key=settings.tavily_api_key)
    raw = client.invoke({"query": query})
    items = raw.get("results", []) if isinstance(raw, dict) else raw
    return [{"url": item.get("url", ""), "content": item.get("content", "")} for item in items]


@tool
def crw_search(query: str, max_results: int = 3) -> list[dict]:
    """Search the web with fastCRW and return url/content pairs."""
    settings = get_settings()
    client = CrwClient(api_url=settings.crw_api_url, api_key=settings.crw_api_key)
    raw = client.search(query, limit=max_results)
    items = raw.get("results", []) if isinstance(raw, dict) else raw
    return [
        {
            "url": item.get("url", ""),
            "content": item.get("content") or item.get("snippet") or item.get("description") or "",
        }
        for item in items
    ]


SEARCH_TOOLS: dict[str, BaseTool] = {"tavily": tavily_search, "crw": crw_search}
