"""Run the enabled search providers in parallel and merge their results."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from huddle_desk.config import Settings
from huddle_desk.tools import SEARCH_TOOLS

logger = logging.getLogger(__name__)

DOCUMENT_SEPARATOR = "\n\n---\n\n"


class SearchError(RuntimeError):
    """Every enabled search provider failed."""


def run_search(query: str, settings: Settings) -> list[dict]:
    """Query each enabled provider concurrently; return merged url/content dicts in provider order.

    A provider that raises is logged at WARNING and skipped. If none succeed, raise SearchError.
    """
    names = settings.search_providers
    logger.info("search start: providers=%s", ",".join(names))
    logger.debug("search query=%r", query)

    args = {"query": query, "max_results": settings.search_max_results}
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = {name: pool.submit(SEARCH_TOOLS[name].invoke, args) for name in names}

    merged: list[dict] = []
    succeeded = 0
    for name in names:
        try:
            items = futures[name].result()
        except Exception:
            logger.warning("search provider %s failed; skipping it", name, exc_info=True)
            continue
        succeeded += 1
        merged.extend(items)

    if succeeded == 0:
        raise SearchError(f"all search providers failed: {', '.join(names)}")

    logger.info("search done: providers=%s results=%d", ",".join(names), len(merged))
    return merged


def format_documents(results: list[dict]) -> str:
    """Render search results in the <Document href=...> format the prompts expect."""
    return DOCUMENT_SEPARATOR.join(
        f'<Document href="{item["url"]}"/>\n{item["content"]}\n</Document>' for item in results
    )
