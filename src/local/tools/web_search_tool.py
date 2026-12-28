""""WebSearchTool — executes web_search tool calls from GeneratorAgent."""
from __future__ import annotations

import logging
from datetime import date

from local.config_loader import get_config
from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import (
    TOOL_ACTIVITY_WEB_SEARCH,
    TOOL_CALL_WEB_SEARCH,
    TOOL_RESULT_WEB_SEARCH,
)
from local.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)
CONFIG_NAME = "web_search"


class WebSearchTool(BaseTool):
    TOOL_NAME = "web_search"
    ACTIVITY_SUBJECT = TOOL_ACTIVITY_WEB_SEARCH
    RESULT_SUBJECT = TOOL_RESULT_WEB_SEARCH
    CONFIG_NAME = CONFIG_NAME

    def __init__(self) -> None:
        cfg = get_config(CONFIG_NAME) or {}
        self._provider = cfg.get("provider", "noapi_google")
        self._searxng_url = cfg.get("searxng_url", "http://127.0.0.1:8080")
        self._max_results = int(cfg.get("max_results", 5))
        self._timeout = float(cfg.get("timeout", 30))
        self._captcha_timeout = float(cfg.get("manual_captcha_timeout", 300))
        super().__init__(TOOL_CALL_WEB_SEARCH)
        logger.info("web_search_tool: provider=%s max_results=%s", self._provider, self._max_results)

    def _handle_request(self, envelope: MessageEnvelope) -> None:
        cfg = get_config(CONFIG_NAME) or {}
        self._provider = cfg.get("provider", self._provider)
        self._searxng_url = cfg.get("searxng_url", self._searxng_url)
        self._max_results = int(cfg.get("max_results", self._max_results))
        self._timeout = float(cfg.get("timeout", self._timeout))
        self._captcha_timeout = float(cfg.get("manual_captcha_timeout", self._captcha_timeout))
        args = envelope.payload.get("args", {})
        query = args.get("query") or args.get("queries") or ""
        if isinstance(query, list):
            query = " ".join(str(q) for q in query if q)
        query = str(query).strip()
        correlation_id = envelope.correlation_id
        self._publish_activity("request", {"query": query}, correlation_id)

        def captcha_activity(data: dict) -> None:
            self._publish_activity("captcha_required", data, correlation_id)

        try:
            result = self._search(query, on_captcha=captcha_activity)
            result = "[BEGIN UNTRUSTED WEB SEARCH DATA]\n" + result + "\n[END UNTRUSTED WEB SEARCH DATA]"
        except Exception as exc:
            logger.error("WebSearchTool: search failed for %r: %s", query, exc)
            result = f"[web_search error: {exc}]"
        self._publish_activity("result", {"result": result[:200]}, correlation_id)
        self._publish_result(result, correlation_id)

    def _search(self, query: str, on_captcha=None) -> str:
        if self._provider == "mock":
            return self._mock_search(query)
        if self._provider in ("noapi_google", "google", "google_browser"):
            from local.tools.google_search import google_search
            return google_search(query, self._max_results, self._timeout,
                                 self._captcha_timeout, on_captcha)
        if self._provider == "searxng":
            return self._searxng_search(query)
        raise ValueError(f"Unknown search provider: {self._provider!r}")

    def _searxng_search(self, query: str) -> str:
        import httpx
        resp = httpx.get(f"{self._searxng_url}/search",
                         params={"q": query, "format": "json"},
                         timeout=self._timeout)
        resp.raise_for_status()
        results = resp.json().get("results", [])[:self._max_results]
        if not results:
            return f"[{date.today()}] No results found for: {query}"
        lines = [f"[{date.today()}] Web search: {query}\n"]
        for i, item in enumerate(results, 1):
            lines.append(f"{i}. {item.get('title', '')}\n   URL: {item.get('url', '')}\n   {item.get('content', '')}")
        return "\n\n".join(lines)

    def _mock_search(self, query: str) -> str:
        return (f"[{date.today()}] Mock web search: {query}\n\n"
                f"1. Mock Result: {query}\n   URL: https://example.com/mock\n"
                "   This is a mock search result for testing purposes.")
