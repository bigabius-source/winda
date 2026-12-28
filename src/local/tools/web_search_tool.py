"""WebSearchTool — executes web_search tool calls from GeneratorAgent."""
from __future__ import annotations

import logging
import math
import re
from collections import OrderedDict
from datetime import date
from threading import Lock
from urllib.parse import urlsplit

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


def _positive_int(value, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        logger.warning("Invalid positive integer setting %r; using %s", value, default)
        return default


def _positive_float(value, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if parsed > 0 and math.isfinite(parsed) else default
    except (TypeError, ValueError):
        logger.warning("Invalid positive number setting %r; using %s", value, default)
        return default


class WebSearchTool(BaseTool):
    TOOL_NAME = "web_search"
    ACTIVITY_SUBJECT = TOOL_ACTIVITY_WEB_SEARCH
    RESULT_SUBJECT = TOOL_RESULT_WEB_SEARCH
    CONFIG_NAME = CONFIG_NAME

    def __init__(self) -> None:
        cfg = get_config(CONFIG_NAME) or {}
        self._provider = cfg.get("provider", "noapi_google")
        self._searxng_url = cfg.get("searxng_url", "http://127.0.0.1:8080")
        self._max_results = _positive_int(cfg.get("max_results", 5), 5)
        self._timeout = _positive_float(cfg.get("timeout", 30), 30.0)
        self._captcha_timeout = _positive_float(cfg.get("manual_captcha_timeout", 300), 300.0)
        self._google_searches_per_query = _positive_int(cfg.get("google_searches_per_query", 1), 1)
        self._google_query_lock = Lock()
        self._google_queries_used: OrderedDict[str, int] = OrderedDict()
        super().__init__(TOOL_CALL_WEB_SEARCH)
        logger.info("web_search_tool: provider=%s max_results=%s", self._provider, self._max_results)

    def _handle_request(self, envelope: MessageEnvelope) -> None:
        cfg = get_config(CONFIG_NAME) or {}
        self._provider = cfg.get("provider", self._provider)
        self._searxng_url = cfg.get("searxng_url", self._searxng_url)
        self._max_results = _positive_int(cfg.get("max_results", self._max_results), self._max_results)
        self._timeout = _positive_float(cfg.get("timeout", self._timeout), self._timeout)
        self._captcha_timeout = _positive_float(cfg.get("manual_captcha_timeout", self._captcha_timeout), self._captcha_timeout)
        self._google_searches_per_query = _positive_int(
            cfg.get("google_searches_per_query", self._google_searches_per_query),
            self._google_searches_per_query,
        )
        args = envelope.payload.get("args", {})
        query = args.get("query") or args.get("queries") or ""
        if isinstance(query, list):
            query = " ".join(str(q) for q in query if q)
        query = str(query).strip()
        correlation_id = envelope.correlation_id
        self._publish_activity("request", {"query": query}, correlation_id)

        def captcha_activity(data: dict) -> None:
            self._publish_activity(str(data.get("status") or "search_intervention"), data, correlation_id)

        sources = []
        try:
            if not query:
                result = "[error: web_search requires a non-empty query]"
            else:
                query_id = (
                    envelope.payload.get("query_id")
                    or envelope.metadata.get("query_id")
                    or self._active_query_id
                )
                result = self._search(
                    query,
                    on_captcha=captcha_activity,
                    query_id=str(query_id or ""),
                    cancel_event=self._active_cancel_event,
                )
            if result.startswith("[error:"):
                sources = []
            else:
                sources = self._extract_sources(result)
                result = "[BEGIN UNTRUSTED WEB SEARCH DATA]\n" + result + "\n[END UNTRUSTED WEB SEARCH DATA]"
        except Exception as exc:
            logger.error("WebSearchTool: search failed for %r: %s", query, exc)
            result = f"[error: web_search failed: {exc}]"
        self._publish_activity("result", {"result": result[:200]}, correlation_id)
        self._publish_result(result, correlation_id, sources=sources)

    def _search(
        self,
        query: str,
        on_captcha=None,
        query_id: str = "",
        cancel_event=None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("web_search cancelled by the client.")
        if self._provider == "mock":
            return self._mock_search(query)
        if self._provider in ("noapi_google", "google", "google_browser"):
            # Use Google for only the first configured number of searches in one
            # GeneratorAgent query. Later tool calls in the same query use SearXNG.
            # Without a parent query ID we cannot enforce the per-turn Google
            # budget safely, so fail over to SearXNG rather than spend another
            # untracked Google request.
            if not query_id:
                logger.warning("web_search: missing query_id; using SearXNG to preserve Google budget")
                result = self._searxng_search(query)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("web_search cancelled by the client.")
                return result
            use_google = self._claim_google_slot(query_id)
            if not use_google:
                logger.info("web_search: Google search budget used for query_id=%s; using SearXNG", query_id)
                result = self._searxng_search(query)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("web_search cancelled by the client.")
                return result
            try:
                from local.tools.google_search import google_search
                return google_search(
                    query,
                    self._max_results,
                    self._timeout,
                    self._captcha_timeout,
                    on_captcha,
                    cancel_event=cancel_event,
                )
            except InterruptedError:
                raise
            except Exception as google_exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("web_search cancelled by the client.") from google_exc
                if on_captcha and "manual verification" in str(google_exc).lower():
                    on_captcha({
                        "status": "captcha_timeout",
                        "message": "Google verification timed out. Winda is switching to SearXNG.",
                    })
                logger.warning("Google search failed; trying SearXNG fallback: %s", google_exc)
                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("web_search cancelled by the client.")
                    fallback = self._searxng_search(query)
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("web_search cancelled by the client.")
                except InterruptedError:
                    raise
                except Exception as fallback_exc:
                    raise RuntimeError(
                        f"Google search failed ({google_exc}); SearXNG fallback also failed ({fallback_exc})"
                    ) from fallback_exc
                return f"[Search fallback: Google failed ({google_exc}); results from SearXNG]\n" + fallback
        if self._provider == "searxng":
            result = self._searxng_search(query)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("web_search cancelled by the client.")
            return result
        raise ValueError(f"Unknown search provider: {self._provider!r}")

    @staticmethod
    def _extract_sources(result: str) -> list[dict]:
        """Extract structured web sources from the stable title/URL result format."""
        lines = result.splitlines()
        sources = []
        for index, line in enumerate(lines):
            match = re.match(r"^\s*\d+\.\s+(.+?)\s*$", line)
            if not match:
                continue
            url_index = index + 1
            while url_index < len(lines) and not lines[url_index].strip():
                url_index += 1
            if url_index >= len(lines):
                continue
            url_match = re.search(r"\bURL:\s*(https?://\S+)", lines[url_index], re.IGNORECASE)
            if not url_match:
                continue
            url = url_match.group(1).rstrip(".,)")
            try:
                parsed_url = urlsplit(url)
            except ValueError:
                continue
            if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
                continue
            snippet_index = url_index + 1
            snippet = lines[snippet_index].strip() if snippet_index < len(lines) else ""
            if snippet.startswith("URL:"):
                snippet = ""
            sources.append({
                "type": "web",
                "title": match.group(1),
                "url": url,
                "snippet": snippet,
            })
        return sources

    def _claim_google_slot(self, query_id: str) -> bool:
        """Return True while this query still has its Google search allowance."""
        with self._google_query_lock:
            used = self._google_queries_used.get(query_id, 0)
            if used >= self._google_searches_per_query:
                self._google_queries_used.move_to_end(query_id)
                return False
            self._google_queries_used[query_id] = used + 1
            self._google_queries_used.move_to_end(query_id)
            # Bound memory if a long-running Winda process handles many queries.
            while len(self._google_queries_used) > 512:
                self._google_queries_used.popitem(last=False)
            return True

    def _searxng_search(self, query: str) -> str:
        import httpx
        resp = httpx.get(
            f"{self._searxng_url}/search",
            params={"q": query, "format": "json"},
            timeout=self._timeout,
            trust_env=False,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError("SearXNG returned an invalid JSON response.")
        results = payload.get("results") or []
        if not isinstance(results, list):
            raise RuntimeError("SearXNG returned an invalid results collection.")
        unresponsive = payload.get("unresponsive_engines") or []
        if isinstance(unresponsive, dict):
            unresponsive = [
                {"engine": engine, "error": reason}
                for engine, reason in unresponsive.items()
            ]
        elif not isinstance(unresponsive, list):
            unresponsive = [unresponsive]

        unavailable = []
        for entry in unresponsive:
            if isinstance(entry, dict):
                engine = entry.get("engine") or entry.get("name") or "unknown engine"
                reason = entry.get("error") or entry.get("reason") or ""
            elif isinstance(entry, (list, tuple)):
                engine = entry[0] if entry else "unknown engine"
                reason = entry[1] if len(entry) > 1 else ""
            else:
                engine, reason = str(entry), ""
            unavailable.append(f"{engine}: {reason}" if reason else str(engine))

        service_error = payload.get("error") or payload.get("errors")
        if not results and (unavailable or service_error):
            details = "; ".join(unavailable) or str(service_error)
            raise RuntimeError(f"SearXNG returned no results: {details}")
        results = results[:self._max_results]
        if not results:
            return f"[{date.today()}] No results found for: {query}"
        lines = [f"[{date.today()}] Web search: {query}\n"]
        if unavailable:
            lines.append(
                "[Warning: some SearXNG engines were unavailable: "
                + "; ".join(unavailable) + "]"
            )
        for i, item in enumerate(results, 1):
            lines.append(f"{i}. {item.get('title', '')}\n   URL: {item.get('url', '')}\n   {item.get('content', '')}")
        return "\n\n".join(lines)

    def _mock_search(self, query: str) -> str:
        return (f"[{date.today()}] Mock web search: {query}\n\n"
                f"1. Mock Result: {query}\n   URL: https://example.com/mock\n"
                "   This is a mock search result for testing purposes.")
