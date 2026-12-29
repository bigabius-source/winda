"""Unit tests for WebSearchTool — no live bus or SearXNG required."""

from threading import Event
from unittest.mock import MagicMock, patch
import pytest

from local.tools.web_search_tool import WebSearchTool
from local.protocol.subjects import TOOL_RESULT_WEB_SEARCH, TOOL_SCHEMA


def _make_tool(provider="mock") -> WebSearchTool:
    """Create a WebSearchTool with patched bus connections."""
    with patch("local.tools.base_tool.make_participant_bus") as mock_bus, \
         patch("local.tools.web_search_tool.get_config") as mock_cfg:
        mock_cfg.return_value = {
            "provider": provider,
            "searxng_url": "http://localhost:8080",
            "fallback_provider": "ddgs",
            "fallback_timeout": 12,
            "ddgs_backend": "bing,brave,duckduckgo,yandex",
            "max_results": 3,
            "timeout": 5,
        }
        mock_pub = MagicMock()
        mock_sub = MagicMock()
        mock_bus.return_value = (mock_pub, mock_sub)
        tool = WebSearchTool()
        tool._pub = mock_pub
        tool._sub = mock_sub
    return tool


def _make_request_envelope(query: str, correlation_id: str = "test-corr-123", query_id: str = ""):
    from local.protocol.envelope import MessageEnvelope
    return MessageEnvelope.create(
        message_type="tool_request",
        subject="tool.call.web_search",
        sender_id="generator",
        payload={"args": {"query": query}, "tool": "web_search", "query_id": query_id},
        correlation_id=correlation_id,
        metadata={},
    )


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_schema_has_required_fields(self):
        tool = _make_tool()
        fn = tool._build_schema()["function"]
        assert fn["name"] == "web_search"
        assert "description" in fn
        assert fn["parameters"]["required"] == ["query"]

    def test_announce_schema_publishes_to_tool_schema_subject(self):
        tool = _make_tool()
        tool._announce_schema()
        envelope = tool._pub.publish.call_args[0][0]
        assert envelope.subject == TOOL_SCHEMA
        assert envelope.schema["function"]["name"] == "web_search"


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------

class TestMockProvider:
    def test_mock_search_returns_nonempty_string(self):
        tool = _make_tool(provider="mock")
        result = tool._mock_search("test query")
        assert isinstance(result, str)
        assert len(result) > 0
        assert "test query" in result

    def test_mock_search_includes_date_prefix(self):
        tool = _make_tool(provider="mock")
        result = tool._mock_search("anything")
        from datetime import date
        assert date.today().isoformat() in result

    def test_mock_search_includes_url(self):
        tool = _make_tool(provider="mock")
        result = tool._mock_search("anything")
        assert "URL:" in result


# ---------------------------------------------------------------------------
# SearXNG provider
# ---------------------------------------------------------------------------

class TestSearXNGProvider:
    def _make_searxng_response(self, results: list[dict]):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"results": results}
        mock_resp.raise_for_status.return_value = None
        return mock_resp

    def test_formats_results_with_title_url_content(self):
        tool = _make_tool(provider="searxng")
        results = [
            {"title": "Test Page", "url": "https://test.com", "content": "Some snippet."},
        ]
        with patch("httpx.get") as mock_get:
            mock_get.return_value = self._make_searxng_response(results)
            result = tool._searxng_search("test query")
        assert "Test Page" in result
        assert "https://test.com" in result
        assert "Some snippet." in result

    def test_respects_max_results(self):
        tool = _make_tool(provider="searxng")
        results = [{"title": f"R{i}", "url": f"https://r{i}.com", "content": f"c{i}"} for i in range(10)]
        with patch("httpx.get") as mock_get:
            mock_get.return_value = self._make_searxng_response(results)
            result = tool._searxng_search("query")
        # max_results=3, so only 3 numbered entries
        assert "1." in result
        assert "3." in result
        assert "4." not in result

    def test_no_results_returns_error_string(self):
        tool = _make_tool(provider="searxng")
        with patch("httpx.get") as mock_get:
            mock_get.return_value = self._make_searxng_response([])
            result = tool._searxng_search("obscure query")
        assert "No results" in result

    def test_unresponsive_engines_are_reported_as_errors_not_no_results(self):
        tool = _make_tool(provider="searxng")
        response = MagicMock()
        response.json.return_value = {
            "results": [],
            "unresponsive_engines": [["duckduckgo", "CAPTCHA"], ["brave", "timeout"]],
        }
        response.raise_for_status.return_value = None
        with patch("httpx.get", return_value=response):
            with pytest.raises(RuntimeError, match="duckduckgo: CAPTCHA"):
                tool._searxng_search("query")

    def test_search_tool_publishes_structured_sources(self):
        tool = _make_tool(provider="mock")
        result_text = "1. Example page\n   URL: https://example.com/page\n   Example snippet"
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "mock", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }), patch.object(tool, "_search", return_value=result_text):
            tool._handle_request(_make_request_envelope("query", query_id="parent-query"))
        result = next(
            call.args[0] for call in tool._pub.publish.call_args_list
            if getattr(call.args[0], "subject", "") == "tool.result.web_search"
        )
        assert result.sources == [{
            "type": "web", "title": "Example page",
            "url": "https://example.com/page", "snippet": "Example snippet",
        }]

    def test_extracts_structured_sources_from_google_and_searxng_result_format(self):
        result = (
            "[Search fallback]\n"
            "1. First page\n   URL: https://example.com/one\n   First snippet\n\n"
            "2. Second page\n   URL: https://example.org/two\n   Second snippet"
        )
        sources = WebSearchTool._extract_sources(result)
        assert sources == [
            {"type": "web", "title": "First page", "url": "https://example.com/one", "snippet": "First snippet"},
            {"type": "web", "title": "Second page", "url": "https://example.org/two", "snippet": "Second snippet"},
        ]

    def test_includes_date_prefix(self):
        tool = _make_tool(provider="searxng")
        from datetime import date
        results = [{"title": "T", "url": "https://t.com", "content": "c"}]
        with patch("httpx.get") as mock_get:
            mock_get.return_value = self._make_searxng_response(results)
            result = tool._searxng_search("query")
        assert date.today().isoformat() in result


# ---------------------------------------------------------------------------
# handle_request — correlation_id propagation
# ---------------------------------------------------------------------------

class TestHandleRequest:
    def test_query_id_is_forwarded_to_search_from_tool_envelope(self):
        tool = _make_tool(provider="noapi_google")
        envelope = _make_request_envelope("query", correlation_id="tool-call-id", query_id="parent-query-id")
        tool._active_query_id = "parent-query-id"
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "noapi_google", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }), patch.object(tool, "_search", return_value="results") as search:
            tool._handle_request(envelope)
        assert search.call_args.kwargs["query_id"] == "parent-query-id"
        assert search.call_args.kwargs["cancel_event"] is tool._active_cancel_event

    def test_google_budget_applies_through_handle_request(self):
        tool = _make_tool(provider="noapi_google")
        config = {
            "provider": "noapi_google", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5, "google_searches_per_query": 1,
        }
        with patch("local.tools.web_search_tool.get_config", return_value=config), patch(
            "local.tools.google_search.google_search", return_value="Google result"
        ) as google, patch.object(tool, "_fallback_search", return_value="DDGS result") as fallback:
            for n in range(2):
                envelope = _make_request_envelope(
                    f"query {n}", correlation_id=f"tool-call-{n}", query_id="same-user-turn"
                )
                tool._active_query_id = "same-user-turn"
                tool._handle_request(envelope)
        google.assert_called_once()
        fallback.assert_called_once_with("query 1")

    def test_settings_are_refreshed_before_request(self):
        tool = _make_tool(provider="mock")
        updated = {
            "provider": "searxng",
            "searxng_url": "http://127.0.0.1:8080",
            "max_results": 9,
            "timeout": 12,
        }
        with patch("local.tools.web_search_tool.get_config", return_value=updated), \
             patch.object(tool, "_search", return_value="fresh results"):
            tool._handle_request(_make_request_envelope("query"))

        assert tool._provider == "searxng"
        assert tool._max_results == 9
        assert tool._timeout == 12

    def test_result_published_to_correct_subject(self):
        tool = _make_tool()
        envelope = _make_request_envelope("test", correlation_id="abc-123")
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "mock", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }):
            tool._handle_request(envelope)
        call_args = tool._pub.publish.call_args
        result_env = call_args[0][0]
        assert result_env.subject == TOOL_RESULT_WEB_SEARCH

    def test_correlation_id_preserved(self):
        tool = _make_tool()
        envelope = _make_request_envelope("test", correlation_id="abc-123")
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "mock", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }):
            tool._handle_request(envelope)
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.correlation_id == "abc-123"

    def test_result_payload_contains_result_string(self):
        tool = _make_tool()
        envelope = _make_request_envelope("hello")
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "mock", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }):
            tool._handle_request(envelope)
        result_env = tool._pub.publish.call_args[0][0]
        assert isinstance(result_env.result, str)
        assert len(result_env.result) > 0

    def test_search_exception_returns_error_string(self):
        tool = _make_tool(provider="searxng")
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "searxng", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }), patch.object(tool, "_searxng_search", side_effect=Exception("connection refused")):
            envelope = _make_request_envelope("test")
            tool._handle_request(envelope)
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.result.startswith("[error: web_search failed:")

    def test_legacy_captcha_timeout_is_capped_for_fallback(self):
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "noapi_google",
            "manual_captcha_timeout": 300,
        }), patch("local.tools.base_tool.make_participant_bus", return_value=(MagicMock(), MagicMock())):
            tool = WebSearchTool()
        assert tool._captcha_timeout == 120.0

    def test_invalid_numeric_config_uses_safe_defaults(self):
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "noapi_google",
            "max_results": "bad",
            "timeout": 0,
            "manual_captcha_timeout": "bad",
            "fallback_timeout": "bad",
            "google_searches_per_query": "bad",
        }), patch("local.tools.base_tool.make_participant_bus", return_value=(MagicMock(), MagicMock())):
            tool = WebSearchTool()
        assert tool._max_results == 5
        assert tool._timeout == 30.0
        assert tool._captcha_timeout == 120.0
        assert tool._google_searches_per_query == 1
        assert tool._fallback_timeout == 12

    def test_searxng_reports_engine_failures_even_when_some_results_exist(self):
        tool = _make_tool(provider="searxng")
        response = MagicMock()
        response.json.return_value = {
            "results": [{"title": "Partial", "url": "https://example.com", "content": "snippet"}],
            "unresponsive_engines": [{"engine": "duckduckgo", "error": "timeout"}],
        }
        with patch("httpx.get", return_value=response) as get:
            result = tool._searxng_search("query")
        get.assert_called_once()
        assert "some SearXNG engines were unavailable" in result
        assert "duckduckgo: timeout" in result

    def test_searxng_empty_results_with_unresponsive_engines_is_an_error(self):
        tool = _make_tool(provider="searxng")
        response = MagicMock()
        response.json.return_value = {
            "results": [],
            "unresponsive_engines": [["duckduckgo", "timeout"]],
        }
        with patch("httpx.get", return_value=response):
            with pytest.raises(RuntimeError, match="duckduckgo: timeout"):
                tool._searxng_search("query")

    def test_empty_query_is_reported_as_an_error_result(self):
        tool = _make_tool(provider="mock")
        with patch("local.tools.web_search_tool.get_config", return_value={
            "provider": "mock", "searxng_url": "http://localhost:8080",
            "max_results": 3, "timeout": 5,
        }):
            tool._handle_request(_make_request_envelope("   "))
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.result == "[error: web_search requires a non-empty query]"

    def test_ddgs_search_formats_and_limits_results(self):
        tool = _make_tool(provider="ddgs")
        results = [
            {"title": "First", "href": "https://one.example", "body": "Snippet one"},
            {"title": "Second", "href": "https://two.example", "body": "Snippet two"},
            {"title": "Third", "href": "https://three.example", "body": "Snippet three"},
            {"title": "Invalid", "href": "javascript:alert(1)", "body": "ignored"},
        ]
        with patch("ddgs.DDGS") as ddgs:
            ddgs.return_value.text.return_value = results
            result = tool._ddgs_search("query")
        ddgs.assert_called_once_with(timeout=12)
        ddgs.return_value.text.assert_called_once_with(
            "query", region="ru-ru", safesearch="moderate",
            max_results=3, backend="bing,brave,duckduckgo,yandex",
        )
        assert "First" in result and "Second" in result and "Third" in result
        assert "Invalid" not in result

    def test_ddgs_empty_results_are_reported_as_failure(self):
        tool = _make_tool(provider="ddgs")
        with patch("ddgs.DDGS") as ddgs:
            ddgs.return_value.text.return_value = []
            with pytest.raises(RuntimeError, match="no usable search results"):
                tool._ddgs_search("query")

    def test_unknown_provider_raises(self):
        tool = _make_tool()
        tool._provider = "unknown_provider"
        with pytest.raises(ValueError, match="Unknown search provider"):
            tool._search("query")


# ---------------------------------------------------------------------------
# Native Google provider
# ---------------------------------------------------------------------------

class TestGoogleProvider:
    def test_google_provider_uses_native_search_backend(self):
        tool = _make_tool(provider="noapi_google")
        with patch(
            "local.tools.google_search.google_search",
            return_value="Google results",
        ) as google_search:
            result = tool._search("latest Ollama release", query_id="query-1")
        google_search.assert_called_once_with("latest Ollama release", 3, 5, 120, None, cancel_event=None)
        assert result == "Google results"

    def test_missing_query_id_uses_backup_instead_of_unlimited_google(self):
        tool = _make_tool(provider="noapi_google")
        with patch.object(tool, "_fallback_search", return_value="backup") as fallback, patch(
            "local.tools.google_search.google_search"
        ) as google:
            assert tool._search("query") == "backup"
        fallback.assert_called_once_with("query")
        google.assert_not_called()

    def test_google_alias_uses_native_search_backend(self):
        tool = _make_tool(provider="google")
        with patch(
            "local.tools.google_search.google_search",
            return_value="Google results",
        ) as google_search:
            result = tool._search("test", query_id="query-1")
        google_search.assert_called_once_with("test", 3, 5, 120, None, cancel_event=None)
        assert result == "Google results"


def test_published_search_result_is_marked_as_untrusted():
    tool = _make_tool()
    with patch("local.tools.web_search_tool.get_config", return_value={
        "provider": "mock", "searxng_url": "http://localhost:8080",
        "max_results": 3, "timeout": 5,
    }):
        tool._handle_request(_make_request_envelope("test"))
    result_env = tool._pub.publish.call_args[0][0]
    assert result_env.result.startswith("[BEGIN UNTRUSTED WEB SEARCH DATA]")
    assert result_env.result.endswith("[END UNTRUSTED WEB SEARCH DATA]")


# ---------------------------------------------------------------------------
# Google-first policy and SearXNG fallback
# ---------------------------------------------------------------------------

class TestGoogleFirstFallback:
    def test_only_first_search_in_query_uses_google(self):
        tool = _make_tool(provider="noapi_google")
        with patch("local.tools.google_search.google_search", return_value="Google result") as google:
            with patch.object(tool, "_fallback_search", return_value="DDGS result") as fallback:
                assert tool._search("first", query_id="request-1") == "Google result"
                assert tool._search("second", query_id="request-1") == "DDGS result"
        google.assert_called_once()
        fallback.assert_called_once_with("second")

    def test_new_query_id_gets_its_own_google_search(self):
        tool = _make_tool(provider="noapi_google")
        with patch("local.tools.google_search.google_search", return_value="Google result") as google:
            tool._search("first", query_id="request-1")
            tool._search("next request", query_id="request-2")
        assert google.call_count == 2

    def test_google_error_automatically_falls_back_to_ddgs(self):
        tool = _make_tool(provider="noapi_google")
        with patch("local.tools.google_search.google_search", side_effect=RuntimeError("Google unavailable")):
            with patch.object(tool, "_fallback_search", return_value="backup results") as fallback:
                result = tool._search("query", query_id="request-1")
        fallback.assert_called_once_with("query")
        assert "ddgs" in result
        assert "backup results" in result

    def test_reports_both_errors_when_fallback_also_fails(self):
        tool = _make_tool(provider="noapi_google")
        with patch("local.tools.google_search.google_search", side_effect=RuntimeError("Google down")):
            with patch.object(tool, "_fallback_search", side_effect=RuntimeError("DDGS down")):
                with pytest.raises(RuntimeError, match="ddgs fallback also failed"):
                    tool._search("query", query_id="request-1")



def test_search_passes_cancellation_event_to_google():
    tool = _make_tool(provider="noapi_google")
    cancel_event = Event()
    with patch(
        "local.tools.google_search.google_search",
        return_value="Google result",
    ) as google:
        result = tool._search(
            "query",
            query_id="parent-query",
            cancel_event=cancel_event,
        )

    assert result == "Google result"
    assert google.call_args.kwargs["cancel_event"] is cancel_event


def test_search_does_not_start_google_after_cancellation():
    tool = _make_tool(provider="noapi_google")
    cancel_event = Event()
    cancel_event.set()
    with patch("local.tools.google_search.google_search") as google:
        with pytest.raises(InterruptedError, match="cancelled by the client"):
            tool._search(
                "query",
                query_id="parent-query",
                cancel_event=cancel_event,
            )
    google.assert_not_called()
