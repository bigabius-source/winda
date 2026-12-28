"""Unit tests for WebFetchTool — no live bus or network required."""

from unittest.mock import MagicMock, patch
import pytest

from local.tools.web_fetch_tool import WebFetchTool
from local.protocol.subjects import TOOL_RESULT_WEB_FETCH, TOOL_SCHEMA


def _make_tool(max_chars=200) -> WebFetchTool:
    with patch("local.tools.base_tool.make_participant_bus") as mock_bus, \
         patch("local.tools.web_fetch_tool.get_config") as mock_cfg:
        mock_cfg.return_value = {"max_chars": max_chars, "timeout": 5}
        mock_pub = MagicMock()
        mock_sub = MagicMock()
        mock_bus.return_value = (mock_pub, mock_sub)
        tool = WebFetchTool()
        tool._pub = mock_pub
        tool._sub = mock_sub
    return tool


def _make_request_envelope(url: str, correlation_id: str = "corr-xyz"):
    from local.protocol.envelope import MessageEnvelope
    return MessageEnvelope.create(
        message_type="tool_request",
        subject="tool.call.web_fetch",
        sender_id="generator",
        payload={"args": {"url": url}, "tool": "web_fetch"},
        correlation_id=correlation_id,
        metadata={},
    )


def _make_http_response(html: str, status_code: int = 200):
    mock_resp = MagicMock()
    mock_resp.text = html
    mock_resp.status_code = status_code
    mock_resp.headers = {}
    mock_resp.encoding = "utf-8"
    mock_resp.iter_raw.return_value = [html.encode("utf-8")]
    mock_resp.raise_for_status.return_value = None
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    return mock_resp


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_schema_has_required_fields(self):
        tool = _make_tool()
        fn = tool._build_schema()["function"]
        assert fn["name"] == "web_fetch"
        assert "description" in fn
        assert fn["parameters"]["required"] == ["url"]

    def test_announce_schema_publishes_to_tool_schema_subject(self):
        tool = _make_tool()
        tool._announce_schema()
        envelope = tool._pub.publish.call_args[0][0]
        assert envelope.subject == TOOL_SCHEMA
        assert envelope.schema["function"]["name"] == "web_fetch"


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

class TestFetch:
    def test_extracts_body_text(self):
        tool = _make_tool(max_chars=1000)
        html = "<html><body><p>Hello world</p><p>Second paragraph.</p></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            result = tool._fetch("https://example.com")
        assert "Hello world" in result
        assert "Second paragraph" in result

    def test_strips_script_and_style_tags(self):
        tool = _make_tool(max_chars=1000)
        html = "<html><body><script>alert('x')</script><p>Content</p><style>.x{}</style></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            result = tool._fetch("https://example.com")
        assert "alert" not in result
        assert "Content" in result

    def test_truncates_to_max_chars(self):
        tool = _make_tool(max_chars=50)
        long_text = "word " * 500
        html = f"<html><body><p>{long_text}</p></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            result = tool._fetch("https://example.com")
        assert len(result) <= 50 + len("\n[truncated at 50 chars]")
        assert "truncated" in result

    def test_no_truncation_when_within_limit(self):
        tool = _make_tool(max_chars=1000)
        html = "<html><body><p>Short content.</p></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            result = tool._fetch("https://example.com")
        assert "truncated" not in result

    def test_fetch_does_not_use_environment_proxies(self):
        from types import SimpleNamespace
        from local.tools.web_fetch_tool import _PinnedNetworkBackend, _stream

        client = MagicMock()
        client.__enter__.return_value = client
        client.stream.return_value.__enter__.return_value = MagicMock()
        validated = SimpleNamespace(host="example.com", addresses=("93.184.216.34",))
        with patch("httpx.HTTPTransport") as transport_factory, patch(
            "httpx.Client", return_value=client
        ) as client_factory:
            with _stream("https://example.com", validated, 5):
                pass
        client_factory.assert_called_once_with(
            transport=transport_factory.return_value, trust_env=False
        )
        assert isinstance(
            transport_factory.return_value._pool._network_backend,
            _PinnedNetworkBackend,
        )
        timeout = client.stream.call_args.kwargs["timeout"]
        assert timeout.read == pytest.approx(2.0)
        assert client.stream.call_args.kwargs["headers"]["Accept-Encoding"] == "identity"

    def test_overall_deadline_stops_slow_drip_responses(self):
        tool = _make_tool(max_chars=1000)
        tool._timeout = 0.4
        response = _make_http_response("<p>slow</p>")
        response.iter_raw.return_value = [b"a", b"b", b"c"]
        with patch("local.tools.web_fetch_tool._validate_url"), \
             patch("local.tools.web_fetch_tool._stream", return_value=response) as mock_stream, \
             patch("local.tools.web_fetch_tool.time.monotonic", side_effect=[0.0, 0.1, 0.5]):
            with pytest.raises(TimeoutError, match="overall timeout"):
                tool._fetch("https://example.com")
        assert mock_stream.call_args.args[2] == pytest.approx(0.3)

    def test_gzip_decompression_is_bounded_before_large_allocation(self):
        import gzip

        tool = _make_tool(max_chars=20)
        response = _make_http_response("")
        response.headers = {"content-encoding": "gzip", "content-type": "text/html"}
        response.iter_raw.return_value = [gzip.compress(b"<p>" + b"A" * 2_000_000 + b"</p>")]
        with patch("local.tools.web_fetch_tool._validate_url"), patch(
            "local.tools.web_fetch_tool._stream", return_value=response
        ):
            result = tool._fetch("https://example.com")
        assert "truncated at 20 chars" in result
        assert len(result) <= 20 + len("\n[truncated at 20 chars]")

    def test_unsupported_compression_is_rejected(self):
        tool = _make_tool(max_chars=100)
        response = _make_http_response("<p>hello</p>")
        response.headers = {"content-encoding": "br", "content-type": "text/html"}
        with patch("local.tools.web_fetch_tool._validate_url"), patch(
            "local.tools.web_fetch_tool._stream", return_value=response
        ):
            with pytest.raises(ValueError, match="Unsupported HTTP content encoding"):
                tool._fetch("https://example.com")

    def test_http_error_raises(self):
        tool = _make_tool()
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_resp = MagicMock()
            mock_resp.raise_for_status.side_effect = Exception("404 Not Found")
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.__exit__.return_value = False
            mock_get.return_value = mock_resp
            with pytest.raises(Exception, match="404"):
                tool._fetch("https://example.com/missing")


# ---------------------------------------------------------------------------
# handle_request — correlation_id and error path
# ---------------------------------------------------------------------------

class TestHandleRequest:
    def test_settings_are_refreshed_before_request(self):
        tool = _make_tool(max_chars=200)
        updated = {"max_chars": 50, "timeout": 9}
        with patch("local.tools.web_fetch_tool.get_config", return_value=updated), \
             patch.object(tool, "_fetch", return_value="fresh page"):
            tool._handle_request(_make_request_envelope("https://example.com"))

        assert tool._max_chars == 50
        assert tool._timeout == 9

    def test_result_published_to_correct_subject(self):
        tool = _make_tool()
        html = "<html><body><p>Test content</p></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            tool._handle_request(_make_request_envelope("https://example.com", "cid-1"))
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.subject == TOOL_RESULT_WEB_FETCH

    def test_correlation_id_preserved(self):
        tool = _make_tool()
        html = "<html><body><p>x</p></body></html>"
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
            mock_get.return_value = _make_http_response(html)
            tool._handle_request(_make_request_envelope("https://example.com", "cid-99"))
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.correlation_id == "cid-99"

    def test_fetch_exception_returns_error_string(self):
        tool = _make_tool()
        with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream", side_effect=Exception("connection timeout")):
            tool._handle_request(_make_request_envelope("https://bad.url"))
        result_env = tool._pub.publish.call_args[0][0]
        assert result_env.result.startswith("[error: web_fetch failed:")


def test_published_page_text_is_marked_as_untrusted():
    tool = _make_tool()
    html = "<html><body><p>Page text</p></body></html>"
    with patch("local.tools.web_fetch_tool._validate_url"), patch("local.tools.web_fetch_tool._stream") as mock_get:
        mock_get.return_value = _make_http_response(html)
        tool._handle_request(_make_request_envelope("https://example.com"))
    result_env = tool._pub.publish.call_args[0][0]
    assert result_env.result.startswith("[BEGIN UNTRUSTED WEB PAGE DATA]")
    assert result_env.result.endswith("[END UNTRUSTED WEB PAGE DATA]")
