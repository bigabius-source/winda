"""Tests for the visible CDP Google Search adapter."""
from unittest.mock import AsyncMock, patch
import asyncio
import json
from types import SimpleNamespace

import local.tools.google_search as google_search_module
from local.tools.google_search import (
    _google_intervention_status, _is_captcha, _parse_results_payload, _resolve_google_redirect, google_search,
)


def test_empty_query_returns_without_starting_browser():
    with patch("local.tools.google_search._search_google_async") as search:
        assert google_search("   ") == "Search query is empty."
        search.assert_not_called()


def test_search_result_count_is_clamped():
    with patch("local.tools.google_search._search_google_async",
               new_callable=AsyncMock, return_value="Google results") as search:
        with patch("local.tools.google_search._browser_endpoint"):
            result = google_search("ollama", max_results=50, timeout=12)
    assert result == "Google results"
    search.assert_awaited_once_with("ollama", 10, 12.0, 300.0, None)


def test_search_result_count_has_minimum_one():
    with patch("local.tools.google_search._search_google_async",
               new_callable=AsyncMock, return_value="Google results") as search:
        result = google_search("ollama", max_results=0)
    assert result == "Google results"
    search.assert_awaited_once_with("ollama", 1, 30.0, 300.0, None)


def test_detects_google_captcha_page():
    assert _is_captcha("https://www.google.com/sorry/index", "<html></html>")
    assert _is_captcha("https://www.google.com/search", "<form id='captcha-form'></form>")
    assert not _is_captcha("https://www.google.com/search", "<div id='search'></div>")


def test_parser_extracts_and_deduplicates_organic_results():
    raw = [
        {"title": "First", "url": "https://one.example/", "snippet": "Snippet"},
        {"title": "First duplicate", "url": "https://one.example/", "snippet": ""},
        {"title": "Second", "url": "https://two.example/", "snippet": "Text"},
        {"title": "", "url": "https://invalid.example/"},
    ]
    assert _parse_results_payload(raw, 5) == [
        {"title": "First", "url": "https://one.example/", "snippet": "Snippet"},
        {"title": "Second", "url": "https://two.example/", "snippet": "Text"},
    ]


def test_parser_respects_result_limit():
    raw = [{"title": f"R{i}", "url": f"https://{i}.example/"} for i in range(5)]
    assert len(_parse_results_payload(raw, 2)) == 2


def test_classifies_google_sign_in_page():
    assert _google_intervention_status(
        "https://accounts.google.com/v3/signin/identifier",
        "<html><title>Sign in</title></html>",
    ) == "google_sign_in_required"


def test_classifies_google_consent_page():
    assert _google_intervention_status(
        "https://consent.google.com/m",
        "<html><title>Consent</title></html>",
    ) == "google_consent_required"


def test_captcha_has_priority_over_other_page_signals():
    assert _google_intervention_status(
        "https://www.google.com/sorry/index",
        "<html><form id='captcha-form'></form></html>",
    ) == "captcha_required"


def test_normal_google_search_page_needs_no_manual_intervention():
    assert _google_intervention_status(
        "https://www.google.com/search?q=winda",
        "<html><div id='search'></div></html>",
    ) is None



def test_google_redirect_is_resolved_without_following_external_destination():
    class RequestContext:
        def __init__(self):
            self.call = None

        async def get(self, url, **kwargs):
            self.call = (url, kwargs)
            return SimpleNamespace(headers={"location": "https://example.com/real-page"})

    request = RequestContext()
    result = asyncio.run(_resolve_google_redirect(
        "https://www.google.com/url?q=https%3A%2F%2Fexample.com%2Freal-page",
        request,
    ))
    assert result == "https://example.com/real-page"
    assert request.call[1]["max_redirects"] == 0
    assert request.call[1]["timeout"] == 5000



def test_google_redirect_resolves_relative_location_to_external_url():
    class RequestContext:
        async def get(self, url, **kwargs):
            return SimpleNamespace(
                headers={"location": "/url?q=https%3A%2F%2Fexample.com%2Frelative"}
            )

    result = asyncio.run(_resolve_google_redirect(
        "https://www.google.com/goto?source=web",
        RequestContext(),
    ))
    assert result == "https://example.com/relative"


def test_browser_endpoint_recovers_saved_chromium_after_winda_restart(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    (profile / "winda-cdp.json").write_text(
        json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8"
    )
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", None)
    monkeypatch.setattr(google_search_module, "_PID", None)
    monkeypatch.setattr(google_search_module, "_pid_is_running", lambda pid: pid == 12345)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: port == 9222)

    endpoint = google_search_module._browser_endpoint()

    assert endpoint == "http://127.0.0.1:9222"
    assert google_search_module._PROCESS is None
    assert google_search_module._PID == 12345
    assert google_search_module._PORT == 9222
