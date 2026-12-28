"""Tests for the visible CDP Google Search adapter."""
from unittest.mock import AsyncMock, patch

from local.tools.google_search import (
    _google_intervention_status, _is_captcha, _parse_results_payload, google_search,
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
