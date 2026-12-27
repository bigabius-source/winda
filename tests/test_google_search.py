"""Tests for the native Playwright Google search adapter."""

from unittest.mock import AsyncMock, patch

from local.tools.google_search import google_search


def test_empty_query_returns_without_starting_browser():
    with patch("local.tools.google_search._search_google_async") as search:
        assert google_search("   ") == "Search query is empty."
        search.assert_not_called()


def test_search_result_count_is_clamped():
    with patch(
        "local.tools.google_search._search_google_async",
        new_callable=AsyncMock,
        return_value="Google results",
    ) as search:
        result = google_search("ollama", max_results=50, timeout=12)
    assert result == "Google results"
    search.assert_awaited_once_with("ollama", 10, 12)


def test_search_result_count_has_minimum_one():
    with patch(
        "local.tools.google_search._search_google_async",
        new_callable=AsyncMock,
        return_value="Google results",
    ) as search:
        google_search("ollama", max_results=0)
    search.assert_awaited_once_with("ollama", 1, 30)
