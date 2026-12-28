"""Regression test for invoking the sync adapter inside asyncio."""
import asyncio
from unittest.mock import AsyncMock, patch

from local.tools.google_search import google_search


def test_google_search_inside_running_event_loop():
    async def run():
        with patch(
            "local.tools.google_search._search_google_async",
            new_callable=AsyncMock,
            return_value="results",
        ) as search:
            result = google_search("query")
            assert result == "results"
            search.assert_awaited_once_with("query", 5, 30.0, 300.0, None, None)

    asyncio.run(run())
