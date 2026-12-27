"""Regression tests for Google search browser-state handling."""

import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock

from local.tools.google_search import (
    _load_context,
    _save_storage_state,
    _search_google_async,
)


def test_storage_state_is_written_as_valid_json_atomically(tmp_path):
    class Context:
        async def storage_state(self):
            return {"cookies": [{"name": "ok", "value": "1"}], "origins": []}

    path = tmp_path / "google_search_state.json"
    asyncio.run(_save_storage_state(Context(), path))

    assert json.loads(path.read_text(encoding="utf-8"))["cookies"][0]["name"] == "ok"
    assert list(tmp_path.glob("*.tmp")) == []


def test_corrupt_storage_state_is_quarantined_and_search_can_continue(tmp_path):
    path = tmp_path / "google_search_state.json"
    path.write_text("{broken", encoding="utf-8")

    class Browser:
        def __init__(self):
            self.calls = []

        async def new_context(self, **kwargs):
            self.calls.append(kwargs)
            if "storage_state" in kwargs:
                raise ValueError("invalid storage state")
            return "fresh-context"

    browser = Browser()
    result = asyncio.run(_load_context(browser, path))

    assert result == "fresh-context"
    assert path.with_name(path.name + ".bak").read_text(encoding="utf-8") == "{broken"
    assert browser.calls[-1].get("storage_state") is None


def test_captcha_does_not_persist_blocked_browser_state(tmp_path, monkeypatch):
    monkeypatch.setattr("local.tools.google_search.get_data_dir", lambda: tmp_path)

    class Locator:
        async def count(self):
            return 0

    class Page:
        url = "https://www.google.com/sorry/index"

        async def goto(self, *args, **kwargs):
            return None

        def locator(self, selector):
            return Locator()

    class Context:
        def __init__(self):
            self.state_calls = 0

        async def new_page(self):
            return Page()

        async def storage_state(self):
            self.state_calls += 1
            return {"cookies": []}

    context = Context()

    class Browser:
        async def new_context(self, **kwargs):
            return context

        async def close(self):
            return None

    class Chromium:
        async def launch(self, **kwargs):
            return Browser()

    class Playwright:
        chromium = Chromium()

    class PlaywrightManager:
        async def __aenter__(self):
            return Playwright()

        async def __aexit__(self, *args):
            return None

    module = types.ModuleType("playwright.async_api")
    module.async_playwright = lambda: PlaywrightManager()
    package = types.ModuleType("playwright")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.async_api", module)

    result = asyncio.run(_search_google_async("test", 3, 5))

    assert "CAPTCHA" in result
    assert context.state_calls == 0
    assert not (tmp_path / "google_search_state.json").exists()
