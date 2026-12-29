"""Tests for the visible CDP Google Search adapter."""
from unittest.mock import AsyncMock, patch
import asyncio
import threading
import pytest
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
    search.assert_awaited_once_with("ollama", 10, 12.0, 120.0, None, None)


def test_search_result_count_has_minimum_one():
    with patch("local.tools.google_search._search_google_async",
               new_callable=AsyncMock, return_value="Google results") as search:
        result = google_search("ollama", max_results=0)
    assert result == "Google results"
    search.assert_awaited_once_with("ollama", 1, 30.0, 120.0, None, None)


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



def test_bring_browser_to_front_restores_minimized_os_window():
    calls = []

    class FakeCDP:
        async def send(self, method, params=None):
            calls.append((method, params))
            if method == "Target.getTargets":
                return {"targetInfos": [{
                    "type": "page", "url": "https://www.google.com/sorry/",
                    "targetId": "target-1",
                }]}
            if method == "Browser.getWindowForTarget":
                return {"windowId": 7}
            return {}

        async def detach(self):
            calls.append(("detach", None))

    class FakeBrowser:
        async def new_browser_cdp_session(self):
            return FakeCDP()

    class FakePage:
        url = "https://www.google.com/sorry/"
        brought_to_front = False
        async def bring_to_front(self):
            self.brought_to_front = True

    page = FakePage()
    asyncio.run(google_search_module._bring_browser_to_front(page, FakeBrowser()))
    assert ("Browser.setWindowBounds", {
        "windowId": 7, "bounds": {"windowState": "normal"},
    }) in calls
    assert page.brought_to_front is True


def test_captcha_detection_supports_non_english_challenge_text():
    assert _is_captcha(
        "https://www.google.com/search",
        "<html><body>Подтвердите, что вы не робот</body></html>",
    )
    assert _is_captcha(
        "https://www.google.com/search",
        "<html><body>Verifikasi bahwa Anda manusia</body></html>",
    )


def test_intervention_cycle_notifies_repeated_captcha_after_consent():
    from types import SimpleNamespace

    pages = [
        ("https://www.google.com/sorry/index", "<form id='captcha-form'></form>"),
        ("https://consent.google.com/m", "<title>Consent</title>"),
        ("https://www.google.com/sorry/index", "<form id='captcha-form'></form>"),
        ("https://www.google.com/search?q=winda", "<div id='search'></div>"),
    ]

    class Locator:
        async def count(self):
            return 1 if page.url.endswith("winda") else 0

    class FakePage:
        def __init__(self):
            self.url = pages[0][0]
            self.index = -1

        async def goto(self, *args, **kwargs):
            return None

        async def content(self):
            self.index += 1
            self.url, html = pages[self.index]
            return html

        async def bring_to_front(self):
            return None

        async def wait_for_load_state(self, *args, **kwargs):
            return None

        def locator(self, selector):
            return Locator()

        async def evaluate(self, script, limit):
            return [{"title": "Result", "url": "https://example.com", "snippet": "Snippet"}]

        async def close(self):
            return None

    page = FakePage()

    class FakeContext:
        request = object()
        async def new_page(self):
            return page

    class FakeBrowser:
        contexts = [FakeContext()]
        async def close(self):
            return None

    class FakeChromium:
        async def connect_over_cdp(self, *args, **kwargs):
            return FakeBrowser()

    class FakePlaywrightContext:
        async def __aenter__(self):
            return SimpleNamespace(chromium=FakeChromium())
        async def __aexit__(self, *args):
            return None

    events = []
    with patch("playwright.async_api.async_playwright", return_value=FakePlaywrightContext()), \
         patch("local.tools.google_search._browser_endpoint", return_value="http://127.0.0.1:9222"), \
         patch("local.tools.google_search.asyncio.sleep", new=AsyncMock()):
        result = asyncio.run(google_search_module._search_google_async(
            "winda", 3, 10, 30, on_captcha=events.append
        ))

    assert "Result" in result
    assert [event["status"] for event in events] == [
        "captcha_required",
        "google_consent_required",
        "captcha_required",
        "search_resuming",
    ]


def test_google_search_fails_fast_when_another_search_holds_browser_lock(monkeypatch):
    class BusyLock:
        def acquire(self, timeout=None):
            return False

    monkeypatch.setattr(google_search_module, "_SEARCH_LOCK", BusyLock())
    with pytest.raises(TimeoutError, match="Another Google browser search is still active"):
        google_search("winda")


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


def test_opaque_google_redirect_is_captured_without_loading_destination():
    class FakeRoute:
        def __init__(self):
            self.request = SimpleNamespace(url="https://example.com/final")
            self.aborted = False

        async def abort(self):
            self.aborted = True

        async def continue_(self):
            raise AssertionError("external redirect should be aborted")

    class FakePage:
        def __init__(self):
            self.handler = None
            self.route_obj = FakeRoute()

        async def route(self, pattern, handler):
            self.handler = handler

        async def goto(self, *args, **kwargs):
            await self.handler(self.route_obj)
            raise RuntimeError("navigation aborted")

        async def unroute(self, *args, **kwargs):
            return None

        async def close(self):
            return None

    class FakeRequest:
        async def get(self, *args, **kwargs):
            return SimpleNamespace(headers={})

    class FakeContext:
        request = FakeRequest()
        async def new_page(self):
            return page

    page = FakePage()
    result = asyncio.run(_resolve_google_redirect(
        "https://www.google.com/goto?url=opaque-token",
        FakeContext(),
    ))
    assert result == "https://example.com/final"
    assert page.route_obj.aborted is True


def test_browser_endpoint_stops_owned_process_when_cdp_startup_times_out(tmp_path, monkeypatch):
    class FakeProcess:
        def __init__(self):
            self.terminated = False
        def poll(self):
            return None
        def terminate(self):
            self.terminated = True
        def wait(self, timeout=None):
            return 0
        def kill(self):
            self.terminated = True

    process = FakeProcess()
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", process)
    monkeypatch.setattr(google_search_module, "_PORT", 9222)
    monkeypatch.setattr(google_search_module, "_PID", 12345)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: False)

    with pytest.raises(TimeoutError, match="Winda-owned browser process was stopped"):
        google_search_module._browser_endpoint(timeout=0)

    assert process.terminated is True
    assert google_search_module._PROCESS is None
    assert google_search_module._PORT is None
    assert google_search_module._PID is None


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
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: True)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: port == 9222)

    endpoint = google_search_module._browser_endpoint()

    assert endpoint == "http://127.0.0.1:9222"
    assert google_search_module._PROCESS is None
    assert google_search_module._PID == 12345
    assert google_search_module._PORT == 9222



def test_process_uses_profile_requires_matching_command_line(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    matching = f'chrome --user-data-dir="{profile}" --remote-debugging-port=9222'
    monkeypatch.setattr(google_search_module, "_process_command_line", lambda pid: matching)
    assert google_search_module._process_uses_profile(12345, profile) is True

    monkeypatch.setattr(
        google_search_module,
        "_process_command_line",
        lambda pid: "chrome --user-data-dir=/other/profile",
    )
    assert google_search_module._process_uses_profile(12345, profile) is False

    monkeypatch.setattr(
        google_search_module,
        "_process_command_line",
        lambda pid: f"chrome --user-data-dir=/other/profile --log-path={profile}",
    )
    assert google_search_module._process_uses_profile(12345, profile) is False

    monkeypatch.setattr(google_search_module, "_process_command_line", lambda pid: None)
    assert google_search_module._process_uses_profile(12345, profile) is None


def test_browser_endpoint_does_not_reuse_saved_pid_for_unrelated_process(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    state_path = profile / "winda-cdp.json"
    state_path.write_text(json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8")
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", None)
    monkeypatch.setattr(google_search_module, "_PID", None)
    monkeypatch.setattr(google_search_module, "_pid_is_running", lambda pid: pid == 12345)
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: False)
    monkeypatch.setattr(google_search_module, "_find_browser", lambda: "chrome")
    class FakeProcess:
        pid = 23456
        def poll(self):
            return None
        def terminate(self):
            return None
        def wait(self, timeout=None):
            return 0
        def kill(self):
            return None

    process = FakeProcess()
    def fake_popen(command, **kwargs):
        assert "--remote-debugging-port=0" in command
        (profile / "DevToolsActivePort").write_text(
            "9333" + chr(10) + "/devtools/browser/fake-id" + chr(10),
            encoding="ascii",
        )
        return process
    monkeypatch.setattr(google_search_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: port == 9333)

    assert google_search_module._browser_endpoint(timeout=0.5) == "http://127.0.0.1:9333"
    assert google_search_module._PID == 23456
    assert google_search_module._PORT == 9333
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"pid": 23456, "port": 9333}


def test_stop_browser_does_not_signal_reused_unrelated_pid(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    (profile / "winda-cdp.json").write_text(
        json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8"
    )
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", 9222)
    monkeypatch.setattr(google_search_module, "_PID", 12345)
    monkeypatch.setattr(google_search_module, "_pid_is_running", lambda pid: True)
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: False)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: True)
    calls = []
    monkeypatch.setattr(google_search_module.os, "kill", lambda pid, sig: calls.append((pid, sig)))

    google_search_module._stop_browser()

    assert calls == []
    assert not (profile / "winda-cdp.json").exists()



def test_stop_browser_preserves_recovery_record_when_pid_ownership_is_unknown(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    state_path = profile / "winda-cdp.json"
    state_path.write_text(json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8")
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", 9222)
    monkeypatch.setattr(google_search_module, "_PID", 12345)
    monkeypatch.setattr(google_search_module, "_pid_is_running", lambda pid: True)
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: None)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: True)
    calls = []
    monkeypatch.setattr(google_search_module.os, "kill", lambda pid, sig: calls.append((pid, sig)))

    google_search_module._stop_browser()

    assert calls == []
    assert state_path.exists()


def test_stop_browser_terminates_verified_owned_browser_even_if_cdp_is_down(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    state_path = profile / "winda-cdp.json"
    state_path.write_text(json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8")
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", 9222)
    monkeypatch.setattr(google_search_module, "_PID", 12345)
    alive = {"value": True}
    monkeypatch.setattr(
        google_search_module, "_pid_is_running",
        lambda pid: alive["value"] if pid == 12345 else False,
    )
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: True)
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: False)
    calls = []

    def fake_kill(pid, sig):
        calls.append((pid, sig))
        if sig == google_search_module.signal.SIGTERM:
            alive["value"] = False

    monkeypatch.setattr(google_search_module.os, "kill", fake_kill)

    google_search_module._stop_browser()

    assert calls == [(12345, google_search_module.signal.SIGTERM)]
    assert not state_path.exists()



def test_browser_endpoint_fails_closed_if_saved_pid_ownership_changes_during_probe(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    state_path = profile / "winda-cdp.json"
    state_path.write_text(json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8")
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", None)
    monkeypatch.setattr(google_search_module, "_PID", None)
    monkeypatch.setattr(google_search_module, "_pid_is_running", lambda pid: True)
    ownership_results = iter([True, None])
    monkeypatch.setattr(
        google_search_module,
        "_process_uses_profile",
        lambda pid, path: next(ownership_results),
    )
    monkeypatch.setattr(google_search_module, "_cdp_is_alive", lambda port: True)

    with pytest.raises(RuntimeError, match="could not re-verify ownership"):
        google_search_module._browser_endpoint()

    assert state_path.exists()
    assert google_search_module._PROCESS is None



def test_google_search_rejects_unresolved_redirect_wrappers():
    from local.tools.google_search import _require_resolved_google_redirects

    with pytest.raises(RuntimeError, match="unresolved redirect wrappers"):
        _require_resolved_google_redirects([
            {
                "title": "Opaque result",
                "url": "https://www.google.com/goto?token=opaque",
            },
        ])


def test_google_search_accepts_direct_links_after_redirect_resolution():
    from local.tools.google_search import _require_resolved_google_redirects

    _require_resolved_google_redirects([
        {"title": "Direct result", "url": "https://example.com/article"},
        {"title": "Google homepage", "url": "https://www.google.com/search?q=winda"},
    ])



def test_google_search_checks_cancellation_before_starting_browser():
    cancel_event = threading.Event()
    cancel_event.set()
    with patch("local.tools.google_search._browser_endpoint") as browser:
        with pytest.raises(InterruptedError, match="cancelled by the client"):
            asyncio.run(
                google_search_module._search_google_async(
                    "query", 3, 10, cancel_event=cancel_event
                )
            )
    browser.assert_not_called()


def test_google_search_stops_waiting_for_captcha_when_cancelled():
    from types import SimpleNamespace

    cancel_event = threading.Event()
    events = []

    class FakePage:
        url = "https://www.google.com/sorry/index"

        async def goto(self, *args, **kwargs):
            return None

        async def content(self):
            return "<form id='captcha-form'></form>"

        async def bring_to_front(self):
            return None

        close_calls = 0

        async def close(self):
            self.close_calls += 1

    page = FakePage()

    class FakeContext:
        def __init__(self):
            self.pages = [page]

        async def new_page(self):
            raise AssertionError("Google search should reuse the visible browser tab")

    class FakeBrowser:
        contexts = [FakeContext()]

        async def close(self):
            return None

    class FakeChromium:
        async def connect_over_cdp(self, *args, **kwargs):
            return FakeBrowser()

    class FakePlaywrightContext:
        async def __aenter__(self):
            return SimpleNamespace(chromium=FakeChromium())

        async def __aexit__(self, *args):
            return None

    def on_captcha(event):
        events.append(event)
        cancel_event.set()

    with patch("playwright.async_api.async_playwright", return_value=FakePlaywrightContext()), \
         patch("local.tools.google_search._browser_endpoint", return_value="http://127.0.0.1:9222"), \
         patch("local.tools.google_search._bring_browser_to_front", new=AsyncMock()):
        with pytest.raises(InterruptedError, match="cancelled by the client"):
            asyncio.run(
                google_search_module._search_google_async(
                    "query", 3, 10, 30, on_captcha=on_captcha,
                    cancel_event=cancel_event,
                )
            )

    assert [event["status"] for event in events] == ["captcha_required"]
    assert page.close_calls == 0



def test_browser_endpoint_restarts_verified_owned_process_with_stale_cdp(tmp_path, monkeypatch):
    profile = tmp_path / "google-browser-profile"
    profile.mkdir()
    state_path = profile / "winda-cdp.json"
    state_path.write_text(json.dumps({"pid": 12345, "port": 9222}), encoding="utf-8")
    monkeypatch.setattr(google_search_module, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(google_search_module, "_PROCESS", None)
    monkeypatch.setattr(google_search_module, "_PORT", None)
    monkeypatch.setattr(google_search_module, "_PID", None)
    alive = {"value": True}
    monkeypatch.setattr(
        google_search_module, "_pid_is_running",
        lambda pid: alive["value"] if pid == 12345 else False,
    )
    monkeypatch.setattr(google_search_module, "_process_uses_profile", lambda pid, path: True)
    monkeypatch.setattr(
        google_search_module, "_cdp_is_alive",
        lambda port: port == 9333,
    )
    calls = []

    def fake_kill(pid, sig):
        calls.append((pid, sig))
        if sig == google_search_module.signal.SIGTERM:
            alive["value"] = False

    monkeypatch.setattr(google_search_module.os, "kill", fake_kill)
    monkeypatch.setattr(google_search_module, "_find_browser", lambda: "chrome")
    class FakeProcess:
        pid = 23456

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    def fake_popen(command, **kwargs):
        assert "--remote-debugging-port=0" in command
        (profile / "DevToolsActivePort").write_text(
            "9333" + chr(10) + "/devtools/browser/fake-id" + chr(10),
            encoding="ascii",
        )
        return FakeProcess()

    monkeypatch.setattr(
        google_search_module.subprocess,
        "Popen",
        fake_popen,
    )

    assert google_search_module._browser_endpoint() == "http://127.0.0.1:9333"
    assert calls == [(12345, google_search_module.signal.SIGTERM)]
    assert json.loads(state_path.read_text(encoding="utf-8")) == {
        "pid": 23456,
        "port": 9333,
    }



def test_windows_pid_is_running_uses_process_exit_code(monkeypatch):
    import ctypes

    class FakeFunction:
        def __init__(self, callback):
            self.callback = callback
        def __call__(self, *args):
            return self.callback(*args)

    class FakeKernel32:
        def __init__(self, exit_code):
            self.closed = []
            self.OpenProcess = FakeFunction(lambda *args: 1234)
            def get_exit_code(handle, output):
                output._obj.value = exit_code
                return 1
            self.GetExitCodeProcess = FakeFunction(get_exit_code)
            self.CloseHandle = FakeFunction(lambda handle: self.closed.append(handle) or 1)

    kernel = FakeKernel32(259)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    assert google_search_module._windows_pid_is_running(12345) is True
    assert kernel.closed == [1234]

    kernel = FakeKernel32(0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    assert google_search_module._windows_pid_is_running(12345) is False
    assert kernel.closed == [1234]


def test_windows_pid_is_running_handles_invalid_pid(monkeypatch):
    import ctypes

    class FakeFunction:
        def __init__(self, callback):
            self.callback = callback
        def __call__(self, *args):
            return self.callback(*args)

    class FakeKernel32:
        OpenProcess = FakeFunction(lambda *args: None)
        GetExitCodeProcess = FakeFunction(lambda *args: 0)
        CloseHandle = FakeFunction(lambda *args: 1)

    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: FakeKernel32(), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 87, raising=False)
    assert google_search_module._windows_pid_is_running(12345) is False


def test_windows_pid_is_running_treats_access_denied_as_running(monkeypatch):
    import ctypes

    class FakeFunction:
        def __init__(self, callback):
            self.callback = callback
        def __call__(self, *args):
            return self.callback(*args)

    class FakeKernel32:
        OpenProcess = FakeFunction(lambda *args: None)
        GetExitCodeProcess = FakeFunction(lambda *args: 0)
        CloseHandle = FakeFunction(lambda *args: 1)

    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: FakeKernel32(), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    assert google_search_module._windows_pid_is_running(12345) is True
