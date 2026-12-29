"""Google Search through a visible, persistent system Chromium browser.

The browser is started as a normal desktop process with a dedicated Winda
profile and controlled over loopback CDP. CAPTCHA challenges are never solved
automatically: Winda attempts to restore the browser window and focus its tab,
but the desktop OS may prevent foreground activation; the same search waits for
the user to complete the challenge.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import httpx

from local.data_dir import get_data_dir

logger = logging.getLogger(__name__)

_PROCESS: subprocess.Popen | None = None
_PORT: int | None = None
_PID: int | None = None
_PROCESS_LOCK = threading.RLock()
_SEARCH_LOCK = threading.Lock()


def _find_browser() -> str:
    """Find a regular installed Chromium-family browser."""
    configured = os.environ.get("LOCAL2_BROWSER_PATH", "").strip()
    candidates = [configured] if configured else []
    for name in ("chrome", "google-chrome", "google-chrome-stable",
                 "chromium", "chromium-browser", "msedge", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    if os.name == "nt":
        roots = [
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files")),
            Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")),
            Path(os.environ.get("LOCALAPPDATA", "")),
        ]
        for root in roots:
            candidates.extend([
                root / "Google/Chrome/Application/chrome.exe",
                root / "Microsoft/Edge/Application/msedge.exe",
                root / "Chromium/Application/chrome.exe",
            ])
    elif sys_platform_is_macos():
        candidates.extend([
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        ])

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError(
        "Google Search needs an installed Chrome, Edge, or Chromium browser. "
        "Install one, then restart Winda. No headless or stealth fallback is used."
    )


def sys_platform_is_macos() -> bool:
    import sys
    return sys.platform == "darwin"


def _read_cdp_port(profile: Path) -> int | None:
    """Read Chromium's atomically published remote-debugging port."""
    try:
        first_line = (profile / "DevToolsActivePort").read_text(
            encoding="ascii"
        ).splitlines()[0]
        port = int(first_line)
    except (OSError, UnicodeError, ValueError, IndexError):
        return None
    return port if 1 <= port <= 65535 else None


def _windows_pid_is_running(pid: int) -> bool:
    """Check a Windows process with Win32 APIs (os.kill(pid, 0) is invalid there)."""
    import ctypes

    if pid <= 0:
        return False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)
    ]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int

    # PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE, and Win32 errors.
    handle = kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        error = ctypes.get_last_error()
        if error in (5,):
            return True
        if error in (87, 1168):
            return False
        raise OSError(error, "OpenProcess failed")

    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            error = ctypes.get_last_error()
            if error == 5:
                return True
            raise OSError(error, "GetExitCodeProcess failed")
        return exit_code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def _pid_is_running(pid: int) -> bool:
    if os.name == "nt":
        return _windows_pid_is_running(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _cdp_is_alive(port: int) -> bool:
    try:
        response = httpx.get(
            f"http://127.0.0.1:{port}/json/version", timeout=0.75, trust_env=False
        )
        response.raise_for_status()
        return bool(response.json().get("webSocketDebuggerUrl"))
    except Exception:
        return False


def _process_command_line(pid: int) -> str | None:
    """Read a process command line without assuming that a saved PID is ours."""
    try:
        if os.name == "nt":
            result = subprocess.run(
                [
                    "powershell", "-NoProfile", "-NonInteractive", "-Command",
                    f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}'; "
                    "if ($p) { $p.CommandLine }",
                ],
                capture_output=True, text=True, timeout=3, check=False,
            )
        elif Path("/proc").is_dir():
            raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
            return raw.replace(bytes([0]), b" ").decode("utf-8", errors="replace").strip()
        else:
            result = subprocess.run(
                ["ps", "-p", str(int(pid)), "-o", "command="],
                capture_output=True, text=True, timeout=3, check=False,
            )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _process_uses_profile(pid: int, profile: Path) -> bool | None:
    """Return True/False for a matching Winda profile, None if unverifiable."""
    command_line = _process_command_line(pid)
    if not command_line:
        return None
    normalized_command = command_line.replace("\\", "/").replace('"', "").casefold()
    normalized_profile = str(profile.absolute()).replace("\\", "/").casefold()
    pattern = r"--user-data-dir(?:=|\s+)" + re.escape(normalized_profile) + r"(?=\s|$)"
    return re.search(pattern, normalized_command) is not None


def _stop_browser() -> None:
    global _PROCESS, _PORT, _PID
    with _PROCESS_LOCK:
        process, pid, port = _PROCESS, _PID, _PORT
        _PROCESS = None
        _PORT = None
        _PID = None
    profile = get_data_dir() / "google-browser-profile"
    preserve_state = False
    if process is not None and process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=4)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=2)
            except Exception:
                pass
        preserve_state = process.poll() is None
    elif pid is not None and _pid_is_running(pid):
        ownership = _process_uses_profile(pid, profile)
        if ownership is None:
            # Keep the recovery record if ownership cannot be verified.
            preserve_state = True
        elif ownership:
            # The saved PID is safe to terminate only after its command line has
            # been verified as the dedicated Winda browser profile. CDP may be
            # unavailable after a crash, but that does not make the owned process
            # safe to leave behind or require manual cleanup.
            try:
                os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline and _pid_is_running(pid):
                    time.sleep(0.1)
                if (
                    _pid_is_running(pid)
                    and _process_uses_profile(pid, profile) is True
                    and os.name != "nt"
                ):
                    os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            preserve_state = (
                _pid_is_running(pid)
                and _process_uses_profile(pid, profile) is not False
            )
    if not preserve_state:
        try:
            (profile / "winda-cdp.json").unlink(missing_ok=True)
        except OSError:
            pass

atexit.register(_stop_browser)


def _browser_endpoint(timeout: float = 12.0, initial_url: str = "about:blank") -> str:
    global _PROCESS, _PORT, _PID
    with _PROCESS_LOCK:
        if _PROCESS is not None and _PROCESS.poll() is not None:
            _PROCESS = None
            _PORT = None
            _PID = None

        profile = get_data_dir() / "google-browser-profile"
        profile.mkdir(parents=True, exist_ok=True)
        state_path = profile / "winda-cdp.json"

        if _PROCESS is None and _PORT is None and state_path.is_file():
            try:
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                saved_pid, saved_port = int(saved["pid"]), int(saved["port"])
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                state_path.unlink(missing_ok=True)
            else:
                if _pid_is_running(saved_pid):
                    ownership = _process_uses_profile(saved_pid, profile)
                    if ownership is None:
                        raise RuntimeError(
                            "Winda cannot verify ownership of the saved Chromium PID. "
                            "Close the old browser manually before starting Google Search."
                        )
                    if ownership:
                        cdp_alive = _cdp_is_alive(saved_port)
                        # Recheck ownership after the network probe to narrow the
                        # PID-reuse window before attaching to the saved endpoint.
                        ownership_after_probe = _process_uses_profile(saved_pid, profile)
                        if ownership_after_probe is None:
                            raise RuntimeError(
                                "Winda could not re-verify ownership of the saved Chromium PID. "
                                "Close the old browser manually before starting Google Search."
                            )
                        if ownership_after_probe:
                            if cdp_alive:
                                _PID, _PORT = saved_pid, saved_port
                                return f"http://127.0.0.1:{saved_port}"
                            logger.warning(
                                "Stopping verified stale Winda Chromium PID %s with unavailable CDP",
                                saved_pid,
                            )
                            _PID, _PORT = saved_pid, saved_port
                            _stop_browser()
                            if state_path.exists():
                                raise RuntimeError(
                                    "Winda could not stop its verified stale Chromium process. "
                                    "The recovery record was preserved; close that browser manually."
                                )
                state_path.unlink(missing_ok=True)

        if _PROCESS is None:
            executable = _find_browser()
            # Chromium allocates and publishes its own CDP port. Reserving a
            # free port in advance creates a close-then-bind race.
            (profile / "DevToolsActivePort").unlink(missing_ok=True)
            command = [
                executable,
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--new-window",
                initial_url,
            ]
            kwargs = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                      "stderr": subprocess.DEVNULL, "close_fds": True}
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True
            _PROCESS = subprocess.Popen(command, **kwargs)
            _PID = _PROCESS.pid
            _PORT = None

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _PROCESS is None or _PROCESS.poll() is not None:
                _PROCESS = None
                _PORT = None
                _PID = None
                state_path.unlink(missing_ok=True)
                raise RuntimeError("The Google browser exited during startup.")

            if _PORT is None:
                _PORT = _read_cdp_port(profile)
                if _PORT is not None:
                    temp_state = state_path.with_suffix(".tmp")
                    temp_state.write_text(
                        json.dumps({"pid": _PID, "port": _PORT}), encoding="utf-8"
                    )
                    os.replace(temp_state, state_path)

            if _PORT is not None and _cdp_is_alive(_PORT):
                return f"http://127.0.0.1:{_PORT}"
            time.sleep(0.2)

        if _PROCESS is not None and _PROCESS.poll() is None:
            failed_process = _PROCESS
            _PROCESS = None
            _PORT = None
            _PID = None
            try:
                failed_process.terminate()
                failed_process.wait(timeout=3)
            except Exception:
                try:
                    failed_process.kill()
                    failed_process.wait(timeout=2)
                except Exception:
                    logger.warning("Could not stop Chromium after CDP startup timeout")
            try:
                state_path.unlink(missing_ok=True)
                (profile / "DevToolsActivePort").unlink(missing_ok=True)
            except OSError:
                pass
            raise TimeoutError(
                f"Google browser did not expose its debugging endpoint within {timeout:.0f}s; "
                "the Winda-owned browser process was stopped."
            )
        raise TimeoutError(
            f"Google browser did not expose its debugging endpoint within {timeout:.0f}s. "
            "A browser left by an earlier Winda process may still be running; close that "
            "window and retry."
        )


def _is_captcha(url: str, html: str) -> bool:
    lower = html.lower()
    markers = (
        "unusual traffic",
        "verify you're human",
        "verify you are human",
        "подтвердите, что вы не робот",
        "подтвердите, что вы человек",
        "необычный трафик",
        "lalu lintas tidak biasa",
        "aktivitas tidak biasa",
        "verifikasi bahwa anda manusia",
    )
    return (
        "/sorry/" in url.lower()
        or "captcha-form" in lower
        or ("iframe" in lower and "recaptcha" in lower)
        or "g-recaptcha" in lower
        or any(marker in lower for marker in markers)
    )


def _google_intervention_status(url: str, html: str) -> str | None:
    """Identify Google pages that need a person before search can continue."""
    if _is_captcha(url, html):
        return "captcha_required"
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if (
        host == "accounts.google.com"
        or "servicelogin" in path
        or path.startswith("/signin")
        or ('type="email"' in html.lower() and 'type="password"' in html.lower())
    ):
        return "google_sign_in_required"
    lower = html.lower()
    if (
        host == "consent.google.com"
        or path.startswith("/consent")
        or "before you continue to google" in lower
        or "прежде чем продолжить" in lower
        or "sebelum melanjutkan" in lower
    ):
        return "google_consent_required"
    return None


def _parse_results_payload(payload: dict, max_results: int) -> list[dict]:
    results = []
    seen = set()
    for item in payload:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not title or not url or url in seen:
            continue
        seen.add(url)
        results.append({"title": title, "url": url,
                        "snippet": str(item.get("snippet") or "").strip()})
        if len(results) >= max_results:
            break
    return results


def _is_google_redirect_wrapper(url: str) -> bool:
    """Identify Google URL/goto wrappers that must not escape as result links."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return (
        parsed.scheme in ("http", "https")
        and parsed.hostname in ("google.com", "www.google.com")
        and parsed.path.startswith(("/goto", "/url"))
    )


def _require_resolved_google_redirects(results: list[dict]) -> None:
    """Fail the Google result set rather than returning opaque redirect URLs."""
    unresolved = [
        str(item.get("title") or "untitled result")
        for item in results
        if _is_google_redirect_wrapper(str(item.get("url") or ""))
    ]
    if unresolved:
        titles = ", ".join(unresolved[:3])
        raise RuntimeError(
            "Google returned unresolved redirect wrappers for "
            f"{titles}; refusing to pass unusable result links to the model."
        )


async def _capture_redirect_with_browser(context, url: str) -> str:
    """Capture the first external redirect URL and abort before loading its page."""
    if context is None or not hasattr(context, "new_page"):
        return url
    page = await context.new_page()
    captured = []

    async def intercept(route):
        request_url = route.request.url
        parsed = urlparse(request_url)
        host = (parsed.hostname or "").lower()
        is_google = host == "google.com" or host.endswith(".google.com")
        if parsed.scheme in ("http", "https") and host and not is_google:
            if not captured:
                captured.append(request_url)
            await route.abort()
        else:
            await route.continue_()

    try:
        await page.route("**/*", intercept)
        try:
            await page.goto(url, wait_until="commit", timeout=5000)
        except Exception:
            # The expected external request is deliberately aborted.
            pass
    finally:
        try:
            await page.unroute("**/*", intercept)
        except Exception:
            pass
        await page.close()
    return captured[0] if captured else url


async def _resolve_google_redirect(url: str, browser_context=None) -> str:
    """Resolve Google's redirect wrapper without loading the external destination."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in (
        "google.com", "www.google.com"
    ):
        return url
    if not (parsed.path.startswith("/goto") or parsed.path.startswith("/url")):
        return url
    try:
        request_context = getattr(browser_context, "request", browser_context)
        if request_context is not None and hasattr(request_context, "get"):
            response = await request_context.get(url, max_redirects=0, timeout=5000)
            location = response.headers.get("location", "")
        else:
            location = ""
        target_url = urljoin(url, location) if location else url
        target = urlparse(target_url)
        if target.scheme in ("http", "https") and target.netloc:
            if target.hostname not in ("google.com", "www.google.com"):
                return target_url
            if target.path.startswith(("/url", "/goto")):
                for key in ("url", "q"):
                    value = parse_qs(target.query).get(key, [""])[0]
                    external = urlparse(value)
                    if external.scheme in ("http", "https") and external.netloc:
                        return value
        params = parse_qs(parsed.query)
        for key in ("url", "q"):
            value = params.get(key, [""])[0]
            external = urlparse(value)
            if external.scheme in ("http", "https") and external.netloc:
                return value
        # Some Google /goto URLs use opaque redirect tokens. Resolve them in
        # Chromium, aborting the first external request before the target loads.
        return await _capture_redirect_with_browser(browser_context, url)
    except Exception:
        logger.debug("Could not resolve Google redirect %s", url, exc_info=True)
        return url


async def _bring_browser_to_front(page, browser) -> None:
    """Restore a minimized Chromium window and request focus for its active search tab.

    The desktop OS may deny foreground activation even when CDP succeeds.
    """
    try:
        cdp = await browser.new_browser_cdp_session()
        targets = await cdp.send("Target.getTargets")
        page_target = next(
            (
                item for item in targets.get("targetInfos", [])
                if item.get("type") == "page" and item.get("url") == page.url
            ),
            None,
        )
        if page_target:
            window = await cdp.send(
                "Browser.getWindowForTarget",
                {"targetId": page_target["targetId"]},
            )
            window_id = window.get("windowId")
            if window_id is not None:
                await cdp.send("Browser.setWindowBounds", {
                    "windowId": window_id,
                    "bounds": {"windowState": "normal"},
                })
        await cdp.detach()
    except Exception:
        logger.debug("Could not restore the Chromium OS window through CDP", exc_info=True)
    try:
        await page.bring_to_front()
    except Exception:
        logger.debug("Could not bring the Google page to the front", exc_info=True)


def _raise_if_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Google search cancelled by the client.")


async def _search_google_async(query: str, max_results: int, timeout: float,
                               captcha_timeout: float = 120, on_captcha=None,
                               cancel_event=None) -> str:
    _raise_if_cancelled(cancel_event)
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError("Google Search requires the Playwright Python package.") from exc

    params = urlencode({"q": query, "num": max(10, max_results + 5), "hl": "en"})
    search_url = f"https://www.google.com/search?{params}"
    # Open the requested Google URL as the browser's initial page instead of
    # exposing a blank window while the CDP client is being attached.
    endpoint = await asyncio.to_thread(_browser_endpoint, 12.0, search_url)
    _raise_if_cancelled(cancel_event)
    page_deadline = time.monotonic() + max(5.0, timeout)
    captcha_deadline = None
    async with async_playwright() as playwright:
        browser = await playwright.chromium.connect_over_cdp(endpoint, timeout=10000)
        try:
            _raise_if_cancelled(cancel_event)
            context = browser.contexts[0] if browser.contexts else await browser.new_context()
            # Reuse the visible tab opened with the Winda-owned browser. Creating a
            # second tab and closing it after the search leaves the user looking at
            # the original about:blank tab, even when navigation succeeded.
            pages = getattr(context, "pages", None) or []
            page = pages[0] if pages else await context.new_page()
            try:
                await _bring_browser_to_front(page, browser)
                current_intervention = None
                _raise_if_cancelled(cancel_event)
                try:
                    await page.goto(
                        search_url,
                        wait_until="commit",
                        timeout=min(15000, max(5000, int((page_deadline - time.monotonic()) * 1000))),
                    )
                    logger.info("Google navigation committed: url=%s", page.url)
                    # Focusing about:blank before navigation does not guarantee that
                    # the newly navigated search tab remains the foreground window.
                    await _bring_browser_to_front(page, browser)
                except Exception as navigation_error:
                    # A slow CAPTCHA/interstitial can time out navigation while
                    # still leaving a usable challenge page in the browser.
                    try:
                        initial_html = await page.content()
                    except Exception:
                        raise navigation_error
                    if not _google_intervention_status(page.url, initial_html):
                        raise RuntimeError(
                            f"Google navigation failed at {page.url or 'about:blank'}: {navigation_error}"
                        ) from navigation_error
                _raise_if_cancelled(cancel_event)
                while True:
                    _raise_if_cancelled(cancel_event)
                    html = await page.content()
                    intervention = _google_intervention_status(page.url, html)
                    if intervention:
                        if captcha_deadline is None:
                            captcha_deadline = time.monotonic() + max(1.0, captcha_timeout)
                        if intervention != current_intervention:
                            current_intervention = intervention
                            await _bring_browser_to_front(page, browser)
                            messages = {
                                "captcha_required": (
                                    "Google needs a CAPTCHA check. Complete it in the visible browser; "
                                    "this search will continue automatically."
                                ),
                                "google_sign_in_required": (
                                    "Google is asking for sign-in. Sign in to your Google account in "
                                    "the visible Winda browser; this search will continue automatically."
                                ),
                                "google_consent_required": (
                                    "Google is asking for a consent choice. Review and complete it in "
                                    "the visible Winda browser; this search will continue automatically."
                                ),
                            }
                            if on_captcha:
                                on_captcha({"status": intervention, "message": messages[intervention]})
                        _raise_if_cancelled(cancel_event)
                        if time.monotonic() >= captcha_deadline:
                            raise TimeoutError(
                                "Google's manual verification or sign-in was not completed before "
                                "manual_captcha_timeout expired."
                            )
                        await asyncio.sleep(1)
                        _raise_if_cancelled(cancel_event)
                        try:
                            await page.wait_for_load_state("domcontentloaded", timeout=1500)
                        except Exception:
                            pass
                        continue

                    if current_intervention is not None:
                        current_intervention = None
                        # Keep one total intervention deadline for this search.
                        # Google can show multiple CAPTCHA/consent pages in sequence;
                        # resolving one must not restart the user's wait budget.
                        # The original navigation deadline may have elapsed while
                        # the user was completing CAPTCHA/sign-in/consent.
                        page_deadline = time.monotonic() + max(5.0, timeout)
                        if on_captcha:
                            on_captcha({
                                "status": "search_resuming",
                                "message": "Google verification is complete. Winda is resuming the search.",
                            })
                    _raise_if_cancelled(cancel_event)
                    if await page.locator("#search").count():
                        break
                    if time.monotonic() >= page_deadline:
                        raise TimeoutError(
                            "Google did not load a searchable results page; "
                            f"the visible browser is at {page.url or 'about:blank'}."
                        )
                    await asyncio.sleep(0.5)

                _raise_if_cancelled(cancel_event)
                raw = await page.evaluate("""(limit) => {
                    const out = [];
                    const seen = new Set();
                    const root = document.querySelector('#search');
                    if (!root) return out;
                    for (const h3 of root.querySelectorAll('h3')) {
                        if (out.length >= limit) break;
                        const a = h3.closest('a');
                        if (!a || !a.href || seen.has(a.href)) continue;
                        const u = new URL(a.href);
                        if (!['http:', 'https:'].includes(u.protocol)) continue;
                        seen.add(a.href);
                        const card = h3.closest('.MjjYud') || h3.closest('.N54PNb')
                            || h3.parentElement?.parentElement?.parentElement;
                        const title = h3.innerText.trim();
                        const snippetNode = card?.querySelector(
                            '.VwiC3b,[data-sncf],.IsZvec,.aCOpRe,[data-content-feature="1"]'
                        );
                        let snippet = snippetNode?.innerText?.trim() || '';
                        if (!snippet && card) {
                            const cardLines = (card.innerText || '')
                                .split(/\\n+/).map(line => line.trim()).filter(Boolean);
                            const titleIndex = cardLines.indexOf(title);
                            const candidates = titleIndex >= 0
                                ? cardLines.slice(titleIndex + 1) : cardLines;
                            snippet = candidates
                                .filter(line => line !== title
                                    && !line.includes(u.hostname)
                                    && !/^https?:\\/\\//i.test(line))
                                .join(' ').slice(0, 500);
                        }
                        if (!snippet) {
                            snippet = card?.querySelector('[aria-label]')?.getAttribute('aria-label') || '';
                        }
                        out.push({title, url: a.href, snippet});
                    }
                    return out;
                }""", max_results)
                _raise_if_cancelled(cancel_event)
                results = _parse_results_payload(raw, max_results)
                if not results:
                    raise RuntimeError(
                        "Google results page loaded, but no organic results could be parsed "
                        "(parse_drift). The page was not treated as an empty search."
                    )
                _raise_if_cancelled(cancel_event)
                resolved = await asyncio.gather(*[
                    _resolve_google_redirect(item["url"], context) for item in results
                ])
                _raise_if_cancelled(cancel_event)
                for item, url in zip(results, resolved):
                    item["url"] = url
                _require_resolved_google_redirects(results)
                lines = [f"[{date.today()}] Google Search (local browser): {query}\n"]
                for index, item in enumerate(results, 1):
                    lines.append(f"{index}. {item['title']}\n   URL: {item['url']}")
                    if item["snippet"]:
                        lines.append(f"   {item['snippet']}")
                    lines.append("")
                return "\n".join(lines)
            finally:
                # Keep the search tab visible so the user can inspect results or
                # complete any follow-up interaction in the dedicated browser.
                logger.debug("Leaving the Winda Google search tab open.")
        finally:
            # Disconnect the CDP client only; do not close the user's browser process.
            try:
                await asyncio.wait_for(browser.close(), timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("Timed out disconnecting the Google CDP browser session.")


async def _search_google_with_deadline(*args) -> str:
    """Put a hard ceiling around navigation, manual verification, and cleanup."""
    navigation_timeout = max(5.0, float(args[2]))
    captcha_timeout = max(1.0, float(args[3]))
    # A CAPTCHA can be followed by a fresh results-page load, so reserve
    # one navigation window on each side of the manual verification window.
    total_budget = navigation_timeout * 2 + captcha_timeout + 30.0
    try:
        return await asyncio.wait_for(_search_google_async(*args), timeout=total_budget)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(
            f"Google search exceeded its {total_budget:.0f}s safety deadline."
        ) from exc


def google_search(query: str, max_results: int = 5, timeout: float = 30,
                  captcha_timeout: float = 120, on_captcha=None, cancel_event=None) -> str:
    """Search Google; pause for manual CAPTCHA completion when needed."""
    query = query.strip()
    if not query:
        return "Search query is empty."
    _raise_if_cancelled(cancel_event)
    args = (query, max(1, min(int(max_results), 10)), float(timeout),
            float(captcha_timeout), on_captcha, cancel_event)
    # Do not let a stale/hung browser search block every later request. If another
    # search still owns the browser, fail fast so WebSearchTool can use DDGS.
    if not _SEARCH_LOCK.acquire(timeout=2.0):
        raise TimeoutError(
            "Another Google browser search is still active; use the backup provider."
        )
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_search_google_with_deadline(*args))
        # Preserve the synchronous tool API when called from an async host.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="google-search") as pool:
            return pool.submit(lambda: asyncio.run(_search_google_with_deadline(*args))).result()
    finally:
        _SEARCH_LOCK.release()
