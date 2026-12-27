"""Minimal Google Search backend for LoCAL2.

Uses Playwright Chromium directly instead of running an external MCP process.
Only Google search results are implemented; page fetching remains in WebFetchTool.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

from local.data_dir import get_data_dir

logger = logging.getLogger(__name__)

_CAPTCHA_MESSAGE = (
    "Google blocked this automated search with a CAPTCHA or "
    "rate limit. Try again later; no results were retrieved."
)


def _remaining_ms(deadline: float) -> int:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Google search exceeded its overall timeout.")
    return max(1, int(remaining * 1000))


async def _load_context(browser, cookie_path: Path):
    kwargs = {"locale": "en-US", "viewport": {"width": 1280, "height": 900}}
    if cookie_path.is_file():
        try:
            return await browser.new_context(storage_state=str(cookie_path), **kwargs)
        except Exception as exc:
            # A truncated or invalid state file must not permanently disable search.
            backup = cookie_path.with_name(cookie_path.name + ".bak")
            try:
                os.replace(cookie_path, backup)
            except OSError:
                logger.warning("Could not quarantine invalid Google state file: %s", exc)
            else:
                logger.warning("Invalid Google state file moved to %s", backup)
    return await browser.new_context(**kwargs)


async def _save_storage_state(context, cookie_path: Path) -> None:
    """Persist browser state atomically so interruption cannot corrupt the file."""
    cookie_path.parent.mkdir(parents=True, exist_ok=True)
    state = await context.storage_state()
    fd, temp_name = tempfile.mkstemp(
        prefix=cookie_path.name + ".", suffix=".tmp", dir=str(cookie_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, cookie_path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


async def _search_google_async(query: str, max_results: int, timeout: float) -> str:
    """Search Google in Chromium and return titles, URLs, and snippets."""
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Google search requires Playwright. Install project dependencies, "
            "then run: python -m playwright install chromium"
        ) from exc

    cookie_path = get_data_dir() / "google_search_state.json"
    params = urlencode({"q": query, "num": max(10, max_results + 5), "hl": "en"})
    search_url = f"https://www.google.com/search?{params}"
    deadline = time.monotonic() + max(1.0, float(timeout))
    should_persist_state = False

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(
                headless=True, timeout=_remaining_ms(deadline)
            )
        except Exception as exc:
            error_text = str(exc).lower()
            if "executable doesn't exist" in error_text or "browser has been closed" in error_text:
                raise RuntimeError(
                    "Google Search needs Chromium. Install it with: "
                    "python -m playwright install chromium"
                ) from exc
            raise
        context = None
        page = None
        try:
            context = await asyncio.wait_for(
                _load_context(browser, cookie_path),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            page = await asyncio.wait_for(
                context.new_page(),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            await page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=_remaining_ms(deadline),
            )

            # Reject optional cookies; do not silently consent on the user's behalf.
            for selector in (
                "button:has-text('Reject all')",
                "button:has-text('Alle ablehnen')",
                "button:has-text('Tout refuser')",
                "button:has-text('Rechazar todo')",
            ):
                try:
                    button = page.locator(selector)
                    if await button.count():
                        await button.first.click(
                            timeout=min(1500, _remaining_ms(deadline))
                        )
                        break
                except TimeoutError:
                    raise
                except Exception:
                    pass

            if "/sorry/" in page.url or await page.locator(
                "form[action*='sorry'], iframe[src*='recaptcha'], #captcha-form"
            ).count():
                return _CAPTCHA_MESSAGE

            await page.locator("div#search").wait_for(
                state="visible", timeout=_remaining_ms(deadline)
            )

            results = await asyncio.wait_for(
                page.evaluate(
                    """(limit) => {
                        const out = [];
                        const seen = new Set();
                        const cards = document.querySelectorAll(
                            'div#search div.MjjYud, div#search div.g'
                        );
                        for (const card of cards) {
                            if (out.length >= limit) break;
                            const heading = card.querySelector('a[href^="http"] h3');
                            if (!heading) continue;
                            const link = heading.closest('a');
                            if (!link || seen.has(link.href)) continue;
                            seen.add(link.href);
                            const snippet = card.querySelector(
                                'div.VwiC3b, div[data-sncf], div.IsZvec, span.aCOpRe'
                            );
                            out.push({
                                title: heading.innerText.trim(),
                                url: link.href,
                                snippet: snippet ? snippet.innerText.trim() : ''
                            });
                        }
                        return out;
                    }""",
                    max_results,
                ),
                timeout=max(0.001, deadline - time.monotonic()),
            )

            if not results:
                return f"[{date.today()}] Google returned no parseable results for: {query}"

            should_persist_state = True
            lines = [f"[{date.today()}] Google Search: {query}\n"]
            for index, result in enumerate(results[:max_results], 1):
                lines.append(f"{index}. {result['title']}")
                lines.append(f"   URL: {result['url']}")
                if result.get("snippet"):
                    lines.append(f"   {result['snippet']}")
                lines.append("")
            return "\n".join(lines)

        except Exception as exc:
            logger.warning("Google search failed for %r: %s", query, exc)
            if page is not None and "/sorry/" in page.url:
                return _CAPTCHA_MESSAGE
            raise
        finally:
            if context is not None:
                if should_persist_state:
                    try:
                        await _save_storage_state(context, cookie_path)
                    except Exception:
                        logger.debug("Could not persist Google browser state", exc_info=True)
                await browser.close()


def google_search(query: str, max_results: int = 5, timeout: float = 30) -> str:
    """Synchronous entry point used by WebSearchTool."""
    query = query.strip()
    if not query:
        return "Search query is empty."
    safe_timeout = max(1.0, float(timeout))
    coroutine_args = (query, max(1, min(int(max_results), 10)), safe_timeout)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_search_google_async(*coroutine_args))

    # asyncio.run() cannot be nested in the caller's event loop. Playwright's
    # async API must run on its own loop, so isolate it in a worker thread.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="google-search") as pool:
        return pool.submit(
            lambda: asyncio.run(_search_google_async(*coroutine_args))
        ).result()
