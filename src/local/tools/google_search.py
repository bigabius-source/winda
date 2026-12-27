"""Minimal Google Search backend for LoCAL2.

Uses Playwright Chromium directly instead of running an external MCP process.
Only Google search results are implemented; page fetching remains in WebFetchTool.
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from urllib.parse import urlencode

from local.data_dir import get_data_dir

logger = logging.getLogger(__name__)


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

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        context = None
        page = None
        try:
            context_kwargs = {"locale": "en-US", "viewport": {"width": 1280, "height": 900}}
            if cookie_path.is_file():
                context_kwargs["storage_state"] = str(cookie_path)
            context = await browser.new_context(**context_kwargs)
            page = await context.new_page()
            await page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=int(timeout * 1000),
            )

            # Prefer rejecting optional cookies; do not silently consent on the
            # user's behalf. Google may omit this dialog entirely.
            for selector in (
                "button:has-text('Reject all')",
                "button:has-text('Alle ablehnen')",
                "button:has-text('Tout refuser')",
                "button:has-text('Rechazar todo')",
            ):
                try:
                    button = page.locator(selector)
                    if await button.count():
                        await button.first.click(timeout=1500)
                        break
                except Exception:
                    pass

            if "/sorry/" in page.url or await page.locator(
                "form[action*='sorry'], iframe[src*='recaptcha'], #captcha-form"
            ).count():
                return (
                    "Google blocked this automated search with a CAPTCHA or "
                    "rate limit. Try again later; no results were retrieved."
                )

            await page.locator("div#search").wait_for(
                state="visible", timeout=int(timeout * 1000)
            )

            results = await page.evaluate(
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
            )

            if not results:
                return f"[{date.today()}] Google returned no parseable results for: {query}"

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
                return (
                    "Google blocked this automated search with a CAPTCHA or "
                    "rate limit. Try again later; no results were retrieved."
                )
            raise
        finally:
            if context is not None:
                try:
                    await context.storage_state(path=str(cookie_path))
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
