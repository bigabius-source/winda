"""Minimal LAN chat bridge for Google AI Mode running in an existing Chrome."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from local.ollama_bridge import OllamaBridge

DATA_DIR = Path.home() / ".local2"
ACCESS_FILE = DATA_DIR / "remote_access.json"
SETTINGS_FILE = DATA_DIR / "winda_settings.json"
DEFAULT_CDP_URL = "remote-debugging://chrome"
AI_MODE_URL = "https://www.google.com/ai"
PORT = 8765


def _load_or_create_pin() -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        payload = json.loads(ACCESS_FILE.read_text(encoding="utf-8"))
        pin = str(payload.get("pin", ""))
        if len(pin) == 8 and pin.isdigit():
            return pin
    except (OSError, ValueError, TypeError):
        pass
    pin = f"{secrets.randbelow(100_000_000):08d}"
    temporary = ACCESS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pin": pin}, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, ACCESS_FILE)
    try:
        os.chmod(ACCESS_FILE, 0o600)
    except OSError:
        pass
    return pin


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=40)


class BrowserBridge:
    """Keep one Chrome connection alive and serialize all chat turns on one worker."""

    def __init__(self, cdp_url: str = DEFAULT_CDP_URL) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.cdp_url = cdp_url
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="winda-browser")
        self._playwright = None
        self._browser = None
        self._page = None

    @staticmethod
    def _prompt_box(page):
        candidates = (
            "textarea",
            '[contenteditable="true"][role="textbox"]',
            '[contenteditable="true"]',
            'input[type="text"]',
        )
        for selector in candidates:
            locator = page.locator(selector)
            for index in range(min(locator.count(), 8)):
                item = locator.nth(index)
                try:
                    if item.is_visible() and item.is_enabled():
                        return item
                except Exception:
                    continue
        raise RuntimeError(
            "Поле ввода Google AI Mode не найдено. Проверьте, что страница "
            "Google AI Mode открылась и аккаунт имеет к ней доступ."
        )

    def _get_page(self):
        from playwright.sync_api import sync_playwright

        if self._playwright is None:
            self._playwright = sync_playwright().start()
        if self._browser is None or not self._browser.is_connected():
            try:
                self._browser = self._playwright.chromium.connect_over_cdp(
                    self.cdp_url, timeout=120000, no_defaults=True, is_local=True
                )
            except Exception as exc:
                self._browser = None
                raise RuntimeError(
                    "Chrome не подключён. Включите Remote debugging в "
                    "chrome://inspect/#remote-debugging и подтвердите запрос Allow "
                    "в Chrome. Winda не запускает второй браузер."
                ) from exc
            self._page = None

        if not self._browser.contexts:
            raise RuntimeError("Chrome подключён, но доступный профиль не найден.")
        context = self._browser.contexts[0]
        if self._page is None or self._page.is_closed():
            # Reuse the existing AI Mode conversation first. If there is no
            # AI Mode page yet, repurpose an existing Google tab instead of
            # creating another tab on every retry or after a DOM-marker change.
            self._page = next(
                (page for page in context.pages if self._is_ai_mode_url(page.url)),
                None,
            )
            if self._page is None:
                self._page = next(
                    (
                        page for page in context.pages
                        if (urlsplit(page.url).hostname or "").lower() == "google.com"
                        or (urlsplit(page.url).hostname or "").lower().endswith(".google.com")
                    ),
                    None,
                )

            if self._page is None:
                # No Google tab exists: create exactly one background target.
                # Keep its Page object even while Chrome initially reports about:blank.
                existing_pages = set(context.pages)
                created_pages = []

                def remember_new_page(page) -> None:
                    created_pages.append(page)

                context.on("page", remember_new_page)
                cdp = self._browser.new_browser_cdp_session()
                try:
                    cdp.send(
                        "Target.createTarget",
                        {"url": AI_MODE_URL, "background": True},
                    )
                finally:
                    cdp.detach()
                deadline = time.monotonic() + 15
                try:
                    while time.monotonic() < deadline:
                        self._page = next(
                            (page for page in created_pages if page not in existing_pages),
                            None,
                        ) or next(
                            (page for page in context.pages if page not in existing_pages),
                            None,
                        )
                        if self._page is not None:
                            break
                        time.sleep(0.05)
                finally:
                    context.remove_listener("page", remember_new_page)
                if self._page is None:
                    raise RuntimeError(
                        "Не удалось создать фоновую вкладку Google AI Mode."
                    )

        # Route identity is the stable contract. DOM labels and response markers
        # are presentation details and must not cause Winda to reject a valid tab.
        if not self._is_ai_mode_url(self._page.url):
            self._page.goto(
                AI_MODE_URL,
                wait_until="domcontentloaded",
                timeout=30000,
            )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not self._is_ai_mode_url(self._page.url):
            time.sleep(0.1)
        if not self._is_ai_mode_url(self._page.url):
            raise RuntimeError(
                "Chrome не перешёл на маршрут Google AI Mode. "
                "Проверьте доступ к AI Mode и при необходимости подтвердите CAPTCHA."
            )
        return self._page

    @staticmethod
    def _is_ai_mode_url(url: str) -> bool:
        """Accept only Google's AI Mode route, never a standard Search results page."""
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").lower()
            if not (host == "google.com" or host.endswith(".google.com")):
                return False
            path = parsed.path.rstrip("/")
            # Google can move an active AI Mode conversation to its internal
            # /search?udm=50 route. That route is accepted only after the page-level
            # AI Mode response marker is verified by _is_ai_mode_page().
            return path == "/ai" or (
                path == "/search" and parse_qs(parsed.query).get("udm") == ["50"]
            )
        except ValueError:
            return False

    @staticmethod
    def _is_ai_mode_page(page) -> bool:
        """Verify the AI Mode UI when Google uses its internal conversation URL."""
        if not BrowserBridge._is_ai_mode_url(page.url):
            return False
        if urlsplit(page.url).path.rstrip("/") == "/ai":
            return True
        try:
            return bool(page.evaluate(
                """() => {
                  const text = document.body?.innerText || '';
                  // The internal /search?udm=50 route is also used by AI Mode's
                  // empty landing screen, where no response marker exists yet.
                  // Require the actual AI Mode workspace plus its composer and
                  // chat controls; a normal Search page must never pass this test.
                  const hasWorkspaceHeading = /(?:^|\\n)\\s*(?:Режим ИИ|AI Mode)\\s*(?:\\n|$)/i.test(text);
                  const hasChatControls = /(?:Новый чат|Поиск цепочек|New chat|Search threads)/i.test(text);
                  const hasComposer = !!document.querySelector(
                    'textarea, [contenteditable="true"][role="textbox"], [contenteditable="true"]'
                  );
                  const hasResponseMarker = /(?:Ответ в режиме ИИ|AI Mode response)/i.test(text);
                  return hasResponseMarker || (hasWorkspaceHeading && hasChatControls && hasComposer);
                }"""
            ))
        except Exception:
            return False

    @staticmethod
    def _extract_response(page, prompt: str) -> dict[str, Any]:
        """Extract the latest AI response and its media/links, not the Google page chrome."""
        return page.evaluate(
            """async (prompt) => {
              const marker = /(?:Ответ в режиме ИИ(?:,\\s*исходный запрос)?|AI Mode response)/i;
              const currentUrl = new URL(location.href);
              const currentPath = currentUrl.pathname.replace(/\\/+$/, '');
              const isAiModeRoute = currentPath === '/ai' ||
                (currentPath === '/search' && currentUrl.searchParams.get('udm') === '50');
              const hasAiModeResponse = /(?:Ответ в режиме ИИ|AI Mode response)/i
                .test(document.body?.innerText || '');
              if (!isAiModeRoute || (currentPath !== '/ai' && !hasAiModeResponse)) {
                return {answer: '', links: [], images: [], busy: false, mediaPending: false};
              }
              let root = document.querySelector('main') || document.body;
              // Google sometimes renders the AI answer outside the selected <main>.
              if (!marker.test(root.innerText || '')) root = document.body;
              const busyText = /(?:обрабатывает ваш запрос|(?:изображение|картинк[ау])\\s+(?:генерируется|создаётся)|generating|thinking\\.{0,3})/i;
              const normalizeText = value => String(value || '').replace(/\\s+/g, ' ').trim();
              const normalizedPrompt = normalizeText(prompt);
              const markerNodes = [...root.querySelectorAll('*')].filter((el) => {
                const text = (el.innerText || '').trim();
                return text && marker.test(text) && text.length < 30000;
              });
              // Prefer the response whose explicit AI Mode header contains this exact
              // prompt. If Google changes the header format, fall back to the newest
              // response marker in document order, never the first stale conversation.
              const matchingNodes = markerNodes.filter(el =>
                normalizeText(el.innerText).includes(normalizedPrompt)
              );
              const nodes = (matchingNodes.length ? matchingNodes : markerNodes.slice(-1))
                .sort((a, b) => (a.innerText || '').length - (b.innerText || '').length);
              let container = null;
              for (const node of nodes) {
                let current = node;
                for (let depth = 0; current && current !== root && depth < 64; depth++, current = current.parentElement) {
                  const text = (current.innerText || '').trim();
                  if (text.length > prompt.length + 35 &&
                      current.querySelector('p, table, img, a, [role="img"]')) {
                    container = current;
                    break;
                  }
                }
                if (container) break;
              }
              if (!container) {
                const candidates = [...root.querySelectorAll('[role="article"], article, [data-attrid]')];
                container = candidates.reverse().find((el) => {
                  const text = (el.innerText || '').trim();
                  return text.length > prompt.length + 40 &&
                    text.length < 18000 &&
                    !text.includes('Чат в режиме ИИ') &&
                    marker.test(text);
                }) || null;
              }
              // If Google changes its nested response wrappers, use the page root only
              // when it contains the explicit AI response marker. Text is then sliced at
              // that marker; page chrome before it is never returned.
              if (!container && marker.test(root.innerText || '')) container = root;
              if (!container) {
                return {answer: '', links: [], images: [], busy: false, mediaPending: false};
              }
              const rootFallback = container === root;
              // Read from the live DOM: innerText on a detached clone can collapse
              // block boundaries into textContent, so the response marker is no longer
              // at the start of a line and the extractor returns an empty answer.
              const ignoredLines = new Set();
              for (const el of container.querySelectorAll('button, nav, header, footer, form, [role="navigation"], [role="toolbar"], [aria-hidden="true"]')) {
                for (const line of (el.innerText || '').split('\\n')) {
                  const value = line.trim();
                  if (value) ignoredLines.add(value);
                }
              }
              const lines = (container.innerText || '').split('\\n')
                .map(x => x.trim()).filter(x => x && !ignoredLines.has(x));
              // Rejoin text split by Google accessibility selection markers.
              for (let i = 1; i < lines.length; i++) {
                if (lines[i] !== '[Начало выделения]') continue;
                const end = lines.indexOf('[Конец выделения]', i + 1);
                if (end <= i) continue;
                const merged = ((lines[i - 1] || '') + lines.slice(i + 1, end).join('') +
                  (lines[end + 1] || '')).replace(/\\s+([.,!?;:])/g, '$1');
                lines.splice(i - 1, end - i + 3, merged);
                i = Math.max(0, i - 2);
              }
              // Google also builds navigation and controls from generic DIVs. Start after
              // the explicit AI response marker instead of enumerating every page label.
              let markerLineIndex = -1;
              for (let i = 0; i < lines.length; i++) {
                if (!/^(?:Ответ в режиме ИИ(?:,\\s*исходный запрос)?|AI Mode response)/i.test(lines[i])) continue;
                if (normalizeText(lines[i]).includes(normalizedPrompt)) markerLineIndex = i;
              }
              if (markerLineIndex < 0) {
                for (let i = 0; i < lines.length; i++) {
                  if (/^(?:Ответ в режиме ИИ(?:,\\s*исходный запрос)?|AI Mode response)/i.test(lines[i])) {
                    markerLineIndex = i;
                  }
                }
              }
              // Without the marker, return nothing rather than leaking the surrounding page.
              const responseLines = markerLineIndex >= 0 ? lines.slice(markerLineIndex + 1) : [];
              const sourceLabels = new Set([...container.querySelectorAll('a[href]')]
                .filter(a => !/(^|\\.)google\\./i.test(new URL(a.href).hostname))
                .map(a => (a.innerText || a.getAttribute('aria-label') || '').trim())
                .filter(label => label.length > 8));
              const cleaned = [];
              let skipSourceLines = 0;
              for (const line of responseLines) {
                if (skipSourceLines > 0) {
                  skipSourceLines--;
                  continue;
                }
                if (/^(?:www\\.)?[a-z0-9-]+(?:\\.[a-z0-9-]+)+(?:\\/.*)?$/i.test(line)) {
                  // Source cards render as domain, title, then a descriptive snippet.
                  skipSourceLines = 2;
                  continue;
                }
                if (sourceLabels.has(line)) {
                  skipSourceLines = 1;
                  continue;
                }
                if (/^\\[(?:Начало|Конец) выделения\\]$/i.test(line)) continue;
                if (line === prompt || line.includes('Чат в режиме ИИ:')) continue;
                if (/^(?:Ответ в режиме ИИ(?:,\\s*исходный запрос)?|AI Mode response|Перейти к предыдущему запросу|Ответ от режима ИИ готов\\.?|Справка по использованию специальных возможностей)$/i.test(line)) continue;
                if (/^(?:Экспортировать в Таблицы|Экспорт в Google Таблицы…?|Таблица создана\\.?|Открыть Таблицы|Показать все|Свернуть|Общее|0 файлов)$/i.test(line)) continue;
                if (/^(?:Скопировано|Не удалось скопировать|Не удалось перенести таблицу|Повторите попытку позже|Копировать|Поделиться|Хороший ответ|Плохой ответ|Об этом ответе|Спасибо, что сообщили нам)/i.test(line)) continue;
                if (/^(?:Google Погода|Google Weather)$/i.test(line)) continue;
                if (/^В этом ответе используются данные, предоставленные сервисом/i.test(line)) continue;
                if (cleaned[cleaned.length - 1] !== line) cleaned.push(line);
              }
              const answerText = cleaned.join('\\n');
              const expectsGeneratedImage = /\\b(?:draw|paint)\\b|\\b(?:generate|create)\\b.{0,30}\\b(?:image|picture|illustration)\\b|нарисуй|изобрази|сгенерируй|создай.{0,24}(?:картин|изображен)/i.test(prompt);
              const links = (rootFallback ? [] : [...container.querySelectorAll('a[href]')]).map(a => ({
                title: (a.innerText || a.getAttribute('aria-label') || '').trim(),
                url: a.href
              })).filter(x => x.title && answerText.includes(x.title) &&
                /^https?:\\/\\//i.test(x.url) &&
                !/(^|\\.)google\\./i.test(new URL(x.url).hostname));
              const displayAnswer = expectsGeneratedImage
                ? answerText.split(/\\n(?=Другие варианты и стили изображения|Other image variations and styles)/i)[0]
                : answerText;
              let mediaScope = rootFallback ? null : container;
              let generatedLabel = null;
              if (expectsGeneratedImage) {
                generatedLabel = [...container.querySelectorAll('*')].filter(el =>
                  /^Вот сгенерированное изображение\\.?$/i.test((el.innerText || '').trim())
                ).at(-1) || null;
                // Keep the whole answer scope: Google places "other variants" after
                // the primary Nano Banana image, outside the primary image's wrapper.
                // The size and document-order checks below exclude page chrome and
                // unrelated images that appear before the generated-image marker.
                mediaScope = generatedLabel ? container : null;
              }
              const imageSelector = 'img, [role="img"], canvas, [style*="background-image"]';
              const imageNodes = mediaScope ? [...mediaScope.querySelectorAll(imageSelector)].filter(el => {
                const rect = el.getBoundingClientRect();
                if (rect.width < 160 || rect.height < 120) return false;
                if (expectsGeneratedImage) {
                  const alt = (el.alt || el.getAttribute('aria-label') || '').toLowerCase();
                  const isGenerated = /изображение, сгенерированное ии|ai[- ]generated image/.test(alt);
                  const followsGeneratedMarker = !!generatedLabel &&
                    !!(generatedLabel.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING);
                  return isGenerated || followsGeneratedMarker;
                }
                return true;
              }) : [];
              const mediaPending = !!mediaScope && (imageNodes.some(el => {
                const source = el.getAttribute('src') || el.getAttribute('data-src') || el.currentSrc || '';
                const hasUsableSource = /^(?:https?:\\/\\/|blob:|data:image\\/)/i.test(source) &&
                  (!/^https?:\\/\\//i.test(source) || new URL(source).origin !== location.origin);
                return (el.tagName === 'IMG' && hasUsableSource && !el.complete) ||
                  el.getAttribute('aria-busy') === 'true';
              }) || [...mediaScope.querySelectorAll('[aria-busy="true"], [role="progressbar"]')].length > 0);
              const images = await Promise.all(imageNodes.map(async el => {
                const rawSrc = el.getAttribute('src') || '';
                let src = /^(?:https?:\\/\\/|blob:|data:image\\/)/i.test(rawSrc) ? rawSrc : '';
                const width = el.naturalWidth || el.width || el.clientWidth || 0;
                const height = el.naturalHeight || el.height || el.clientHeight || 0;
                if (el.tagName === 'CANVAS') {
                  try { src = el.toDataURL('image/png'); } catch (_) {}
                } else if (el.tagName === 'IMG') {
                  if (!src && /^(?:https?:\\/\\/|blob:|data:image\\/)/i.test(el.currentSrc || '')) src = el.currentSrc;
                  if (!src && /^(?:https?:\\/\\/|blob:|data:image\\/)/i.test(el.getAttribute('data-src') || '')) src = el.getAttribute('data-src');
                  if (!src && el.getAttribute('srcset') && /^(?:https?:\\/\\/|blob:|data:image\\/)/i.test(el.currentSrc || '')) src = el.currentSrc;
                  if (/^blob:/i.test(src)) {
                    try {
                      const blob = await fetch(src).then(response => response.blob());
                      src = await new Promise((resolve, reject) => {
                        const reader = new FileReader();
                        reader.onload = () => resolve(reader.result);
                        reader.onerror = reject;
                        reader.readAsDataURL(blob);
                      });
                    } catch (_) {}
                  } else if (/^https?:\\/\\//i.test(src) && el.complete && el.naturalWidth) {
                    try {
                      const canvas = document.createElement('canvas');
                      canvas.width = el.naturalWidth;
                      canvas.height = el.naturalHeight;
                      canvas.getContext('2d').drawImage(el, 0, 0);
                      const data = canvas.toDataURL('image/png');
                      if (data.length < 12000000) src = data;
                    } catch (_) {}
                  }
                }
                if (!src && el.style.backgroundImage) {
                  const match = el.style.backgroundImage.match(/url\(["']?(.*?)["']?\)/);
                  if (match) src = match[1];
                }
                const usable = /^(?:https?:\\/\\/|data:image\/)/i.test(src) &&
                  (!/^https?:\\/\\//i.test(src) || new URL(src).origin !== location.origin);
                return {src: usable ? src : '', alt: el.alt || el.getAttribute('aria-label') || '', width, height};
              })).then(items => items.filter(x => x.src && x.width >= 160 && x.height >= 120));
              const generationBusy = busyText.test(container.innerText || '');
              return {
                answer: displayAnswer,
                linksTitle: expectsGeneratedImage ? 'Другие варианты и стили изображения' : 'Ссылки',
                links: [...new Map(links.map(x => [x.url, x])).values()].slice(0, 30),
                images: [...new Map(images.map(x => [x.src, x])).values()].slice(0, 12),
                busy: generationBusy,
                mediaPending
              };
            }""",
            prompt,
        )

    @staticmethod
    def _expects_generated_image(prompt: str) -> bool:
        return bool(
            re.search(
                r"\b(?:draw|paint)\b|\b(?:generate|create|make)\b.{0,40}\b(?:image|picture|illustration)\b|нарисуй|изобрази|сгенерируй|создай.{0,32}(?:картин|изображен|рисунок)|сделай.{0,24}(?:картин|изображен|рисунок)",
                prompt,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _google_prompt(prompt: str) -> str:
        """Make image-generation intent explicit so AI Mode does not return a web image search."""
        if not BrowserBridge._expects_generated_image(prompt):
            return prompt
        return (
            "Создай новое изображение с помощью встроенной генерации изображений "
            "Google AI Mode (Nano Banana). Не выполняй поиск существующих фотографий "
            "и не подбирай картинки из интернета. Сгенерируй именно новое изображение "
            "по этому описанию: " + prompt
        )

    @staticmethod
    def _download_generated_image(
        page, timeout_ms: int, prompt: str
    ) -> dict[str, Any] | None:
        """Download the image through Chrome's CDP download events."""
        button = page.locator(
            'button[aria-label="Скачать это изображение, сгенерированное ИИ"]'
        ).last
        cdp = None
        download_dir = None
        state: dict[str, Any] = {}
        try:
            belongs_to_prompt = page.evaluate(
                """({prompt}) => {
                  const buttons = [...document.querySelectorAll(
                    'button[aria-label="Скачать это изображение, сгенерированное ИИ"]'
                  )];
                  const labels = [...document.querySelectorAll('*')].filter(el =>
                    /^Вот сгенерированное изображение\\.?$/i.test((el.innerText || '').trim())
                  );
                  const button = buttons.at(-1);
                  const label = labels.at(-1);
                  if (!button || !label) return false;
                  // The prompt and its generated answer are not guaranteed to share a
                  // nearby ancestor. Compare page order and ensure the button follows
                  // the newest image marker, rather than re-downloading an older image.
                  const text = document.body?.innerText || '';
                  const promptIndex = text.lastIndexOf(prompt);
                  const imageIndex = text.lastIndexOf('Вот сгенерированное изображение');
                  const buttonFollowsImage = !!(
                    label.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING
                  );
                  return promptIndex >= 0 && imageIndex > promptIndex && buttonFollowsImage;
                }""",
                {"prompt": prompt},
            )
            if not belongs_to_prompt or not button.is_visible() or not button.is_enabled():
                return None

            browser = page.context.browser
            if browser is None:
                raise RuntimeError("Не удалось получить подключённый Chrome для скачивания.")
            page_cdp = page.context.new_cdp_session(page)
            try:
                frame_id = page_cdp.send("Page.getFrameTree")["frameTree"]["frame"]["id"]
            finally:
                page_cdp.detach()

            download_dir = Path(tempfile.mkdtemp(prefix="winda-image-", dir=DATA_DIR))
            cdp = browser.new_browser_cdp_session()

            def on_download_will_begin(event: dict[str, Any]) -> None:
                if event.get("frameId") == frame_id:
                    state.update(event)

            def on_download_progress(event: dict[str, Any]) -> None:
                if event.get("guid") == state.get("guid"):
                    state.update(event)

            cdp.on("Browser.downloadWillBegin", on_download_will_begin)
            cdp.on("Browser.downloadProgress", on_download_progress)
            # connect_over_cdp(no_defaults=True) intentionally skips Playwright's
            # default Browser.setDownloadBehavior call. Explicitly enable download
            # events and route this short-lived download into a private temp folder.
            cdp.send(
                "Browser.setDownloadBehavior",
                {
                    "behavior": "allowAndName",
                    "downloadPath": str(download_dir),
                    "eventsEnabled": True,
                },
            )

            deadline = time.monotonic() + max(1, timeout_ms) / 1000
            button.click(timeout=max(1, int((deadline - time.monotonic()) * 1000)))
            # Keep the Playwright sync event loop pumping while CDP events arrive.
            # Blocking waits would prevent its callbacks from running.
            while (
                time.monotonic() < deadline
                and state.get("state") not in {"completed", "canceled"}
            ):
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                page.wait_for_timeout(min(50, remaining_ms))
            if not state.get("guid") or state.get("state") not in {"completed", "canceled"}:
                return None
            if state.get("state") != "completed":
                raise RuntimeError("Chrome отменил скачивание изображения.")

            guid = state.get("guid")
            if not guid:
                raise RuntimeError("Chrome не сообщил идентификатор скачанного файла.")
            path = Path(state.get("filePath") or (download_dir / guid))
            if not path.is_file():
                path = download_dir / guid
            if not path.is_file():
                raise RuntimeError("Chrome сообщил о завершении, но файл изображения не найден.")
            image_bytes = path.read_bytes()
            if not image_bytes:
                raise RuntimeError("Google скачал пустой файл изображения.")

            filename = state.get("suggestedFilename") or path.name
            mime_type = mimetypes.guess_type(filename)[0] or "image/png"
            encoded = base64.b64encode(image_bytes).decode("ascii")
            return {
                "src": f"data:{mime_type};base64,{encoded}",
                "alt": "Изображение, сгенерированное ИИ",
                "width": 0,
                "height": 0,
                "filename": filename,
            }
        except Exception as exc:
            from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

            if isinstance(exc, PlaywrightTimeoutError):
                return None
            raise RuntimeError(f"Не удалось скачать сгенерированное изображение: {exc}") from exc
        finally:
            if cdp is not None:
                if state.get("guid") and state.get("state") != "completed":
                    try:
                        cdp.send("Browser.cancelDownload", {"guid": state["guid"]})
                    except Exception:
                        pass
                try:
                    # Restore Chrome's normal user-configured download behavior.
                    cdp.send(
                        "Browser.setDownloadBehavior",
                        {"behavior": "default", "eventsEnabled": False},
                    )
                except Exception:
                    pass
                try:
                    cdp.detach()
                except Exception:
                    pass
            if download_dir is not None:
                shutil.rmtree(download_dir, ignore_errors=True)

    def _send_prompt_worker(self, prompt: str) -> dict[str, Any]:
        page = self._get_page()
        if not self._is_ai_mode_url(page.url):
            raise RuntimeError(
                "Открыта не вкладка Google AI Mode. "
                "Winda не будет отправлять запрос в обычный поиск."
            )
        image_prompt = self._expects_generated_image(prompt)
        google_prompt = self._google_prompt(prompt)
        box = self._prompt_box(page)
        box.fill(google_prompt)
        box.press("Enter")
        deadline = time.monotonic() + (120 if image_prompt else 180)
        last_snapshot = ""
        stable_since = None
        result: dict[str, Any] = {"answer": "", "links": [], "images": []}
        while time.monotonic() < deadline:
            time.sleep(0.25 if image_prompt else 1)
            if not self._is_ai_mode_url(page.url):
                raise RuntimeError(
                    "Google покинул маршрут AI Mode во время запроса. "
                    "Проверьте вкладку Chrome и повторите запрос."
                )
            try:
                current = self._extract_response(page, google_prompt)
            except Exception:
                continue
            answer = current.get("answer", "").strip()
            images = current.get("images") or []
            if image_prompt:
                # Preserve every usable image already exposed in the answer DOM,
                # including the "other variants" thumbnails. The dedicated download
                # button remains a fallback for Nano Banana's primary image, whose
                # DOM <img> may expose only an empty/placeholder src.
                result = current
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                downloaded = self._download_generated_image(page, remaining_ms, prompt)
                if downloaded:
                    existing = result.get("images") or []
                    result["images"] = [downloaded] + [
                        item for item in existing if item.get("src") != downloaded.get("src")
                    ]
                    break
                if result.get("images"):
                    break
                continue
            if current.get("busy"):
                stable_since = None
                continue
            # Pending decorative/media assets must not block ordinary text replies.
            if len(answer) < 35 and not images:
                stable_since = None
                continue
            snapshot = json.dumps(
                {"answer": answer, "links": current.get("links", []), "images": images},
                ensure_ascii=False,
                sort_keys=True,
            )
            if snapshot != last_snapshot:
                last_snapshot = snapshot
                stable_since = None
                result = current
                continue
            stable_since = stable_since or time.monotonic()
            stable_for = time.monotonic() - stable_since
            if stable_for < 3:
                continue
            result = current
            break
        if image_prompt and not result.get("images"):
            raise RuntimeError(
                "Google AI Mode не успел подготовить и скачать изображение за 120 секунд. "
                "Проверьте вкладку Chrome и повторите запрос."
            )
        if not result.get("answer") and not result.get("images"):
            raise RuntimeError(
                "Google AI Mode не вернул ответ за отведённое время. "
                "Проверьте вкладку Chrome: возможно, требуется вручную пройти CAPTCHA, "
                "войти в аккаунт или подтвердить доступ."
            )
        return {
            "answer": result.get("answer", "").strip(),
            "links": result.get("links", []),
            "images": result.get("images", []),
            "url": page.url,
        }

    def send_prompt(self, prompt: str) -> dict[str, Any]:
        try:
            return self._executor.submit(self._send_prompt_worker, prompt).result(timeout=600)
        except TimeoutError as exc:
            raise RuntimeError("Истекло время ожидания ответа Google AI Mode.") from exc

    def close(self) -> None:
        def stop_worker() -> None:
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None
                self._browser = None
                self._page = None

        try:
            self._executor.submit(stop_worker).result(timeout=8)
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)


PIN = _load_or_create_pin()
CDP_URL = os.environ.get("WINDA_CDP_URL", DEFAULT_CDP_URL)
bridge = BrowserBridge(CDP_URL)
ollama_agent = OllamaBridge(bridge)


def _validated_settings(payload: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    values = dict(current)
    if "base_url" in payload:
        url = str(payload["base_url"]).strip().rstrip("/")
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise HTTPException(status_code=422, detail="Укажите корректный адрес сервера.")
        values["base_url"] = url
    if "model" in payload:
        model = str(payload["model"]).strip()
        if not model or len(model) > 120:
            raise HTTPException(status_code=422, detail="Укажите корректное имя модели.")
        values["model"] = model
    if "system_prompt" in payload:
        prompt = str(payload["system_prompt"])
        if not prompt.strip() or len(prompt) > 30000:
            raise HTTPException(status_code=422, detail="Промпт должен содержать от 1 до 30000 символов.")
        values["system_prompt"] = prompt
    ranges = {
        "num_ctx": (4096, 131072, int), "history_messages": (2, 40, int),
        "history_chars": (1000, 32000, int), "temperature": (0.0, 2.0, float),
        "top_p": (0.0, 1.0, float), "top_k": (1, 200, int),
        "repeat_penalty": (0.5, 2.0, float), "seed": (-1, 2147483647, int),
        "num_predict": (64, 32768, int), "timeout_seconds": (30, 600, int),
    }
    for key, (minimum, maximum, kind) in ranges.items():
        if key in payload:
            try:
                value = kind(payload[key])
            except (TypeError, ValueError):
                raise HTTPException(status_code=422, detail=f"Некорректное значение параметра {key}.")
            if not minimum <= value <= maximum:
                raise HTTPException(status_code=422, detail=f"Параметр {key} вне допустимого диапазона.")
            values[key] = value
    if "extra_options" in payload:
        extra = payload["extra_options"]
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Дополнительные параметры должны быть корректным JSON.") from exc
        if not isinstance(extra, dict) or len(extra) > 50:
            raise HTTPException(status_code=422, detail="Дополнительные параметры должны быть JSON-объектом до 50 полей.")
        reserved = {"num_ctx", "temperature", "top_p", "top_k", "repeat_penalty", "seed", "num_predict"}
        if reserved.intersection(extra):
            raise HTTPException(status_code=422, detail="Основные параметры задаются отдельными полями.")
        if len(json.dumps(extra, ensure_ascii=False)) > 8000:
            raise HTTPException(status_code=422, detail="Слишком большой блок дополнительных параметров.")
        values["extra_options"] = extra
    if "keep_alive" in payload:
        keep_alive = str(payload["keep_alive"]).strip()
        if not keep_alive or len(keep_alive) > 32:
            raise HTTPException(status_code=422, detail="Некорректное значение времени удержания модели.")
        values["keep_alive"] = keep_alive
    return values


def _load_settings() -> None:
    try:
        payload = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            ollama_agent.apply_settings(_validated_settings(payload, ollama_agent.get_settings()))
    except (OSError, ValueError, TypeError, HTTPException):
        pass


_load_settings()
@asynccontextmanager
async def _lifespan(_app):
    yield
    await run_in_threadpool(ollama_agent.close)
    await run_in_threadpool(bridge.close)


app = FastAPI(title="Winda LAN Bridge", docs_url=None, redoc_url=None, lifespan=_lifespan)


def _authorize(pin: str | None) -> None:
    if not pin or not hmac.compare_digest(pin, PIN):
        raise HTTPException(status_code=401, detail="Неверный PIN")


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _PAGE


@app.post("/api/login")
async def login(payload: dict[str, str]) -> dict[str, bool]:
    if not hmac.compare_digest(str(payload.get("pin", "")), PIN):
        raise HTTPException(status_code=401, detail="Неверный PIN")
    return {"ok": True}


@app.get("/api/status")
async def status(x_winda_pin: str | None = Header(default=None)) -> dict[str, Any]:
    _authorize(x_winda_pin)
    return {"service": "online", "browser": "connection checked on send"}


@app.get("/api/settings")
async def get_settings(x_winda_pin: str | None = Header(default=None)) -> dict[str, Any]:
    _authorize(x_winda_pin)
    return ollama_agent.get_settings()


@app.put("/api/settings")
async def save_settings(payload: dict[str, Any], x_winda_pin: str | None = Header(default=None)) -> dict[str, Any]:
    _authorize(x_winda_pin)
    settings = _validated_settings(payload, ollama_agent.get_settings())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, SETTINGS_FILE)
    ollama_agent.apply_settings(settings)
    return {"ok": True, "settings": settings}


@app.post("/api/ollama/test")
async def test_ollama(x_winda_pin: str | None = Header(default=None)) -> dict[str, Any]:
    _authorize(x_winda_pin)
    settings = ollama_agent.get_settings()
    try:
        response = await run_in_threadpool(ollama_agent._client.get, f"{settings['base_url']}/api/tags")
        response.raise_for_status()
        payload = response.json()
        models = [item.get("name", "") for item in payload.get("models", []) if isinstance(item, dict)]
        return {"ok": True, "model_found": settings["model"] in models, "models": models[:100]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Не удалось проверить подключение: {exc}") from exc


def _sanitize_user_error(message: str) -> str:
    """Hide internal provider/model identifiers from user-facing errors."""
    message = re.sub(
        r"\bgemma[\w:.-]*",
        "выбранная модель",
        message,
        flags=re.IGNORECASE,
    )
    return re.sub(
        r"Google AI Mode|google_ai_mode|(?:www\.)?google\.com|\bGoogle\b",
        "внешний источник",
        message,
        flags=re.IGNORECASE,
    )


@app.post("/api/chat")
async def chat(
    payload: ChatRequest,
    x_winda_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize(x_winda_pin)
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Введите текст запроса.")
    try:
        return await run_in_threadpool(ollama_agent.process, prompt, payload.history)
    except RuntimeError as exc:
        detail = _sanitize_user_error(str(exc))
        raise HTTPException(status_code=503, detail=detail) from exc


@app.post("/api/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    x_winda_pin: str | None = Header(default=None),
) -> StreamingResponse:
    _authorize(x_winda_pin)
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Введите текст запроса.")

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def run_request() -> None:
        try:
            result = ollama_agent.process(prompt, payload.history, on_event=events.put)
            events.put({"type": "result", "data": result})
        except RuntimeError as exc:
            detail = _sanitize_user_error(str(exc))
            events.put({"type": "error", "detail": detail})
        except Exception:
            events.put({
                "type": "error",
                "detail": "Внутренняя ошибка Winda при обработке запроса.",
            })
        finally:
            events.put(None)

    threading.Thread(target=run_request, name="winda-chat-stream", daemon=True).start()

    async def stream_events():
        while True:
            event = await asyncio.to_thread(events.get)
            if event is None:
                break
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        stream_events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#111827"><title>Winda</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111827;color:#e5e7eb;font:16px system-ui,sans-serif}
main{max-width:850px;margin:auto;min-height:100dvh;display:flex;flex-direction:column;padding:18px}
header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #374151;padding:8px 0 16px;gap:12px}
h1{font-size:22px;margin:0}.muted{color:#9ca3af;font-size:13px}
.head-actions{display:flex;align-items:center;gap:12px}.settings-button{padding:9px 13px;background:#374151;font-size:13px}
#settings[hidden]{display:none!important}.settings-backdrop{position:fixed;inset:0;background:#0009;z-index:10;display:flex;justify-content:center;align-items:center;padding:16px}
.settings-panel{width:min(760px,100%);max-height:92dvh;overflow:auto;background:#172033;border:1px solid #475569;border-radius:16px;padding:20px;box-shadow:0 20px 70px #0009}
.settings-panel h2{margin:0 0 16px}.settings-panel h3{font-size:15px;margin:18px 0 8px;color:#bfdbfe}
.settings-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.settings-field{display:flex;flex-direction:column;gap:5px;min-width:0}.settings-field.full{grid-column:1/-1}
.settings-field label{font-size:12px;color:#cbd5e1}.settings-field input,.settings-field textarea{width:100%;min-width:0;letter-spacing:normal;font:14px system-ui;padding:9px;border-radius:8px}
.settings-field textarea{min-height:180px;max-height:40dvh;resize:vertical}.settings-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}.settings-actions button{padding:10px 14px}.settings-actions .secondary{background:#374151}
.settings-note{font-size:12px;color:#9ca3af;line-height:1.4}
@media(max-width:560px){.settings-grid{grid-template-columns:1fr}.settings-field.full{grid-column:auto}.head-actions{gap:6px}.head-actions #state{display:none}.settings-panel{padding:14px}}
#messages{flex:1;padding:22px 0;display:flex;flex-direction:column;gap:16px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;padding:14px 16px;border-radius:14px;max-width:100%}
.user{align-self:flex-end;background:#263449;max-width:90%}.assistant{background:#1f2937}
form{display:flex;gap:10px;padding:12px 0 8px}textarea{flex:1;resize:vertical;min-height:54px;max-height:180px;border:1px solid #4b5563;border-radius:12px;background:#1f2937;color:#fff;padding:14px;font:inherit}
button{border:0;border-radius:12px;background:#2563eb;color:white;padding:0 20px;font:inherit;font-weight:600;cursor:pointer}
button:disabled{opacity:.5}#login{margin:auto;max-width:360px;width:100%;display:flex;flex-direction:column;gap:12px}
#login[hidden],#chat[hidden]{display:none!important}input{padding:14px;border-radius:10px;border:1px solid #4b5563;background:#1f2937;color:white;font-size:18px;letter-spacing:4px}
#error{color:#fca5a5;white-space:pre-wrap}.images{display:flex;flex-direction:column;align-items:flex-start;gap:12px;margin-top:12px}.images img{display:block;width:auto;height:auto;max-width:100%;max-height:none;object-fit:contain;border-radius:8px}.image-item{display:flex;flex-direction:column;align-items:flex-start;gap:8px;max-width:100%}.image-actions{display:flex;gap:8px;flex-wrap:wrap}.image-action{display:inline-flex;align-items:center;padding:7px 12px;border-radius:8px;background:#374151;color:#bfdbfe;text-decoration:none;font-size:13px;font-weight:600}.image-action:hover{background:#475569}.links{display:flex;flex-direction:column;gap:7px;margin-top:12px}.links a{color:#93c5fd;overflow-wrap:anywhere}.thinking{display:inline-flex;align-items:center;gap:9px;color:#9ca3af;font-size:13px;white-space:normal}.thinking-dots{display:inline-flex;align-items:center;gap:4px;height:16px}.thinking-dots i{display:block;width:5px;height:5px;border-radius:50%;background:#93c5fd;animation:winda-pulse 1.1s ease-in-out infinite}.thinking-dots i:nth-child(2){animation-delay:.16s}.thinking-dots i:nth-child(3){animation-delay:.32s}@keyframes winda-pulse{0%,60%,100%{opacity:.3;transform:translateY(0)}30%{opacity:1;transform:translateY(-4px)}}@media(prefers-reduced-motion:reduce){.thinking-dots i{animation:none;opacity:.8}}
@media(max-width:560px){main{padding:12px}form{position:sticky;bottom:0;background:#111827}button{padding:0 14px}}
</style></head><body><main>
<header><h1>Winda</h1><div class="head-actions"><span class="muted" id="state">LAN · Winda</span><button class="settings-button" id="openSettings" type="button">Настройки</button></div></header>
<section id="login"><p>Введите PIN доступа Winda</p><input id="pin" type="password" inputmode="numeric" maxlength="8" placeholder="8 цифр"><button id="loginBtn">Подключиться</button><div id="error"></div></section>
<section id="chat" hidden><div id="messages"><p class="muted">Напишите сообщение — Winda подготовит ответ и при необходимости выполнит внешний запрос.</p></div>
<form id="form"><textarea id="prompt" placeholder="Спросите что-нибудь…" required></textarea><button id="send">Отправить</button></form><div id="error2"></div></section>
<section id="settings" hidden><div class="settings-backdrop"><div class="settings-panel" role="dialog" aria-modal="true" aria-labelledby="settingsTitle">
<h2 id="settingsTitle">Настройки Winda</h2>
<div class="settings-grid">
<div class="settings-field"><label for="ollamaUrl">Адрес сервера</label><input id="ollamaUrl" type="url"></div>
<div class="settings-field"><label for="ollamaModel">Модель</label><input id="ollamaModel"></div>
<div class="settings-field full"><label for="systemPrompt">Системный промпт Winda</label><textarea id="systemPrompt" spellcheck="false"></textarea></div>
</div>
<h3>Контекст и история</h3>
<div class="settings-grid">
<div class="settings-field"><label for="numCtx">Контекст (токены), максимум 131072</label><input id="numCtx" type="number" min="4096" max="131072" step="1024"></div>
<div class="settings-field"><label for="historyMessages">Количество прошлых сообщений (2–40)</label><input id="historyMessages" type="number" min="2" max="40"></div>
<div class="settings-field"><label for="historyChars">Символов на сообщение (1000–32000)</label><input id="historyChars" type="number" min="1000" max="32000" step="1000"></div>
<div class="settings-field"><label for="numPredict">Максимум генерируемых токенов</label><input id="numPredict" type="number" min="64" max="32768" step="64"></div>
</div>
<h3>Параметры генерации</h3>
<div class="settings-grid">
<div class="settings-field"><label for="temperature">Temperature (0–2)</label><input id="temperature" type="number" min="0" max="2" step="0.05"></div>
<div class="settings-field"><label for="topP">Top P (0–1)</label><input id="topP" type="number" min="0" max="1" step="0.05"></div>
<div class="settings-field"><label for="topK">Top K (1–200)</label><input id="topK" type="number" min="1" max="200"></div>
<div class="settings-field"><label for="repeatPenalty">Repeat penalty (0.5–2)</label><input id="repeatPenalty" type="number" min="0.5" max="2" step="0.05"></div>
<div class="settings-field"><label for="seed">Seed (-1 = случайный)</label><input id="seed" type="number" min="-1" max="2147483647"></div>
<div class="settings-field"><label for="keepAlive">Удерживать модель в памяти</label><input id="keepAlive" placeholder="10m"></div>
<div class="settings-field"><label for="timeoutSeconds">Таймаут, секунд (30–600)</label><input id="timeoutSeconds" type="number" min="30" max="600"></div>
<div class="settings-field full"><label for="extraOptions">Дополнительные параметры Ollama (JSON)</label><textarea id="extraOptions" spellcheck="false" placeholder='{"num_batch": 512, "num_thread": 8}'></textarea></div>
</div>
<p class="settings-note">Контекст 131072 — максимальное окно выбранной модели, но фактически доступный размер зависит от оперативной/видеопамяти. Большой контекст может замедлить ответы или вызвать выгрузку части модели в RAM. Настройки сохраняются в профиле Winda и применяются к следующим запросам. Параметр think всегда выключен.</p>
<div class="settings-actions"><button id="saveSettings" type="button">Сохранить</button><button id="testOllama" class="secondary" type="button">Проверить соединение</button><button id="closeSettings" class="secondary" type="button">Закрыть</button><span id="settingsMessage" class="settings-note" role="status"></span></div>
</div></div></section>
</main><script>
const $=id=>document.getElementById(id);let pin=sessionStorage.getItem("winda-pin")||"";let history=[];
function showChat(){ $("login").hidden=true;$("chat").hidden=false; }
if(pin)showChat();
const settingIds={base_url:"ollamaUrl",model:"ollamaModel",system_prompt:"systemPrompt",num_ctx:"numCtx",history_messages:"historyMessages",history_chars:"historyChars",num_predict:"numPredict",temperature:"temperature",top_p:"topP",top_k:"topK",repeat_penalty:"repeatPenalty",seed:"seed",keep_alive:"keepAlive",timeout_seconds:"timeoutSeconds",extra_options:"extraOptions"};
async function settingsRequest(path,method="GET",body){let r=await fetch(path,{method,headers:{"Content-Type":"application/json","X-Winda-Pin":pin},...(body?{body:JSON.stringify(body)}:{})});let data=await r.json();if(!r.ok)throw Error(data.detail||"Не удалось выполнить запрос");return data}
async function openSettings(){$("settings").hidden=false;$("settingsMessage").textContent="Загрузка…";try{let s=await settingsRequest("/api/settings");for(let [key,id] of Object.entries(settingIds))$(id).value=key==="extra_options"?JSON.stringify(s[key]||{},null,2):(s[key]??"");$("settingsMessage").textContent="";}catch(e){$("settingsMessage").textContent=e.message}}
$("openSettings").onclick=openSettings;$("closeSettings").onclick=()=>$("settings").hidden=true;
$("settings").addEventListener("click",e=>{if(e.target.classList.contains("settings-backdrop"))$("settings").hidden=true});
$("saveSettings").onclick=async()=>{try{let s={};for(let [key,id] of Object.entries(settingIds)){let el=$(id);let value=key==="extra_options"?JSON.parse(el.value||"{}"):(el.type==="number"?Number(el.value):el.value);s[key]=value;}await settingsRequest("/api/settings","PUT",s);$("settingsMessage").textContent="Сохранено. Новые параметры применены.";}catch(e){$("settingsMessage").textContent=e.message}};
$("testOllama").onclick=async()=>{try{let result=await settingsRequest("/api/ollama/test","POST",{});$("settingsMessage").textContent=result.model_found?"Соединение есть, модель найдена.":"Соединение есть, но модель не найдена. Установите её через Ollama.";}catch(e){$("settingsMessage").textContent=e.message}};
$("loginBtn").onclick=async()=>{try{let r=await fetch("/api/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pin:$("pin").value})});if(!r.ok)throw Error("Неверный PIN");pin=$("pin").value;sessionStorage.setItem("winda-pin",pin);showChat();}catch(e){$("error").textContent=e.message}};
$("form").onsubmit=async e=>{
  e.preventDefault();
  let q=$("prompt").value.trim();
  if(!q)return;
  let b=$("send");
  b.disabled=true;
  $("error2").textContent="";
  let u=document.createElement("div");
  u.className="msg user";
  u.textContent=q;
  $("messages").append(u);
  $("prompt").value="";
  let a=document.createElement("div");
  a.className="msg assistant";
  let thinking=document.createElement("span");
  thinking.className="thinking";
  thinking.setAttribute("role","status");
  thinking.setAttribute("aria-live","polite");
  thinking.innerHTML='<span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span><span>Winda обрабатывает запрос…</span>';
  let answerText=document.createElement("div");
  a.append(thinking,answerText);
  $("messages").append(a);
  a.scrollIntoView({behavior:"smooth"});
  try{
    let r=await fetch("/api/chat/stream",{
      method:"POST",
      headers:{"Content-Type":"application/json","X-Winda-Pin":pin},
      body:JSON.stringify({prompt:q,history:history.slice(-40)})
    });
    if(!r.ok){
      let body=await r.text();
      let detail=body;
      try{detail=JSON.parse(body).detail||body}catch(_){}
      throw Error(detail||"Ошибка запроса");
    }
    if(!r.body)throw Error("Браузер не поддерживает потоковый ответ.");
    let reader=r.body.getReader();
    let decoder=new TextDecoder();
    let pending="";
    let result=null;
    const handleLine=line=>{
      if(!line.trim())return;
      let event=JSON.parse(line);
      if(event.type==="status"){
        thinking.lastElementChild.textContent=event.message;
      }else if(event.type==="reset"){
        answerText.textContent="";
        thinking.hidden=false;
      }else if(event.type==="delta"){
        thinking.hidden=true;
        answerText.textContent+=event.content;
      }else if(event.type==="result"){
        result=event.data;
      }else if(event.type==="error"){
        throw Error(event.detail||"Ошибка обработки запроса");
      }
    };
    while(true){
      let {value,done}=await reader.read();
      pending+=decoder.decode(value||new Uint8Array(),{stream:!done});
      let lines=pending.split("\n");
      pending=lines.pop();
      for(let line of lines)handleLine(line);
      if(done)break;
    }
    if(pending.trim())handleLine(pending);
    if(!result)throw Error("Поток завершился без итогового ответа Winda.");
    answerText.textContent=result.answer||"Пустой ответ";
    history.push({role:"user",content:q},{role:"assistant",content:result.answer||""});
    history=history.slice(-40);
    if(result.images?.length){
      let wrap=document.createElement("div");
      wrap.className="images";
      for(let [index,im] of result.images.entries()){
        const source=typeof im.src==="string"?im.src.trim():"";
        if(!/^(?:data:image\/(?:png|jpe?g|webp|gif|avif);base64,|https?:\/\/)/i.test(source))continue;
        const item=document.createElement("div");
        item.className="image-item";
        let el=document.createElement("img");
        el.src=source;
        el.alt=im.alt||"Изображение";
        item.append(el);
        const actions=document.createElement("div");
        actions.className="image-actions";
        const mime=source.match(/^data:(image\/[a-z0-9.+-]+);base64,/i)?.[1]||"image/png";
        const extension=mime.split("/")[1].split("+")[0].replace("jpeg","jpg");
        const download=document.createElement("a");
        download.className="image-action";
        download.href=source;
        download.download="winda-image-"+(index+1)+"."+extension;
        download.textContent="Скачать";
        actions.append(download);
        const open=document.createElement("a");
        open.className="image-action";
        open.href=source;
        open.target="_blank";
        open.rel="noopener noreferrer";
        open.textContent="Открыть";
        actions.append(open);
        item.append(actions);
        wrap.append(item);
      }
      if(wrap.childElementCount) a.append(wrap);
    }
    if(result.links?.length){
      let links=document.createElement("div");
      links.className="links";
      let heading=document.createElement("strong");
      heading.textContent="Ссылки";
      links.append(heading);
      for(let item of result.links){
        let link=document.createElement("a");
        link.href=item.url;
        link.target="_blank";
        link.rel="noopener noreferrer";
        link.textContent=item.title;
        links.append(link);
      }
      a.append(links);
    }
  }catch(err){
    a.textContent="Ошибка: "+err.message;
    if(String(err.message).includes("PIN")){
      sessionStorage.removeItem("winda-pin");
      $("chat").hidden=true;
      $("login").hidden=false;
    }
  }finally{
    b.disabled=false;
    a.scrollIntoView({behavior:"smooth"});
  }
};
$("prompt").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("form").requestSubmit()}});
</script></body></html>"""


def main() -> int:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Winda LAN assistant")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--cdp-url", default=CDP_URL)
    args = parser.parse_args()
    bridge.cdp_url = args.cdp_url
    print("[Winda] LAN chat addresses:")
    addresses = set()
    try:
        for address in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = address[4][0]
            if not ip.startswith("127."):
                addresses.add(ip)
    except OSError:
        pass
    if not addresses:
        addresses.add("127.0.0.1")
    for ip in sorted(addresses):
        print(f"        http://{ip}:{args.port}")
    print(f"[Winda] Access PIN: {PIN}")
    print(f"[Winda] Chrome CDP endpoint: {args.cdp_url}")
    print("[Winda] Enable Remote debugging at chrome://inspect/#remote-debugging and approve Chrome’s Allow prompt; no second browser is started.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())