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
    history: list[dict[str, str]] = Field(default_factory=list, max_length=8)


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
            self._page = next(
                (p for p in context.pages if "google." in p.url and "/ai" in p.url),
                None,
            )
            if self._page is None:
                self._page = next(
                    (p for p in context.pages if p.url.startswith("https://www.google.")),
                    None,
                )
            if self._page is None:
                self._page = context.new_page()
        if "/ai" not in self._page.url:
            self._page.goto(AI_MODE_URL, wait_until="domcontentloaded", timeout=30000)
        return self._page

    @staticmethod
    def _is_ai_mode_url(url: str) -> bool:
        """Accept only Google's AI Mode route, never a standard Search results page."""
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").lower()
            if not (host == "google.com" or host.endswith(".google.com")):
                return False
            return (
                parsed.path.rstrip("/") == "/ai"
                or parse_qs(parsed.query).get("udm") == ["50"]
            )
        except ValueError:
            return False

    @staticmethod
    def _extract_response(page, prompt: str) -> dict[str, Any]:
        """Extract the latest AI response and its media/links, not the Google page chrome."""
        return page.evaluate(
            """async (prompt) => {
              let root = document.querySelector('main') || document.body;
              const marker = /(?:Ответ в режиме ИИ, исходный запрос|AI Mode response)/i;
              const currentUrl = new URL(location.href);
              const isAiModeUrl = currentUrl.pathname.replace(/\\/+$/, '') === '/ai' ||
                currentUrl.searchParams.get('udm') === '50';
              if (!isAiModeUrl) return {answer: '', links: [], images: [], busy: false, mediaPending: false};
              // Google sometimes renders the AI answer outside the selected <main>.
              if (!marker.test(root.innerText || '')) root = document.body;
              const busyText = /(?:обрабатывает ваш запрос|(?:изображение|картинк[ау])\\s+(?:генерируется|создаётся)|generating|thinking\.{0,3})/i;
              const nodes = [...root.querySelectorAll('*')].filter((el) => {
                const text = (el.innerText || '').trim();
                return text && marker.test(text) && text.length < 30000;
              }).sort((a, b) => (a.innerText || '').length - (b.innerText || '').length);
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
              const markerLineIndex = lines.findIndex(line =>
                /^(?:Ответ в режиме ИИ, исходный запрос|AI Mode response)/i.test(line)
              );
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
                if (/^(?:Ответ в режиме ИИ, исходный запрос|AI Mode response|Перейти к предыдущему запросу|Ответ от режима ИИ готов\\.?|Справка по использованию специальных возможностей)$/i.test(line)) continue;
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
                generatedLabel = [...container.querySelectorAll('*')].find(el =>
                  /^Вот сгенерированное изображение\.?$/i.test((el.innerText || '').trim())
                ) || null;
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
                  } else if (/^https?:\/\//i.test(src) && el.complete && el.naturalWidth) {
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
                const usable = /^(?:https?:\/\/|data:image\/)/i.test(src) &&
                  (!/^https?:\/\//i.test(src) || new URL(src).origin !== location.origin);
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
        page.bring_to_front()
        if not self._is_ai_mode_url(page.url):
            raise RuntimeError(
                "Открыта обычная страница Google Search вместо Google AI Mode. "
                "Winda не будет отправлять запрос в обычный поиск."
            )
        image_prompt = self._expects_generated_image(prompt)
        google_prompt = self._google_prompt(prompt)
        box = self._prompt_box(page)
        box.fill(google_prompt)
        box.press("Enter")
        deadline = time.monotonic() + (20 if image_prompt else 180)
        last_snapshot = ""
        stable_since = None
        result: dict[str, Any] = {"answer": "", "links": [], "images": []}
        while time.monotonic() < deadline:
            time.sleep(0.25 if image_prompt else 1)
            if not self._is_ai_mode_url(page.url):
                raise RuntimeError(
                    "Google открыл обычную страницу поиска вместо Google AI Mode. "
                    "Перейдите на вкладку Google AI Mode и повторите запрос."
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
                "Google AI Mode не успел подготовить и скачать изображение за 20 секунд. "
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
    return {"service": "online", "cdp_url": CDP_URL, "browser": "connection checked on send"}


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
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
            events.put({"type": "error", "detail": str(exc)})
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
header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #374151;padding:8px 0 16px}
h1{font-size:22px;margin:0}.muted{color:#9ca3af;font-size:13px}
#messages{flex:1;padding:22px 0;display:flex;flex-direction:column;gap:16px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;padding:14px 16px;border-radius:14px;max-width:100%}
.user{align-self:flex-end;background:#263449;max-width:90%}.assistant{background:#1f2937}
form{display:flex;gap:10px;padding:12px 0 8px}textarea{flex:1;resize:vertical;min-height:54px;max-height:180px;border:1px solid #4b5563;border-radius:12px;background:#1f2937;color:#fff;padding:14px;font:inherit}
button{border:0;border-radius:12px;background:#2563eb;color:white;padding:0 20px;font:inherit;font-weight:600;cursor:pointer}
button:disabled{opacity:.5}#login{margin:auto;max-width:360px;width:100%;display:flex;flex-direction:column;gap:12px}
#login[hidden],#chat[hidden]{display:none!important}input{padding:14px;border-radius:10px;border:1px solid #4b5563;background:#1f2937;color:white;font-size:18px;letter-spacing:4px}
#error{color:#fca5a5;white-space:pre-wrap}.images{display:flex;flex-direction:column;align-items:flex-start;gap:12px;margin-top:12px}.images img{display:block;width:auto;height:auto;max-width:100%;max-height:none;object-fit:contain;border-radius:8px}.links{display:flex;flex-direction:column;gap:7px;margin-top:12px}.links a{color:#93c5fd;overflow-wrap:anywhere}.thinking{display:inline-flex;align-items:center;gap:9px;color:#9ca3af;font-size:13px;white-space:normal}.thinking-dots{display:inline-flex;align-items:center;gap:4px;height:16px}.thinking-dots i{display:block;width:5px;height:5px;border-radius:50%;background:#93c5fd;animation:winda-pulse 1.1s ease-in-out infinite}.thinking-dots i:nth-child(2){animation-delay:.16s}.thinking-dots i:nth-child(3){animation-delay:.32s}@keyframes winda-pulse{0%,60%,100%{opacity:.3;transform:translateY(0)}30%{opacity:1;transform:translateY(-4px)}}@media(prefers-reduced-motion:reduce){.thinking-dots i{animation:none;opacity:.8}}
@media(max-width:560px){main{padding:12px}form{position:sticky;bottom:0;background:#111827}button{padding:0 14px}}
</style></head><body><main>
<header><h1>Winda</h1><span class="muted" id="state">LAN · Gemma + Google</span></header>
<section id="login"><p>Введите PIN доступа Winda</p><input id="pin" type="password" inputmode="numeric" maxlength="8" placeholder="8 цифр"><button id="loginBtn">Подключиться</button><div id="error"></div></section>
<section id="chat" hidden><div id="messages"><p class="muted">Напишите сообщение — Gemma обработает его и при необходимости обратится к Google AI Mode.</p></div>
<form id="form"><textarea id="prompt" placeholder="Спросите что-нибудь…" required></textarea><button id="send">Отправить</button></form><div id="error2"></div></section>
</main><script>
const $=id=>document.getElementById(id);let pin=sessionStorage.getItem("winda-pin")||"";let history=[];
function showChat(){ $("login").hidden=true;$("chat").hidden=false; }
if(pin)showChat();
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
  thinking.innerHTML='<span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span><span>Gemma анализирует запрос…</span>';
  let answerText=document.createElement("div");
  a.append(thinking,answerText);
  $("messages").append(a);
  a.scrollIntoView({behavior:"smooth"});
  try{
    let r=await fetch("/api/chat/stream",{
      method:"POST",
      headers:{"Content-Type":"application/json","X-Winda-Pin":pin},
      body:JSON.stringify({prompt:q,history:history.slice(-8)})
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
    if(!result)throw Error("Поток завершился без итогового ответа Gemma.");
    answerText.textContent=result.answer||"Пустой ответ";
    history.push({role:"user",content:q},{role:"assistant",content:result.answer||""});
    history=history.slice(-8);
    if(result.images?.length){
      let wrap=document.createElement("div");
      wrap.className="images";
      for(let im of result.images){
        let el=document.createElement("img");
        el.src=im.src;
        el.alt=im.alt;
        wrap.append(el);
      }
      a.append(wrap);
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

    parser = argparse.ArgumentParser(description="Winda LAN Google AI Mode bridge")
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
