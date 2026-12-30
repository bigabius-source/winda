"""Tests for the lightweight Windows LAN bridge."""
import asyncio
import inspect
import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from local import remote_app


def test_pin_is_created_and_reused(tmp_path, monkeypatch):
    access_file = tmp_path / "remote_access.json"
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_app, "ACCESS_FILE", access_file)

    pin = remote_app._load_or_create_pin()
    assert len(pin) == 8
    assert pin.isdigit()
    assert json.loads(access_file.read_text(encoding="utf-8"))["pin"] == pin
    assert remote_app._load_or_create_pin() == pin


def test_invalid_pin_file_is_replaced(tmp_path, monkeypatch):
    access_file = tmp_path / "remote_access.json"
    access_file.write_text('{"pin":"bad"}', encoding="utf-8")
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_app, "ACCESS_FILE", access_file)

    pin = remote_app._load_or_create_pin()
    assert len(pin) == 8 and pin.isdigit()
    assert json.loads(access_file.read_text(encoding="utf-8"))["pin"] == pin


def test_authorization_rejects_missing_or_wrong_pin(monkeypatch):
    monkeypatch.setattr(remote_app, "PIN", "12345678")
    with pytest.raises(HTTPException) as missing:
        remote_app._authorize(None)
    assert missing.value.status_code == 401
    with pytest.raises(HTTPException) as wrong:
        remote_app._authorize("87654321")
    assert wrong.value.status_code == 401


def test_authorization_accepts_pin(monkeypatch):
    monkeypatch.setattr(remote_app, "PIN", "12345678")
    remote_app._authorize("12345678")


def test_chat_request_rejects_empty_prompt():
    with pytest.raises(Exception):
        remote_app.ChatRequest(prompt="")


def test_default_browser_connection_uses_existing_chrome_profile():
    assert remote_app.DEFAULT_CDP_URL == "remote-debugging://chrome"



def test_login_and_chat_sections_respect_hidden_attribute():
    assert '#login[hidden],#chat[hidden]{display:none!important}' in remote_app._PAGE


def test_chat_page_renders_links_and_images_as_separate_media():
    assert 'result.links?.length' in remote_app._PAGE
    assert 'link.href=item.url' in remote_app._PAGE
    assert 'result.images?.length' in remote_app._PAGE
    assert '.images img{display:block;width:auto;height:auto;max-width:100%;max-height:none' in remote_app._PAGE
    assert remote_app._PAGE.index('if(result.images?.length)') < remote_app._PAGE.index('if(result.links?.length)')
    assert 'fetch("/api/chat/stream"' in remote_app._PAGE
    assert 'reader.read()' in remote_app._PAGE


def test_chat_page_shows_image_actions_only_for_valid_image_sources():
    assert 'const source=typeof im.src==="string"?im.src.trim():""' in remote_app._PAGE
    assert 'if(!/^(?:data:image\\/(?:png|jpe?g|webp|gif|avif);base64,|https?:\\/\\/)/i.test(source))continue;' in remote_app._PAGE
    assert 'download.download="winda-image-"+(index+1)+"."+extension;' in remote_app._PAGE
    assert 'download.textContent="Скачать"' in remote_app._PAGE
    assert 'open.textContent="Открыть"' in remote_app._PAGE
    assert 'open.target="_blank"' in remote_app._PAGE
    assert 'if(wrap.childElementCount) a.append(wrap)' in remote_app._PAGE
    assert '.image-actions{display:flex;gap:8px;flex-wrap:wrap}' in remote_app._PAGE


def test_chat_page_shows_animated_thinking_indicator():
    assert '.thinking-dots i' in remote_app._PAGE
    assert '@keyframes winda-pulse' in remote_app._PAGE
    assert 'Winda обрабатывает запрос…' in remote_app._PAGE
    assert 'thinking.setAttribute("role","status")' in remote_app._PAGE
    assert 'thinking.setAttribute("aria-live","polite")' in remote_app._PAGE


def test_response_extractor_collects_answer_links_and_images():
    source = inspect.getsource(remote_app.BrowserBridge._extract_response)
    assert "Ответ в режиме ИИ" in source
    assert "Ответ в режиме ИИ(?:,\\\\s*исходный запрос)?" in source
    assert "Ответ в режиме ИИ(?:,\\\\s*исходный запрос)?|AI Mode response" in source
    assert "querySelectorAll('a[href]')" in source
    assert "const imageSelector = 'img, [role=\"img\"], canvas" in source
    assert "canvas" in source
    assert "Перейти к основному контенту" not in source
    assert r".split('\\n')" in source
    assert r"cleaned.join('\\n')" in source
    assert 'mediaPending' in source
    assert 'async (prompt) => {' in source
    assert 'let mediaScope = rootFallback ? null : container' in source
    assert 'mediaScope = generatedLabel ? container : null' in source
    assert 'generatedLabel.compareDocumentPosition(el)' in source
    assert 'followsGeneratedMarker' in source
    assert 'new URL(src).origin !== location.origin' in source
    assert "const lines = (container.innerText || '').split('\\\\n')" in source
    assert "clone.innerText" not in source
    assert 'const matchingNodes = markerNodes.filter' in source
    assert 'normalizeText(el.innerText).includes(normalizedPrompt)' in source
    assert 'markerNodes.slice(-1)' in source
    assert 'normalizeText(lines[i]).includes(normalizedPrompt)' in source
    assert 'const markerLineIndex = lines.findIndex' not in source
    assert 'const responseLines = markerLineIndex >= 0 ? lines.slice(markerLineIndex + 1) : []' in source
    assert 'Начало|Конец' in source
    assert 'let skipSourceLines = 0' in source
    assert 'skipSourceLines = 2' in source
    assert 'answerText.includes(x.title)' in source
    assert 'const displayAnswer = expectsGeneratedImage' in source
    assert 'Другие варианты и стили изображения' in source
    assert 'lines.splice(i - 1, end - i + 3, merged)' in source
    assert '!/(^|\\\\.)google\\\\./i.test(new URL(x.url).hostname)' in source
    assert 'Экспортировать в Таблицы' in source
    assert 'const hasUsableSource' in source
    assert 'hasUsableSource && !el.complete' in source
    assert 'let src = /^(?:https?:\\\\/\\\\/|blob:|data:image\\\\/)/i.test(rawSrc) ? rawSrc : \'\'' in source
    assert "if (!marker.test(root.innerText || '')) root = document.body;" in source
    assert "depth < 64" in source
    assert "marker.test(text);" in source
    assert "!marker.test(text)" not in source
    assert "if (!container && marker.test(root.innerText || '')) container = root;" in source
    assert "const rootFallback = container === root;" in source
    assert "rootFallback ? [] :" in source
    assert "!!mediaScope && (imageNodes.some(el =>" in source
    worker_source = inspect.getsource(remote_app.BrowserBridge._send_prompt_worker)
    downloader_source = inspect.getsource(remote_app.BrowserBridge._download_generated_image)
    assert 'time.monotonic() + (120 if image_prompt else 180)' in worker_source
    assert 'self._download_generated_image(page, remaining_ms, prompt)' in worker_source
    assert 'existing = result.get("images") or []' in worker_source
    assert 'if result.get("images"):' in worker_source
    assert 'browser.new_browser_cdp_session()' in downloader_source
    assert 'Browser.setDownloadBehavior' in downloader_source
    assert 'Browser.downloadWillBegin' in downloader_source
    assert 'Browser.downloadProgress' in downloader_source
    assert 'page.wait_for_timeout(min(50, remaining_ms))' in downloader_source
    assert 'threading.Event' not in downloader_source
    assert '"behavior": "allowAndName"' in downloader_source
    assert '"behavior": "default"' in downloader_source
    assert 'text.lastIndexOf(prompt)' in downloader_source
    assert 'label.compareDocumentPosition(button)' in downloader_source
    assert 'Node.DOCUMENT_POSITION_FOLLOWING' in downloader_source
    assert 'Вот сгенерированное изображение' in downloader_source
    assert 'button.click(timeout=max(1, int((deadline - time.monotonic()) * 1000)))' in downloader_source
    assert 'download_dir / guid' in downloader_source



def test_generated_image_download_uses_cdp_events_and_restores_chrome_behavior(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    image_bytes = b"\x89PNG\r\n\x1a\nimage-data"

    class FakeCDP:
        def __init__(self):
            self.handlers = {}
            self.commands = []
            self.download_dir = None
            self.detached = False

        def on(self, name, callback):
            self.handlers[name] = callback

        def send(self, name, params):
            self.commands.append((name, params))
            if name == "Browser.setDownloadBehavior" and params["behavior"] == "allowAndName":
                self.download_dir = Path(params["downloadPath"])

        def emit(self, name, payload):
            self.handlers[name](payload)

        def detach(self):
            self.detached = True

    cdp = FakeCDP()

    class FakePageCDP:
        def send(self, name):
            assert name == "Page.getFrameTree"
            return {"frameTree": {"frame": {"id": "main-frame"}}}

        def detach(self):
            pass

    class FakeBrowser:
        def new_browser_cdp_session(self):
            return cdp

    class FakeContext:
        browser = FakeBrowser()

        def new_cdp_session(self, _page):
            return FakePageCDP()

    class FakeButton:
        def is_visible(self):
            return True

        def is_enabled(self):
            return True

        def click(self, timeout):
            assert timeout > 0
            guid = "download-guid"
            path = cdp.download_dir / guid
            path.write_bytes(image_bytes)
            cdp.emit("Browser.downloadWillBegin", {
                "frameId": "main-frame",
                "guid": guid,
                "suggestedFilename": "generated.png",
                "url": "https://www.google.com/generated-image",
            })
            cdp.emit("Browser.downloadProgress", {
                "guid": guid,
                "state": "completed",
                "filePath": str(path),
                "receivedBytes": len(image_bytes),
                "totalBytes": len(image_bytes),
            })

    class FakeLocator:
        last = FakeButton()

    class FakePage:
        context = FakeContext()

        def locator(self, _selector):
            return FakeLocator()

        def evaluate(self, _script, _args):
            return True

    result = remote_app.BrowserBridge._download_generated_image(FakePage(), 1000, "Нарисуй башмак")

    assert result["src"] == "data:image/png;base64," + __import__("base64").b64encode(image_bytes).decode("ascii")
    assert result["filename"] == "generated.png"
    assert cdp.commands[0][0] == "Browser.setDownloadBehavior"
    assert cdp.commands[0][1]["behavior"] == "allowAndName"
    assert cdp.commands[-1] == (
        "Browser.setDownloadBehavior",
        {"behavior": "default", "eventsEnabled": False},
    )
    assert cdp.detached

def test_google_prompt_forces_image_generation_instead_of_web_image_search():
    prompt = "Нарисуй крокодила"
    prepared = remote_app.BrowserBridge._google_prompt(prompt)

    assert "Создай новое изображение" in prepared
    assert "Nano Banana" in prepared
    assert "Не выполняй поиск существующих фотографий" in prepared
    assert prepared.endswith(prompt)
    assert remote_app.BrowserBridge._google_prompt("Какая погода в Сочи?") == "Какая погода в Сочи?"


def test_generated_image_requests_are_detected():
    detect = remote_app.BrowserBridge._expects_generated_image
    assert detect("Нарисуй верблюда в пустыне")
    assert detect("Создай картинку с космическим кораблём")
    assert detect("Generate an image of a mountain")
    assert not detect("Какие сайты показывают картинки погоды?")
    assert not detect("Расскажи, как создают изображения")


def test_image_only_generation_waits_even_without_text(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(remote_app.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(remote_app.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class FakePage:
        url = "https://www.google.com/ai"

        def bring_to_front(self):
            pass

    class FakePrompt:
        def fill(self, _prompt):
            pass

        def press(self, _key):
            pass

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    monkeypatch.setattr(bridge, "_get_page", lambda: FakePage())
    monkeypatch.setattr(remote_app.BrowserBridge, "_prompt_box", staticmethod(lambda _page: FakePrompt()))
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_extract_response",
        staticmethod(lambda *_args: {
            "answer": "", "links": [], "images": [], "busy": False, "mediaPending": False
        }),
    )

    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_download_generated_image",
        staticmethod(lambda *_args: None),
    )

    with pytest.raises(RuntimeError, match="не успел подготовить и скачать"):
        bridge._send_prompt_worker("Нарисуй верблюда")
    assert 119.5 <= clock[0] <= 120.5

def test_generated_image_keeps_dom_variants_when_download_button_fails(monkeypatch):
    class FakePage:
        url = "https://www.google.com/ai"

        def bring_to_front(self):
            pass

    class FakePrompt:
        def fill(self, _prompt):
            pass

        def press(self, _key):
            pass

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    monkeypatch.setattr(bridge, "_get_page", lambda: FakePage())
    monkeypatch.setattr(remote_app.BrowserBridge, "_prompt_box", staticmethod(lambda _page: FakePrompt()))
    variants = [
        {"src": "data:image/png;base64,b25l", "alt": "Вариант 1", "width": 240, "height": 180},
        {"src": "data:image/png;base64,dHdv", "alt": "Вариант 2", "width": 240, "height": 180},
    ]
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_extract_response",
        staticmethod(lambda *_args: {
            "answer": "Вот сгенерированное изображение.",
            "links": [],
            "images": variants,
            "busy": False,
            "mediaPending": False,
        }),
    )
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_download_generated_image",
        staticmethod(lambda *_args: None),
    )

    result = bridge._send_prompt_worker("Нарисуй воробья")
    assert result["images"] == variants


def test_generated_image_is_returned_from_download_button(monkeypatch):
    class FakePage:
        url = "https://www.google.com/ai"

        def bring_to_front(self):
            pass

    class FakePrompt:
        def fill(self, _prompt):
            pass

        def press(self, _key):
            pass

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    monkeypatch.setattr(bridge, "_get_page", lambda: FakePage())
    monkeypatch.setattr(remote_app.BrowserBridge, "_prompt_box", staticmethod(lambda _page: FakePrompt()))
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_extract_response",
        staticmethod(lambda *_args: {
            "answer": "Вот сгенерированное изображение.",
            "links": [],
            "images": [],
            "busy": False,
            "mediaPending": False,
        }),
    )
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_download_generated_image",
        staticmethod(lambda _page, _timeout, _prompt: {
            "src": "data:image/png;base64,aGVsbG8=",
            "alt": "Изображение, сгенерированное ИИ",
            "width": 0,
            "height": 0,
        }),
    )

    result = bridge._send_prompt_worker("Нарисуй стог сена")
    assert result["images"][0]["src"].startswith("data:image/png;base64,")
    assert result["images"][0]["alt"] == "Изображение, сгенерированное ИИ"


def test_text_reply_is_not_blocked_by_pending_media(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(remote_app.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(remote_app.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class FakePage:
        url = "https://www.google.com/ai"

        def bring_to_front(self):
            pass

    class FakePrompt:
        def fill(self, _prompt):
            pass

        def press(self, _key):
            pass

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    monkeypatch.setattr(bridge, "_get_page", lambda: FakePage())
    monkeypatch.setattr(remote_app.BrowserBridge, "_prompt_box", staticmethod(lambda _page: FakePrompt()))
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_extract_response",
        staticmethod(lambda *_args: {
            "answer": "Сегодня в Сочи прохладно, идёт небольшой дождь.",
            "links": [],
            "images": [],
            "busy": False,
            "mediaPending": True,
        }),
    )

    result = bridge._send_prompt_worker("Какая погода сегодня в Сочи?")
    assert "Сочи" in result["answer"]
    assert clock[0] < 10



def test_chat_request_accepts_bounded_conversation_history():
    request = remote_app.ChatRequest(prompt="Продолжи", history=[
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Первый ответ"},
    ])
    assert request.history[0]["role"] == "user"
    assert request.history[1]["content"] == "Первый ответ"


def test_chat_request_rejects_more_than_forty_history_messages():
    with pytest.raises(Exception):
        remote_app.ChatRequest(
            prompt="Продолжи",
            history=[{"role": "user", "content": str(index)} for index in range(41)],
        )


def test_chat_stream_endpoint_emits_ndjson_events(monkeypatch):
    class FakeAgent:
        def process(self, prompt, history, on_event):
            assert prompt == "Потоковый запрос"
            assert history == []
            on_event({"type": "status", "message": "Winda обрабатывает запрос…"})
            on_event({"type": "delta", "content": "Готово."})
            return {"answer": "Готово.", "links": [], "images": [], "url": ""}

    monkeypatch.setattr(remote_app, "_authorize", lambda _pin: None)
    monkeypatch.setattr(remote_app, "ollama_agent", FakeAgent())
    response = asyncio.run(
        remote_app.chat_stream(remote_app.ChatRequest(prompt="Потоковый запрос"), "12345678")
    )

    async def read_stream():
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk))
        return "".join(chunks)

    body = asyncio.run(read_stream())
    assert response.media_type == "application/x-ndjson"
    assert '"type": "delta"' in body
    assert '"type": "result"' in body
    assert '"answer": "Готово."' in body



def test_ai_mode_url_rejects_standard_google_search_and_accepts_ai_mode():
    is_ai_mode = remote_app.BrowserBridge._is_ai_mode_url

    assert is_ai_mode("https://www.google.com/ai")
    assert is_ai_mode("https://www.google.com/ai/")
    assert is_ai_mode("https://www.google.com/ai?hl=ru")
    # Google uses this internal route for active AI Mode conversations; the
    # page-level response marker is required separately before using it.
    assert is_ai_mode("https://www.google.com/search?q=test&udm=50")
    assert not is_ai_mode("https://www.google.com/search?q=test")
    assert not is_ai_mode("https://www.google.com/search?q=test&udm=2")
    assert not is_ai_mode("https://www.google.com/imghp?udm=50")
    assert not is_ai_mode("https://www.google.com/ai/search")
    assert not is_ai_mode("https://www.google.com.evil/ai")
    assert not is_ai_mode("https://www.bing.com/search?q=test")


def test_internal_google_search_route_requires_verified_ai_mode_workspace():
    class FakePage:
        url = "https://www.google.com/search?q=test&udm=50"

        def __init__(self, text, has_composer=False):
            self.text = text
            self.has_composer = has_composer

        def evaluate(self, _script):
            has_heading = bool(__import__("re").search(
                r"(?:^|\n)\s*(?:Режим ИИ|AI Mode)\s*(?:\n|$)",
                self.text,
                __import__("re").IGNORECASE,
            ))
            has_controls = bool(__import__("re").search(
                r"(?:Новый чат|Поиск цепочек|New chat|Search threads)",
                self.text,
                __import__("re").IGNORECASE,
            ))
            has_response = bool(__import__("re").search(
                r"(?:Ответ в режиме ИИ|AI Mode response)",
                self.text,
                __import__("re").IGNORECASE,
            ))
            return has_response or (has_heading and has_controls and self.has_composer)

    is_ai_mode_page = remote_app.BrowserBridge._is_ai_mode_page
    assert not is_ai_mode_page(FakePage("Обычные результаты поиска Google"))
    # A Search page may link to AI Mode in its navigation; that alone is not enough.
    assert not is_ai_mode_page(FakePage("Режим ИИ\nОбычные результаты поиска Google"))
    assert not is_ai_mode_page(FakePage("Режим ИИ\nНовый чат\nПоиск цепочек", False))
    assert is_ai_mode_page(FakePage("Режим ИИ\nНовый чат\nПоиск цепочек", True))
    assert is_ai_mode_page(FakePage("Ответ в режиме ИИ, исходный запрос: test"))


def test_response_extractor_does_not_accept_google_ai_overview_as_ai_mode():
    source = inspect.getsource(remote_app.BrowserBridge._extract_response)

    assert "AI Overview" not in source
    assert "currentPath === '/ai'" in source
    assert "currentPath === '/search'" in source
    assert "hasAiModeResponse" in source
    assert "if (!isAiModeRoute" in source


def test_worker_rejects_redirect_to_standard_google_search(monkeypatch):
    class FakePage:
        url = "https://www.google.com/search?q=ordinary+search"

        def bring_to_front(self):
            pass

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    monkeypatch.setattr(bridge, "_get_page", lambda: FakePage())

    with pytest.raises(RuntimeError, match="не вкладка Google AI Mode"):
        bridge._send_prompt_worker("Какая погода в Сочи?")


def test_custom_system_prompt_is_saved_and_reloaded(tmp_path, monkeypatch):
    settings_file = tmp_path / "winda_settings.json"
    original = remote_app.ollama_agent.get_settings()
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_app, "SETTINGS_FILE", settings_file)
    monkeypatch.setattr(remote_app, "_authorize", lambda _pin: None)

    try:
        response = asyncio.run(remote_app.save_settings(
            {"system_prompt": "Мой постоянный промпт для Gemma"}, "12345678"
        ))
        assert response["ok"] is True
        assert json.loads(settings_file.read_text(encoding="utf-8"))["system_prompt"] == (
            "Мой постоянный промпт для Gemma"
        )
        assert remote_app.ollama_agent.get_settings()["system_prompt"] == (
            "Мой постоянный промпт для Gemma"
        )

        changed = remote_app.ollama_agent.get_settings()
        changed["system_prompt"] = "Временное значение"
        remote_app.ollama_agent.apply_settings(changed)
        remote_app._load_settings()
        assert remote_app.ollama_agent.get_settings()["system_prompt"] == (
            "Мой постоянный промпт для Gemma"
        )
    finally:
        remote_app.ollama_agent.apply_settings(original)


def test_settings_validation_accepts_maximum_model_context():
    settings = remote_app._validated_settings(
        {"num_ctx": 131072, "history_messages": 24, "history_chars": 16000,
         "temperature": 0.25, "system_prompt": "Промпт Winda"},
        remote_app.ollama_agent.get_settings(),
    )
    assert settings["num_ctx"] == 131072
    assert settings["history_messages"] == 24
    assert settings["history_chars"] == 16000
    assert settings["system_prompt"] == "Промпт Winda"


def test_settings_validation_rejects_context_above_model_window():
    with pytest.raises(HTTPException) as error:
        remote_app._validated_settings({"num_ctx": 131073}, remote_app.ollama_agent.get_settings())
    assert error.value.status_code == 422



def test_user_error_sanitizer_hides_google_and_gemma_identifiers():
    clean = remote_app._sanitize_user_error(
        "Google скачал пустой файл; gemma4:e2b вернула ошибку на google.com"
    )
    assert "Google" not in clean
    assert "google.com" not in clean
    assert "gemma4:e2b" not in clean
    assert "внешний источник" in clean
    assert "выбранная модель" in clean


def test_browser_worker_keeps_ai_mode_in_background():
    source = inspect.getsource(remote_app.BrowserBridge._get_page)
    worker = inspect.getsource(remote_app.BrowserBridge._send_prompt_worker)
    assert '"background": True' in source
    assert 'Target.createTarget' in source
    assert 'page.bring_to_front()' not in worker


def test_browser_bridge_reuses_the_same_ai_mode_tab_for_follow_up_turns(monkeypatch):
    class FakePage:
        url = "https://www.google.com/ai"

        def is_closed(self):
            return False

    class FakeContext:
        pages = [FakePage()]

    class FakeBrowser:
        contexts = [FakeContext()]

        def is_connected(self):
            return True

        def new_browser_cdp_session(self):
            raise AssertionError("A new tab must not be created for a follow-up turn")

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    bridge._playwright = object()
    bridge._browser = FakeBrowser()
    bridge._page = None
    bridge.cdp_url = "remote-debugging://chrome"
    monkeypatch.setattr(
        remote_app.BrowserBridge,
        "_is_ai_mode_page",
        staticmethod(lambda page: page.url == "https://www.google.com/ai"),
    )

    first_turn_page = bridge._get_page()
    second_turn_page = bridge._get_page()

    assert first_turn_page is second_turn_page
    assert first_turn_page is FakeBrowser.contexts[0].pages[0]



def test_browser_bridge_reuses_existing_google_search_tab_instead_of_opening_another(monkeypatch):
    class FakePage:
        def __init__(self):
            self.url = "https://www.google.com/search?q=old+query"
            self.navigations = []

        def is_closed(self):
            return False

        def goto(self, url, **_kwargs):
            self.navigations.append(url)
            self.url = url

    page = FakePage()

    class FakeContext:
        pages = [page]

    class FakeBrowser:
        contexts = [FakeContext()]

        def is_connected(self):
            return True

        def new_browser_cdp_session(self):
            raise AssertionError("An existing Google tab must be reused")

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    bridge._playwright = object()
    bridge._browser = FakeBrowser()
    bridge._page = None
    bridge.cdp_url = "remote-debugging://chrome"

    selected = bridge._get_page()

    assert selected is page
    assert page.url == remote_app.AI_MODE_URL
    assert page.navigations == [remote_app.AI_MODE_URL]
    assert len(FakeBrowser.contexts[0].pages) == 1
    assert bridge._get_page() is page
    assert len(FakeBrowser.contexts[0].pages) == 1


def test_browser_bridge_creates_only_one_background_tab_when_no_google_tab_exists(monkeypatch):
    class FakePage:
        def __init__(self):
            self.url = "about:blank"
            self.navigations = []

        def is_closed(self):
            return False

        def goto(self, url, **_kwargs):
            self.navigations.append(url)
            self.url = url

    page = FakePage()

    class FakeContext:
        def __init__(self):
            self.pages = []
            self.handlers = {}

        def on(self, event, callback):
            self.handlers[event] = callback

        def remove_listener(self, event, callback):
            assert self.handlers[event] is callback
            del self.handlers[event]

    context = FakeContext()

    class FakeCdp:
        def send(self, method, params):
            assert method == "Target.createTarget"
            assert params == {"url": remote_app.AI_MODE_URL, "background": True}
            context.pages.append(page)
            context.handlers["page"](page)

        def detach(self):
            pass

    class FakeBrowser:
        contexts = [context]

        def __init__(self):
            self.created_targets = 0

        def is_connected(self):
            return True

        def new_browser_cdp_session(self):
            self.created_targets += 1
            return FakeCdp()

    browser = FakeBrowser()
    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    bridge._playwright = object()
    bridge._browser = browser
    bridge._page = None
    bridge.cdp_url = "remote-debugging://chrome"

    selected = bridge._get_page()

    assert selected is page
    assert page.url == remote_app.AI_MODE_URL
    assert page.navigations == [remote_app.AI_MODE_URL]
    assert len(context.pages) == 1
    assert bridge._get_page() is page
    assert browser.created_targets == 1
    assert len(context.pages) == 1


def test_browser_bridge_reuses_internal_ai_mode_route_without_dom_marker(monkeypatch):
    class FakePage:
        url = "https://www.google.com/search?udm=50&aep=11"

        def is_closed(self):
            return False

        def goto(self, *_args, **_kwargs):
            raise AssertionError("An existing AI Mode route must not be navigated away")

    page = FakePage()

    class FakeContext:
        pages = [page]

    class FakeBrowser:
        contexts = [FakeContext()]

        def is_connected(self):
            return True

        def new_browser_cdp_session(self):
            raise AssertionError("An existing AI Mode route must be reused")

    bridge = remote_app.BrowserBridge.__new__(remote_app.BrowserBridge)
    bridge._playwright = object()
    bridge._browser = FakeBrowser()
    bridge._page = None
    bridge.cdp_url = "remote-debugging://chrome"

    assert bridge._get_page() is page
    assert bridge._get_page() is page
    assert len(FakeBrowser.contexts[0].pages) == 1


def test_settings_keep_actual_ollama_model_names_visible():
    assert '$(id).value=key==="extra_options"' in remote_app._PAGE
    assert 'value="gemma4:e2b"' not in remote_app._PAGE
    assert 'value==="Winda"' not in remote_app._PAGE

def test_settings_ui_exposes_prompt_context_and_connection_controls():
    assert "Настройки Winda" in remote_app._PAGE
    assert "Системный промпт Winda" in remote_app._PAGE
    assert 'id="numCtx"' in remote_app._PAGE
    assert 'id="saveSettings"' in remote_app._PAGE
    assert 'id="testOllama"' in remote_app._PAGE
    assert "LAN · Gemma + Google" not in remote_app._PAGE
    assert "Gemma анализирует запрос" not in remote_app._PAGE