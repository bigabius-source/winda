"""Tests for the lightweight Windows LAN bridge."""
import inspect
import json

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
    assert 'd.links?.length' in remote_app._PAGE
    assert 'link.href=item.url' in remote_app._PAGE
    assert 'd.images?.length' in remote_app._PAGE


def test_response_extractor_collects_answer_links_and_images():
    source = inspect.getsource(remote_app.BrowserBridge._extract_response)
    assert "Ответ в режиме ИИ" in source
    assert "querySelectorAll('a[href]')" in source
    assert "const imageSelector = 'img, [role=\"img\"], canvas" in source
    assert "canvas" in source
    assert "Перейти к основному контенту" not in source
    assert r".split('\\n')" in source
    assert r"cleaned.join('\\n')" in source
    assert 'mediaPending' in source
    assert 'async (prompt) => {' in source
    assert 'let mediaScope = rootFallback ? null : container' in source
    assert 'common.contains(download)' in source
    assert 'new URL(src).origin !== location.origin' in source
    assert "const lines = (container.innerText || '').split('\\\\n')" in source
    assert "clone.innerText" not in source
    assert 'const markerLineIndex = lines.findIndex' in source
    assert 'const responseLines = markerLineIndex >= 0 ? lines.slice(markerLineIndex + 1) : []' in source
    assert 'Начало|Конец' in source
    assert 'let skipSourceLines = 0' in source
    assert 'skipSourceLines = 2' in source
    assert 'answerText.includes(x.title)' in source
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
    assert 'time.monotonic() + (15 if image_prompt else 180)' in worker_source
    assert 'self._download_generated_image(page, remaining_ms, prompt)' in worker_source
    assert 'page.expect_download(timeout=max(1, timeout_ms))' in downloader_source
    assert 'text.lastIndexOf(prompt)' in downloader_source
    assert 'Вот сгенерированное изображение' in downloader_source
    assert 'button.click(timeout=max(1, timeout_ms))' in downloader_source
    assert 'download.path()' in downloader_source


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
    assert 14.5 <= clock[0] <= 15.5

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

