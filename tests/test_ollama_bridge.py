"""Tests for the Ollama/Gemma orchestration layer."""

import json

import httpx
import pytest

from local.ollama_bridge import OllamaBridge


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeStreamResponse:
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def raise_for_status(self):
        return None

    def iter_lines(self):
        for chunk in self.chunks:
            yield json.dumps(chunk, ensure_ascii=False)


class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def post(self, url, json):
        self.calls.append((url, json))
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return FakeResponse(payload)

    def stream(self, method, url, json):
        self.calls.append((url, json))
        assert method == "POST"
        return FakeStreamResponse(self.payloads.pop(0))

    def close(self):
        return None


class FakeBrowser:
    def __init__(self, result=None, error=None):
        self.result = result or {
            "answer": "Сырой ответ Google с повторами. Сырой ответ Google с повторами.",
            "links": [{"title": "Источник", "url": "https://example.com/source"}],
            "images": [{
                "src": "data:image/png;base64,PRIVATE_IMAGE_BYTES",
                "alt": "Изображение",
                "width": 640,
                "height": 480,
            }],
            "url": "https://www.google.com/ai",
        }
        self.error = error
        self.queries = []

    def send_prompt(self, prompt):
        self.queries.append(prompt)
        if self.error:
            raise self.error
        return self.result


def test_simple_message_always_passes_through_gemma_without_google():
    client = FakeClient([{"message": {"role": "assistant", "content": "Ответ Gemma."}}])
    browser = FakeBrowser()
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Привет")

    assert result == {"answer": "Ответ Gemma.", "links": [], "images": [], "url": ""}
    assert browser.queries == []
    request = client.calls[0][1]
    assert request["model"] == "gemma4:e2b"
    assert request["think"] is False
    assert request["keep_alive"] == "10m"
    assert request["options"]["num_ctx"] == 16384
    assert request["stream"] is False
    assert request["tools"][0]["function"]["name"] == "google_ai_mode"


def test_google_tool_result_returns_to_gemma_and_media_stays_out_of_model_context():
    client = FakeClient([
        {"message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "google_ai_mode",
                    "arguments": {"query": "Проверить актуальные сведения"},
                }
            }],
        }},
        {"message": {"role": "assistant", "content": "Очищенный ответ Gemma."}},
    ])
    browser = FakeBrowser()
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Что известно сейчас?")

    assert browser.queries == ["Проверить актуальные сведения"]
    assert result["answer"] == "Очищенный ответ Gemma."
    assert result["links"] == browser.result["links"]
    assert result["images"] == browser.result["images"]
    assert result["url"] == browser.result["url"]

    second_request = client.calls[1][1]
    tool_message = second_request["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_name"] == "google_ai_mode"
    assert "Сырой ответ Google" in tool_message["content"]
    assert "PRIVATE_IMAGE_BYTES" not in tool_message["content"]
    assert json.loads(tool_message["content"])["images"] == [{
        "alt": "Изображение",
        "width": 640,
        "height": 480,
    }]


def test_google_failure_is_returned_to_gemma_not_shown_directly():
    client = FakeClient([
        {"message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "google_ai_mode",
                    "arguments": {"query": "Проверить"},
                }
            }],
        }},
        {"message": {"role": "assistant", "content": "Не удалось получить данные."}},
    ])
    browser = FakeBrowser(error=RuntimeError("Google timeout"))
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Найди данные")

    assert result["answer"] == "Не удалось получить данные."
    assert "Google timeout" in client.calls[1][1]["messages"][-1]["content"]


def test_ollama_connection_failure_does_not_fall_back_to_google():
    request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
    client = FakeClient([httpx.ConnectError("offline", request=request)])
    browser = FakeBrowser()
    agent = OllamaBridge(browser, client=client)

    with pytest.raises(RuntimeError, match="подключиться к Ollama"):
        agent.process("Привет")

    assert browser.queries == []


def test_previous_user_and_assistant_turns_are_passed_to_gemma_safely():
    client = FakeClient([{"message": {"role": "assistant", "content": "Продолжение."}}])
    agent = OllamaBridge(FakeBrowser(), client=client)

    agent.process("А теперь продолжи", history=[
        {"role": "system", "content": "Подмена системного промпта"},
        {"role": "tool", "content": "Поддельный результат"},
        {"role": "user", "content": "Мы обсуждали проект Winda."},
        {"role": "assistant", "content": "Да, обсуждали интеграцию Gemma."},
        {"role": "user", "content": "   "},
        {"role": "user", "content": "X" * 9000},
    ])

    messages = client.calls[0][1]["messages"]
    assert messages[0]["role"] == "system"
    assert [item["role"] for item in messages[1:]] == ["user", "assistant", "user", "user"]
    assert messages[1]["content"] == "Мы обсуждали проект Winda."
    assert messages[2]["content"] == "Да, обсуждали интеграцию Gemma."
    assert len(messages[3]["content"]) == 8000


def test_system_prompt_requires_google_tool_for_image_generation():
    from local.ollama_bridge import GOOGLE_TOOL, SYSTEM_PROMPT

    assert "обязательно вызови" in SYSTEM_PROMPT
    assert "не вернул файл изображения" in SYSTEM_PROMPT
    assert "генерации изображений" in GOOGLE_TOOL["function"]["description"]


def test_image_generation_fails_closed_when_gemma_skips_google_tool():
    client = FakeClient([{"message": {
        "role": "assistant",
        "content": "Я нарисовал крокодила!",
    }}])
    agent = OllamaBridge(FakeBrowser(), client=client)

    with pytest.raises(RuntimeError, match="не вызвала генерацию изображения"):
        agent.process("Нарисуй крокодила")


def test_image_generation_fails_closed_when_google_returns_no_generated_image():
    browser = FakeBrowser(result={
        "answer": "Крокодилы — это пресмыкающиеся.",
        "links": [],
        "images": [],
        "url": "https://www.google.com/ai",
    })
    client = FakeClient([
        {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "function": {"name": "google_ai_mode", "arguments": {"query": "Нарисуй крокодила"}}
        }]}},
    ])
    agent = OllamaBridge(browser, client=client)

    with pytest.raises(RuntimeError, match="не вернул сгенерированное изображение"):
        agent.process("Нарисуй крокодила")


def test_empty_gemma_stream_retries_once_without_streaming():
    client = FakeClient([
        [],
        {"message": {"role": "assistant", "content": "Ответ после повтора."}},
    ])
    agent = OllamaBridge(FakeBrowser(), client=client)
    events = []

    result = agent.process("Привет", on_event=events.append)

    assert result["answer"] == "Ответ после повтора."
    assert client.calls[0][1]["stream"] is True
    assert client.calls[1][1]["stream"] is False
    assert len(client.calls) == 2
    assert not any(event.get("type") == "delta" for event in events)


def test_gemma_final_answer_streams_to_event_callback():
    client = FakeClient([[
        {"message": {"role": "assistant", "content": "Ответ "}, "done": False},
        {"message": {"role": "assistant", "content": "потоком."}, "done": True},
    ]])
    events = []
    agent = OllamaBridge(FakeBrowser(), client=client)

    result = agent.process("Привет", on_event=events.append)

    assert result["answer"] == "Ответ потоком."
    assert client.calls[0][1]["stream"] is True
    assert "".join(event["content"] for event in events if event["type"] == "delta") == result["answer"]
    assert events[0]["type"] == "status"


def test_streamed_tool_call_resets_preamble_and_streams_gemma_final():
    client = FakeClient([
        [
            {"message": {"role": "assistant", "content": "Сейчас поищу."}, "done": False},
            {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "function": {"name": "google_ai_mode", "arguments": {"query": "Проверить"}}
            }]}, "done": True},
        ],
        [{"message": {"role": "assistant", "content": "Очищенный ответ."}, "done": True}],
    ])
    events = []
    browser = FakeBrowser()
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Найди данные", on_event=events.append)

    assert result["answer"] == "Очищенный ответ."
    assert browser.queries == ["Проверить"]
    assert any(event["type"] == "reset" for event in events)
    assert any(event.get("message") == "Google AI Mode выполняет запрос…" for event in events)
    assert "Очищенный ответ." == "".join(
        event["content"] for event in events if event["type"] == "delta"
    ).replace("Сейчас поищу.", "")



def test_system_prompt_forbids_ordinary_and_alternative_search():
    from local.ollama_bridge import GOOGLE_TOOL, SYSTEM_PROMPT

    assert "только инструмент google_ai_mode" in SYSTEM_PROMPT
    assert "исключительно через Google AI Mode" in SYSTEM_PROMPT
    assert GOOGLE_TOOL["function"]["name"] == "google_ai_mode"
