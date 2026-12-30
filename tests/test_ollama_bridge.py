"""Tests for the Ollama/Gemma orchestration layer."""

import json
import threading
import time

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
    assert [tool["function"]["name"] for tool in request["tools"]] == [
        "google_ai_mode"
    ]


def test_current_information_request_forces_google_when_gemma_skips_tool_call():
    client = FakeClient([
        {"message": {"role": "assistant", "content": "Я не могу проверить погоду."}},
        {"message": {"role": "assistant", "content": "В Сочи сегодня дождь."}},
    ])
    browser = FakeBrowser(result={
        "answer": "В Сочи сегодня дождь.",
        "links": [{"title": "Прогноз", "url": "https://example.com/weather"}],
        "images": [],
        "url": "https://www.google.com/ai",
    })
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Покажи погоду в Сочи на сегодня")

    assert browser.queries == ["Покажи погоду в Сочи на сегодня"]
    assert result["answer"] == "В Сочи сегодня дождь."
    assert len(client.calls) == 2
    assert any(item.get("role") == "tool" for item in client.calls[1][1]["messages"])


def test_google_requirement_classifier_catches_live_queries_only():
    requires = OllamaBridge._requires_google_ai_mode
    assert requires("Погода в Сочи сегодня")
    assert requires("Курс доллара сейчас")
    assert requires("Find the latest news")
    assert not requires("Объясни, как работает фотосинтез")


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
    assert len(messages[3]["content"]) == 9000


def test_relevant_older_code_is_selected_for_a_follow_up_fix():
    code = "def calculate_total(items):\\n    return sum(items)\\n"
    history = [
        {"role": "assistant", "content": "Предыдущая версия:\\n```python\\n" + code + "```"},
    ]
    for index in range(18):
        history.extend([
            {"role": "user", "content": f"Несвязанная тема номер {index}: погода и новости."},
            {"role": "assistant", "content": f"Ответ по несвязанной теме номер {index}."},
        ])

    settings = {
        "history_messages": 8,
        "history_chars": 24000,
        "num_ctx": 16384,
    }
    selected = OllamaBridge._select_relevant_history(
        history,
        "Исправь функцию calculate_total в предыдущем коде",
        settings,
    )

    assert any("def calculate_total(items):" in item["content"] for item in selected)
    assert len(selected) <= settings["history_messages"]
    assert sum(len(item["content"]) for item in selected) <= 32768


def test_history_selection_keeps_recent_turns_and_ignores_untrusted_roles():
    history = [
        {"role": "system", "content": "Не передавать"},
        {"role": "tool", "content": "Не передавать"},
        {"role": "user", "content": "Старый вопрос"},
        {"role": "assistant", "content": "Старый ответ"},
        {"role": "user", "content": "Последний вопрос"},
        {"role": "assistant", "content": "Последний ответ"},
    ]
    selected = OllamaBridge._select_relevant_history(
        history,
        "Продолжи",
        {"history_messages": 8, "history_chars": 24000, "num_ctx": 16384},
    )

    assert [item["content"] for item in selected] == [
        "Старый вопрос", "Старый ответ", "Последний вопрос", "Последний ответ"
    ]


def test_system_prompt_requires_google_tool_for_image_generation():
    from local.ollama_bridge import GOOGLE_TOOL, SYSTEM_PROMPT

    assert "обязательно вызови" in SYSTEM_PROMPT
    assert "не вернул файл изображения" in SYSTEM_PROMPT
    assert "генерации изображений" in GOOGLE_TOOL["function"]["description"]


def test_image_generation_forces_google_when_gemma_skips_tool_call():
    browser = FakeBrowser()
    client = FakeClient([
        {"message": {"role": "assistant", "content": "Я нарисовал крокодила!"}},
        {"message": {"role": "assistant", "content": "Изображение готово."}},
    ])
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Нарисуй крокодила")

    assert browser.queries == ["Нарисуй крокодила"]
    assert result["answer"] == "Изображение готово."
    assert result["images"] == browser.result["images"]
    assert len(client.calls) == 2
    assert client.calls[1][1]["messages"][-1]["role"] == "tool"


def test_image_generation_preserves_original_prompt_when_gemma_paraphrases_tool_query():
    browser = FakeBrowser()
    client = FakeClient([
        {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "function": {
                "name": "google_ai_mode",
                "arguments": {"query": "Откусанная плитка шоколада"},
            }
        }]}},
        {"message": {"role": "assistant", "content": "Изображение создано."}},
    ])
    agent = OllamaBridge(browser, client=client)

    result = agent.process("Нарисуй откусанную плитку шоколада")

    assert browser.queries == ["Нарисуй откусанную плитку шоколада"]
    assert result["images"] == browser.result["images"]
    assert result["answer"] == "Изображение создано."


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


def test_tool_followup_reserves_context_for_google_result_and_final_answer():
    browser = FakeBrowser(result={
        "answer": "Актуальный результат. " * 1000,
        "links": [{"title": "Источник", "url": "https://example.com/source"}],
        "images": [],
        "url": "https://www.google.com/ai",
    })
    client = FakeClient([
        {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "function": {
                "name": "google_ai_mode",
                "arguments": {"query": "Найди актуальные данные"},
            }
        }]}},
        {"message": {"role": "assistant", "content": "Краткий итог."}},
    ])
    agent = OllamaBridge(browser, client=client)
    settings = agent.get_settings()
    settings["num_ctx"] = 8192
    agent.apply_settings(settings)
    history = []
    for index in range(12):
        history.extend([
            {"role": "user", "content": f"Старый вопрос {index}: " + "x" * 1000},
            {"role": "assistant", "content": f"Старый ответ {index}: " + "y" * 1000},
        ])

    result = agent.process("Найди актуальные данные", history=history)

    assert result["answer"] == "Краткий итог."
    followup = client.calls[1][1]["messages"]
    prior = followup[1:next(
        i for i, item in enumerate(followup) if item["role"] == "user"
    )]
    assert sum(len(item["content"]) for item in prior) <= 2000
    tool_payload = json.loads(followup[-1]["content"])
    assert len(tool_payload["answer"]) <= 6144
    assert "Актуальный результат." in tool_payload["answer"]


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
    assert any(event.get("message") == "Winda выполняет запрос…" for event in events)
    assert "Очищенный ответ." == "".join(
        event["content"] for event in events if event["type"] == "delta"
    ).replace("Сейчас поищу.", "")



def test_system_prompt_uses_only_the_single_google_ai_mode_tool():
    from local.ollama_bridge import GOOGLE_TOOL, SYSTEM_PROMPT

    assert "единственную переиспользуемую вкладку Google AI Mode" in SYSTEM_PROMPT
    assert "Не используй обычный поиск" in SYSTEM_PROMPT
    assert GOOGLE_TOOL["function"]["name"] == "google_ai_mode"


def test_custom_system_prompt_is_used_and_changes_without_restart():
    client = FakeClient([
        {"message": {"role": "assistant", "content": "Первый ответ."}},
        {"message": {"role": "assistant", "content": "Второй ответ."}},
    ])
    agent = OllamaBridge(FakeBrowser(), client=client)

    settings = agent.get_settings()
    settings["system_prompt"] = "Пользовательский системный промпт №1"
    agent.apply_settings(settings)
    agent.process("Первый запрос")

    settings = agent.get_settings()
    settings["system_prompt"] = "Обновлённый системный промпт №2"
    agent.apply_settings(settings)
    agent.process("Второй запрос")

    assert client.calls[0][1]["messages"][0] == {
        "role": "system", "content": "Пользовательский системный промпт №1"
    }
    assert client.calls[1][1]["messages"][0] == {
        "role": "system", "content": "Обновлённый системный промпт №2"
    }


def test_runtime_settings_change_context_and_generation_options():
    client = FakeClient([{"message": {"role": "assistant", "content": "Готово."}}])
    agent = OllamaBridge(FakeBrowser(), client=client)
    settings = agent.get_settings()
    settings.update({"num_ctx": 131072, "temperature": 0.2, "top_p": 0.8,
                     "top_k": 30, "repeat_penalty": 1.05, "num_predict": 4096,
                     "history_messages": 20, "history_chars": 16000})
    agent.apply_settings(settings)
    agent.process("Проверка")
    request = client.calls[0][1]
    assert request["options"]["num_ctx"] == 131072
    assert request["options"]["temperature"] == 0.2
    assert request["options"]["top_p"] == 0.8
    assert request["options"]["top_k"] == 30
    assert request["options"]["repeat_penalty"] == 1.05
    assert request["options"]["num_predict"] == 4096
    assert request["think"] is False

def test_google_tool_is_the_only_advertised_browser_action():
    client = FakeClient([{"message": {"role": "assistant", "content": "Готово."}}])
    agent = OllamaBridge(FakeBrowser(), client=client)

    agent.process("Проверка")

    names = [tool["function"]["name"] for tool in client.calls[0][1]["tools"]]
    assert names == ["google_ai_mode"]

def test_process_serializes_complete_turns():
    agent = OllamaBridge(object(), client=FakeClient([]))
    state_lock = threading.Lock()
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    active = [0]
    maximum_active = [0]

    def fake_process_turn(prompt, _history=None, _on_event=None):
        with state_lock:
            active[0] += 1
            maximum_active[0] = max(maximum_active[0], active[0])
        if prompt == "first":
            first_started.set()
            assert release_first.wait(timeout=3)
        else:
            second_started.set()
        with state_lock:
            active[0] -= 1
        return {"answer": prompt, "links": [], "images": [], "url": ""}

    agent._process_turn = fake_process_turn
    first = threading.Thread(target=agent.process, args=("first",))
    second = threading.Thread(target=agent.process, args=("second",))

    first.start()
    assert first_started.wait(timeout=1)
    second.start()
    time.sleep(0.05)
    assert not second_started.is_set()
    assert maximum_active == [1]

    release_first.set()
    first.join(timeout=2)
    second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert second_started.is_set()
    assert maximum_active == [1]
    agent.close()

