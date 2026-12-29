"""Tests for ModelService compaction configuration and failure reporting."""

from types import SimpleNamespace
import threading
from unittest.mock import MagicMock

from local.protocol.envelope import MessageEnvelope
from local.protocol.messages import CompactionResult
from local.services.model_service import ModelService


def _service():
    service = ModelService.__new__(ModelService)
    service._model_override = None
    service._conv = MagicMock()
    service._conv.get_history_snapshot.return_value = (
        [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ],
        1,
    )
    service._conv.get_token_count.return_value = 100
    service._conv.replace_messages_if_revision.return_value = True
    service._pub = MagicMock()
    return service


def _envelope():
    return MessageEnvelope.create(
        message_type="compaction_request",
        subject="compaction.request",
        sender_id="test",
        payload={"session_id": "session-1"},
        correlation_id="query-1",
    )


def test_compaction_uses_models_default_and_finite_timeout(monkeypatch):
    service = _service()
    configs = {
        "generator": {"models": {"default": "gemma4:e4b"}, "ollama_timeout": 7},
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Short summary"))
    client_factory = MagicMock(return_value=client)
    monkeypatch.setattr("ollama.Client", client_factory)

    service._compact(_envelope())

    client_factory.assert_called_once_with(timeout=7.0)
    assert client.chat.call_args.kwargs["model"] == "gemma4:e4b"
    result = service._pub.publish.call_args.args[0]
    assert isinstance(result, CompactionResult)
    assert result.summary == "Short summary"
    assert result.error == ""
    client.close.assert_called_once()


def test_compaction_prefers_cli_model_override(monkeypatch):
    service = _service()
    service._model_override = "qwen3:0.6b"
    configs = {
        "generator": {"models": {"default": "gemma4:e4b"}, "ollama_timeout": 7},
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Short summary"))
    monkeypatch.setattr("ollama.Client", MagicMock(return_value=client))

    service._compact(_envelope())

    assert client.chat.call_args.kwargs["model"] == "qwen3:0.6b"


def test_compaction_keeps_complete_tool_call_turn_and_summarizes_only_prefix(monkeypatch):
    service = _service()
    history = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Find something"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "web_search", "arguments": {"query": "example"}}}
        ]},
        {"role": "tool", "content": "Search results", "name": "web_search"},
        {"role": "assistant", "content": "Final answer"},
    ]
    service._conv.get_history_snapshot.return_value = (history, 1)
    configs = {
        "generator": {"models": {"default": "gemma4:e4b"}, "ollama_timeout": 7},
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Earlier summary"))
    monkeypatch.setattr("ollama.Client", MagicMock(return_value=client))

    service._compact(_envelope())

    summary_input = client.chat.call_args.kwargs["messages"][1]["content"]
    assert "Earlier question" in summary_input
    assert "Find something" not in summary_input
    compacted = service._conv.replace_messages_if_revision.call_args.args[1]
    assert compacted[0]["role"] == "system"
    assert compacted[0]["content"] == "[SUMMARY] Earlier summary"
    assert compacted[1:] == history[2:]


def test_compaction_reports_missing_model_instead_of_silently_failing(monkeypatch):
    service = _service()
    configs = {
        "generator": {"models": {}},
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])

    service._compact(_envelope())

    result = service._pub.publish.call_args.args[0]
    assert isinstance(result, CompactionResult)
    assert "No generator model configured" in result.error
    assert service._conv.replace_messages_if_revision.call_count == 0



def test_compaction_waits_for_active_generation_session_lock(tmp_path):
    from local.services.conversation_service import ConversationService

    conv = ConversationService(persist_path=str(tmp_path / "history.json"))
    service = ModelService.__new__(ModelService)
    service._conv = conv
    service._pub = MagicMock()
    entered = threading.Event()
    service._compact_impl = lambda envelope: entered.set()
    envelope = MessageEnvelope.create(
        message_type="compaction_request",
        subject="compaction.request",
        sender_id="test",
        payload={"session_id": "session-1"},
        correlation_id="query-1",
    )

    with conv.session_operation("session-1"):
        worker = threading.Thread(target=service._compact, args=(envelope,))
        worker.start()
        assert not entered.wait(0.05)

    assert entered.wait(1.0)
    worker.join(timeout=1.0)
    assert not worker.is_alive()



def test_recompaction_carries_forward_the_previous_system_summary(monkeypatch):
    service = _service()
    history = [
        {"role": "system", "content": "[SUMMARY] Older context"},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
    ]
    service._conv.get_history_snapshot.return_value = (history, 2)
    configs = {
        "generator": {"models": {"default": "gemma4:e4b"}, "ollama_timeout": 7},
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Updated summary"))
    monkeypatch.setattr("ollama.Client", MagicMock(return_value=client))

    service._compact(_envelope())

    summary_input = client.chat.call_args.kwargs["messages"][1]["content"]
    assert "[SUMMARY] Older context" in summary_input
    compacted = service._conv.replace_messages_if_revision.call_args.args[1]
    assert compacted[0] == {"role": "system", "content": "[SUMMARY] Updated summary"}
    assert compacted[1:] == history[3:]



def test_compaction_disables_thinking_when_generator_setting_is_false(monkeypatch):
    service = _service()
    configs = {
        "generator": {
            "models": {"default": "gemma4:e4b"},
            "think": False,
        },
        "compaction": {
            "tail_turns": 1,
            "system_prompt": "Summarize.",
            "summary_prefix": "[SUMMARY]",
        },
    }
    monkeypatch.setattr("local.services.model_service.get_config", lambda name: configs[name])
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Short summary"))
    monkeypatch.setattr("ollama.Client", MagicMock(return_value=client))

    service._compact(_envelope())

    assert client.chat.call_args.kwargs["think"] is False
