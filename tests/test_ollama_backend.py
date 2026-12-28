"""Contract tests for OllamaBackend without a live Ollama server."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from local.services.ollama_backend import OllamaBackend


def test_chat_returns_content_and_thinking():
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content="  answer  ", thinking="  reason  ")
    )
    backend = OllamaBackend(model="test-model", timeout=17)

    with patch("ollama.Client", return_value=client), patch(
        "local.services.ollama_backend._ollama_debug", return_value=False
    ):
        result = backend.chat([{"role": "user", "content": "hello"}])

    assert result == ("answer", "reason")
    client.chat.assert_called_once()


def test_chat_returns_empty_pair_for_response_without_message():
    client = MagicMock()
    client.chat.return_value = object()
    backend = OllamaBackend(model="test-model")

    with patch("ollama.Client", return_value=client), patch(
        "local.services.ollama_backend._ollama_debug", return_value=False
    ):
        result = backend.chat([{"role": "user", "content": "hello"}])

    assert result == ("", "")


def test_chat_returns_empty_pair_when_request_fails():
    client = MagicMock()
    client.chat.side_effect = RuntimeError("server unavailable")
    backend = OllamaBackend(model="test-model")

    with patch("ollama.Client", return_value=client), patch(
        "local.services.ollama_backend._ollama_debug", return_value=False
    ):
        result = backend.chat([{"role": "user", "content": "hello"}])

    assert result == ("", "")


def test_default_client_timeout_is_finite():
    backend = OllamaBackend(model="test-model")

    with patch("ollama.Client") as client:
        backend._make_client()

    assert client.call_args.kwargs["timeout"] == 120


def test_debug_flag_is_safe_when_system_config_is_missing():
    from local.services.ollama_backend import _ollama_debug

    with patch("local.config_loader.get_config", return_value=None):
        assert _ollama_debug() is False


def test_client_construction_does_not_silently_drop_timeout():
    backend = OllamaBackend(model="test-model", timeout=17)

    with patch("ollama.Client", side_effect=TypeError("unsupported timeout")) as client:
        try:
            backend._make_client()
        except TypeError:
            pass
        else:
            raise AssertionError("client construction should fail rather than drop the timeout")

    client.assert_called_once_with(timeout=17)



def test_chat_returns_empty_strings_for_non_string_content_fields():
    client = MagicMock()
    client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content=123, thinking={"unexpected": "object"})
    )
    backend = OllamaBackend(model="test-model")

    with patch("ollama.Client", return_value=client), patch(
        "local.services.ollama_backend._ollama_debug", return_value=False
    ):
        result = backend.chat([{"role": "user", "content": "hello"}])

    assert result == ("", "")
