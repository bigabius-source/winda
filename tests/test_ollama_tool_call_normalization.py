"""Normalization tests for tool-call arguments returned by Ollama."""
from types import SimpleNamespace

from local.agents.ollama_types import OllamaToolCall


def test_from_any_decodes_json_string_arguments():
    call = OllamaToolCall.from_any({
        "function": {"name": "web_search", "arguments": '{"query":"hello"}'}
    })
    assert call.name == "web_search"
    assert call.arguments == {"query": "hello"}


def test_from_any_replaces_invalid_argument_shapes_with_empty_dict():
    for arguments in ("not-json", ["query"], 42, None):
        call = OllamaToolCall.from_any({
            "function": {"name": "web_search", "arguments": arguments}
        })
        assert call.arguments == {}


def test_from_any_supports_sdk_objects_with_json_string_arguments():
    call = OllamaToolCall.from_any(SimpleNamespace(
        function=SimpleNamespace(name="web_search", arguments='{"query":"hello"}')
    ))
    assert call.arguments == {"query": "hello"}
