"""Tests for normalizing Ollama tool-call argument payloads."""

from local.agents.ollama_types import OllamaToolCall


def test_from_any_parses_json_string_arguments():
    call = OllamaToolCall.from_any({
        "function": {
            "name": "web_search",
            "arguments": '{"query":"current weather"}',
        },
    })
    assert call.name == "web_search"
    assert call.arguments == {"query": "current weather"}


def test_from_any_rejects_non_object_arguments_without_leaking_string():
    call = OllamaToolCall.from_any({
        "function": {"name": "web_fetch", "arguments": '["not", "an", "object"]'},
    })
    assert call.arguments == {}


def test_from_any_handles_malformed_json_arguments():
    call = OllamaToolCall.from_any({
        "function": {"name": "web_search", "arguments": '{"query":'},
    })
    assert call.arguments == {}
