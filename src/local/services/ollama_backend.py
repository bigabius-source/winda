"""Shared Ollama chat backend for LoCAL2 agents.

Used by Critic and other non-generator agents that need simple prompt→text
generation via the /api/chat endpoint. GeneratorAgent does NOT use this —
it calls ollama.chat() directly to retain the raw response["message"] dict
for conversation history appending and tool call inspection.

Contract: chat() NEVER raises ordinary exceptions. Returns empty string on
request failures so callers apply their own policy. Process-control
exceptions (KeyboardInterrupt, SystemExit) are allowed to propagate.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def _ollama_debug() -> bool:
    """Read the optional debug flag without making diagnostics a failure point."""
    try:
        from local.config_loader import get_config
        return bool((get_config("system") or {}).get("ollama_debug", False))
    except Exception:
        return False


class OllamaBackend:
    """Minimal Ollama /api/chat wrapper for non-generator agents (e.g. Critic).

    Args:
        model:      Ollama model name (e.g. "prometheus:7b").
        host:       Optional backend URL override. Empty → ollama library default.
        timeout:    Request timeout seconds (defaults to 120 to avoid indefinite waits).
        agent_name: Used in debug log lines.
    """

    def __init__(
        self,
        model: str,
        host: str = "",
        timeout: Optional[int] = 120,
        agent_name: str = "",
    ) -> None:
        self.model = model
        self._host = host
        self._timeout = timeout
        self._agent_name = agent_name or "?"

    def chat(
        self,
        messages: list[dict],
        *,
        think: bool = False,
        options: Optional[dict] = None,
    ) -> tuple[str, str]:
        """Call ollama /api/chat and return (response_text, thinking_text).

        Both strings are empty on ordinary request failure — never raises
        ordinary exceptions. KeyboardInterrupt and SystemExit propagate.
        """
        try:
            client = self._make_client()
        except Exception as exc:
            logger.warning("OllamaBackend: client construction failed: %s", exc)
            return "", ""

        chat_kwargs: dict = {"model": self.model, "messages": messages, "think": think}
        if options:
            chat_kwargs["options"] = options

        import time as _time
        _t0 = _time.time()
        if _ollama_debug():
            _total_len = sum(len(m.get("content", "") or "") for m in messages)
            print(
                f"[ollama.chat START] {_time.strftime('%H:%M:%S')} "
                f"agent={self._agent_name} model={self.model} "
                f"messages={len(messages)} total_chars={_total_len}"
            )

        try:
            response = client.chat(**chat_kwargs)
            if _ollama_debug():
                print(f"[ollama.chat OK] elapsed={_time.time()-_t0:.1f}s agent={self._agent_name}")
        except Exception as exc:
            if _ollama_debug():
                print(f"[ollama.chat FAIL] elapsed={_time.time()-_t0:.1f}s agent={self._agent_name} error={exc}")
            logger.warning("OllamaBackend: chat failed for model=%s: %s", self.model, exc)
            return "", ""

        # A malformed or unexpected SDK response must not violate the public
        # contract: callers always receive a pair of strings.
        message = getattr(response, "message", None)
        if message is None:
            logger.warning("OllamaBackend: model=%s returned a response without a message", self.model)
            return "", ""
        raw_text = getattr(message, "content", None)
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        # thinking is on response.message, not response, for the chat endpoint
        raw_thinking = getattr(message, "thinking", None)
        thinking = raw_thinking.strip() if isinstance(raw_thinking, str) else ""
        return text, thinking

    def _make_client(self):
        import ollama
        client_kwargs: dict = {}
        host = os.environ.get("OLLAMA_HOST") or self._host
        if host:
            client_kwargs["host"] = host
        if self._timeout is not None:
            client_kwargs["timeout"] = self._timeout
        # Never retry without the configured timeout: doing so could turn a
        # bounded request into an indefinitely blocking one on older SDKs.
        return ollama.Client(**client_kwargs)
