"""Config YAML read/write helpers for the settings REST API.

Only an allow-listed set of config sections can be accessed. Reads and writes
use the same ConfigManager/data directory as the runtime agents.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any

from local.config_loader import ConfigManager, _deep_merge, get_config

_ALLOWED_SECTIONS = frozenset({
    "generator",
    "compaction",
    "critic",
    "memory",
    "web_search",
    "location",
    "librarian",
    "search_memory",
    "semantic_scholar",
    "personas",
    "remember_this",
    "web_fetch",
})


def list_sections() -> list[str]:
    """Return the sorted list of configurable section names."""
    return sorted(_ALLOWED_SECTIONS)


def read_section(name: str) -> dict[str, Any]:
    """Return the effective config, including bundled defaults."""
    _validate(name)
    return dict(get_config(name) or {})


def write_section(name: str, data: dict[str, Any]) -> None:
    """Merge a partial update into the effective config and persist it.

    ConfigManager.save writes to LOCAL2_DATA_DIR/config (or ~/.local2/config),
    creates the directory, uses UTF-8, and refreshes the in-process cache.
    """
    _validate(name)
    if not isinstance(data, dict):
        raise ValueError("Config section data must be an object.")
    validate_section(name, data)
    patch = dict(data)
    if name == "generator" and isinstance(patch.get("model"), str):
        model_map = dict(patch.get("models") or {})
        model_map.setdefault("default", patch["model"])
        patch["models"] = model_map
        patch.pop("model", None)
    merged = _deep_merge(dict(get_config(name) or {}), patch)
    validate_section(name, merged)
    ConfigManager.save(name, merged)



def validate_section(name: str, data: dict[str, Any]) -> None:
    """Validate common settings types and safety-critical numeric ranges."""
    _validate(name)
    if not isinstance(data, dict):
        raise ValueError("Config section data must be an object.")

    positive_numbers = {
        "timeout", "manual_captcha_timeout", "tool_timeout", "ollama_timeout",
        "grade_timeout", "request_timeout",
    }
    positive_integers = {
        "num_ctx", "max_results", "google_searches_per_query", "max_chars",
        "max_tool_iterations", "max_history_turns",
    }
    for key, value in data.items():
        if key in positive_numbers or key.endswith("_timeout"):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{key} must be a finite number greater than zero.")
        if key in positive_integers:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer.")

    if "model" in data and (
        not isinstance(data["model"], str) or not data["model"].strip()
    ):
        raise ValueError("model must be a non-empty string.")
    if "models" in data:
        models = data["models"]
        if not isinstance(models, dict):
            raise ValueError("models must be an object mapping model roles to names.")
        for role, model_name in models.items():
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError(f"models.{role} must be a non-empty string.")
    if "temperature" in data:
        value = data["temperature"]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not 0 <= float(value) <= 2
        ):
            raise ValueError("temperature must be a finite number between 0 and 2.")
    if "think" in data and not isinstance(data["think"], bool):
        raise ValueError("think must be a boolean.")

    if name == "web_search":
        provider = data.get("provider")
        if "provider" in data and (
            not isinstance(provider, str)
            or provider not in {"noapi_google", "google", "google_browser", "searxng", "mock"}
        ):
            raise ValueError("provider must be noapi_google, google, google_browser, searxng, or mock.")
        url = data.get("searxng_url")
        if url is not None and (
            not isinstance(url, str) or not url.startswith(("http://", "https://"))
        ):
            raise ValueError("searxng_url must be an HTTP or HTTPS URL.")


def _validate(name: str) -> None:
    if name not in _ALLOWED_SECTIONS:
        raise ValueError(f"Unknown config section: {name!r}")
