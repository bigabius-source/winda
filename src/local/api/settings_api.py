"""Config YAML read/write helpers for the settings REST API.

Only an allow-listed set of config sections can be accessed. Reads and writes
use the same ConfigManager/data directory as the runtime agents.
"""
from __future__ import annotations

from typing import Any

from local.config_loader import ConfigManager, get_config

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
    merged = dict(get_config(name) or {})
    merged.update(data)
    ConfigManager.save(name, merged)


def _validate(name: str) -> None:
    if name not in _ALLOWED_SECTIONS:
        raise ValueError(f"Unknown config section: {name!r}")
