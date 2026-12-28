"""YAML-based config loader for LoCAL2 agents and services."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml


logger = logging.getLogger(__name__)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge config layers recursively; explicit user values always win."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _config_search_paths(name: str) -> list[Path]:
    """Return candidate config paths in priority order.

    1. User data dir (``~/.local2/config/``) — user-editable, takes precedence.
    2. Repo ``config/`` dir — present in dev checkouts.
    3. Bundled package defaults (``src/local/defaults/``) — fallback for installed package.
    """
    from local.data_dir import get_data_dir, get_defaults_dir

    filename = f"{name}.yaml"
    return [
        get_data_dir() / "config" / filename,
        _repo_root() / "config" / filename,
        get_defaults_dir() / filename,
    ]


class ConfigManager:
    """In-process cache of YAML configs loaded from ``config/<name>.yaml``.

    All agents and services call ``get_config(name)`` rather than reading
    YAML directly. Cache is process-wide (class-level dict). Call
    ``invalidate(name)`` to force a fresh read on next access — used by
    ``BaseTool`` when it receives a ``TOOL_SCHEMA_REQUEST``.
    """

    _configs: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(cls, name: str) -> dict[str, Any]:
        """Load ``<name>.yaml``, searching user data dir then repo then package defaults.

        Args:
            name: Config file stem (e.g. ``"generator"`` loads
                ``config/generator.yaml``).

        Returns:
            Parsed YAML as a dict, or ``{}`` if not found anywhere.
        """
        if name in cls._configs:
            return cls._configs[name]
        # Load low-priority defaults first, then overlay repository and user
        # configs. This lets existing user profiles inherit newly added schema
        # and settings keys without overwriting any explicit user values.
        config: dict[str, Any] = {}
        for path in reversed(_config_search_paths(name)):
            try:
                with path.open("r", encoding="utf-8") as f:
                    layer = yaml.safe_load(f) or {}
            except FileNotFoundError:
                continue
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                logger.warning(
                    "Ignoring unreadable config %s; falling back to lower-priority settings: %s",
                    path,
                    exc,
                )
                continue
            if layer is None:
                layer = {}
            if isinstance(layer, dict):
                config = _deep_merge(config, layer)
                if name == "generator" and isinstance(layer.get("model"), str):
                    layer_models = layer.get("models")
                    if not isinstance(layer_models, dict) or not layer_models.get("default"):
                        if not isinstance(config.get("models"), dict):
                            config["models"] = {}
                        config["models"]["default"] = layer["model"]
                    config.pop("model", None)
            else:
                logger.warning("Ignoring config %s: expected a YAML mapping, got %s", path, type(layer).__name__)

        # Migrate known broken defaults in memory only. User config files are
        # never rewritten, and unrelated custom settings remain untouched.
        if name == "critic":
            if config.get("model") == "prometheus-7b:latest":
                config["model"] = "gemma4:e4b"
            if config.get("num_ctx") == 32000:
                config["num_ctx"] = 8192
            if config.get("grade_timeout") == 30:
                config["grade_timeout"] = 120
        elif name == "generator":
            if config.get("num_ctx") == 131072:
                config["num_ctx"] = 16384
            if str(config.get("post_tool_think_prefill") or "").startswith("<|channel>thought"):
                config.pop("post_tool_think_prefill", None)

        cls._configs[name] = config
        return config

    @classmethod
    def save(cls, name: str, config: dict[str, Any]) -> None:
        """Write config to the user data dir and update cache.

        Always writes to ``~/.local2/config/<name>.yaml`` so that the installed
        package files are never modified by user edits.

        Args:
            name: Config file stem.
            config: Dict to serialise.
        """
        from local.data_dir import get_data_dir

        config_dir = get_data_dir() / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{name}.yaml"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=config_dir,
                prefix=f".{name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                temp_path = Path(f.name)
                yaml.safe_dump(
                    dict(config),
                    f,
                    allow_unicode=True,
                    default_flow_style=False,
                    sort_keys=False,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, config_path)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove temporary config file %s", temp_path)
        cls._configs[name] = dict(config)

    @classmethod
    def invalidate(cls, name: str | None = None) -> None:
        """Clear cached config(s). Pass None to clear all."""
        if name is None:
            cls._configs.clear()
        else:
            cls._configs.pop(name, None)


def get_config(name: str) -> dict[str, Any]:
    """Return the config dict for ``<name>.yaml``, caching on first read.

    Args:
        name: Config file stem (e.g. ``"generator"`` → ``config/generator.yaml``).

    Returns:
        Parsed YAML as a dict, or ``{}`` if the file is absent everywhere.
    """
    return ConfigManager.load(name)
