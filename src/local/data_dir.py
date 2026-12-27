"""User data directory resolution for LoCAL2.

The data directory holds user-editable config files, the ChromaDB store, and
other mutable runtime data. It is separate from the installed package so that
upgrades never clobber user config.
"""
from __future__ import annotations

import os
from pathlib import Path


def get_data_dir() -> Path:
    """Return the LoCAL2 user data directory, creating it if absent."""
    env = os.environ.get("LOCAL2_DATA_DIR")
    if env:
        path = Path(env).expanduser().resolve()
    else:
        path = Path.home() / ".local2"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_defaults_dir() -> Path:
    """Return the directory containing bundled default YAML configs."""
    return Path(__file__).resolve().parent / "defaults"


def resolve_chroma_path(configured_path: str | os.PathLike) -> Path:
    """Resolve Chroma storage while preserving discoverable legacy locations.

    Relative paths historically resolved against CWD. Prefer an existing
    database in CWD or the repository root before using the stable data dir.
    This keeps old development databases visible when the app is launched
    through a shortcut or from a different working directory.
    """
    candidate = Path(configured_path).expanduser()
    if candidate.is_absolute():
        return candidate

    legacy_candidates = (
        (Path.cwd() / candidate).resolve(),
        (Path(__file__).resolve().parents[2] / candidate).resolve(),
    )
    for legacy_path in legacy_candidates:
        if legacy_path.exists():
            return legacy_path

    return (get_data_dir() / candidate).resolve()
