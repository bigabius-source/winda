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
    """Resolve Chroma storage without mistaking an empty folder for a database.

    Prefer an already-established database in the stable user data directory.
    If none exists, discover legacy databases in the repository root and then
    the current working directory. New installations use the user data dir.
    """
    candidate = Path(configured_path).expanduser()
    if candidate.is_absolute():
        return candidate

    data_path = (get_data_dir() / candidate).resolve()
    if (data_path / "chroma.sqlite3").is_file():
        return data_path

    repo_path = (Path(__file__).resolve().parents[2] / candidate).resolve()
    if (repo_path / "chroma.sqlite3").is_file():
        return repo_path

    cwd_path = (Path.cwd() / candidate).resolve()
    if (cwd_path / "chroma.sqlite3").is_file():
        return cwd_path

    return data_path
