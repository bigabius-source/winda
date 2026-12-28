"""Tests for stable user-data path resolution."""

from pathlib import Path

from local.data_dir import resolve_chroma_path


def test_relative_chroma_path_uses_existing_legacy_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / ".chroma"
    legacy.mkdir()
    (legacy / "chroma.sqlite3").touch()
    data_dir = tmp_path / "user-data"
    monkeypatch.setattr("local.data_dir.get_data_dir", lambda: data_dir)

    assert resolve_chroma_path(".chroma") == legacy.resolve()
    assert not data_dir.exists()


def test_new_relative_chroma_path_uses_user_data_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "user-data"
    monkeypatch.setattr("local.data_dir.get_data_dir", lambda: data_dir)

    assert resolve_chroma_path(".chroma") == (data_dir / ".chroma").resolve()


def test_absolute_chroma_path_is_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "user-data"
    monkeypatch.setattr("local.data_dir.get_data_dir", lambda: data_dir)
    absolute = tmp_path / "custom-store"

    assert resolve_chroma_path(absolute) == absolute


def test_relative_chroma_path_finds_repository_root_legacy_database(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    fake_module = repo_root / "src" / "local" / "data_dir.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.touch()
    legacy = repo_root / ".chroma"
    legacy.mkdir()
    (legacy / "chroma.sqlite3").touch()
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    monkeypatch.setattr("local.data_dir.__file__", str(fake_module))
    monkeypatch.setattr("local.data_dir.get_data_dir", lambda: tmp_path / "user-data")

    assert resolve_chroma_path(".chroma") == legacy.resolve()


def test_empty_cwd_chroma_directory_is_ignored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".chroma").mkdir()
    data_dir = tmp_path / "user-data"
    monkeypatch.setattr("local.data_dir.get_data_dir", lambda: data_dir)

    assert resolve_chroma_path(".chroma") == (data_dir / ".chroma").resolve()
