"""Regression tests for settings API config persistence."""

from local.config_loader import ConfigManager
from local.api import settings_api


def test_partial_update_uses_data_dir_and_preserves_existing_values(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))
    monkeypatch.setattr("local.config_loader._repo_root", lambda: tmp_path / "no-repo")
    ConfigManager.invalidate()

    # Start with a user override, then send the partial payload used by the UI.
    settings_api.write_section("generator", {"model": "gemma4:e4b", "temperature": 0.7})
    settings_api.write_section("generator", {"temperature": 0.2})

    saved = tmp_path / "user-data" / "config" / "generator.yaml"
    assert saved.is_file()
    effective = settings_api.read_section("generator")
    assert effective["model"] == "gemma4:e4b"
    assert effective["temperature"] == 0.2


def test_settings_api_writes_utf8(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))
    monkeypatch.setattr("local.config_loader._repo_root", lambda: tmp_path / "no-repo")
    ConfigManager.invalidate()

    settings_api.write_section("generator", {"system_prompt": "Привет, мир"})
    ConfigManager.invalidate("generator")

    assert settings_api.read_section("generator")["system_prompt"] == "Привет, мир"


def test_settings_api_rejects_unknown_section():
    import pytest

    with pytest.raises(ValueError):
        settings_api.write_section("../secrets", {"x": 1})
