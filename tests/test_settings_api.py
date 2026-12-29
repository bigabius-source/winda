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
    assert effective["models"]["default"] == "gemma4:e4b"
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



def test_settings_api_deep_merges_nested_partial_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))
    monkeypatch.setattr("local.config_loader._repo_root", lambda: tmp_path / "no-repo")
    monkeypatch.setattr(
        settings_api,
        "get_config",
        lambda _name: {"nested": {"keep": True, "change": 1}},
    )
    ConfigManager.invalidate()

    settings_api.write_section("generator", {"nested": {"change": 2}})

    saved = tmp_path / "user-data" / "config" / "generator.yaml"
    import yaml
    assert yaml.safe_load(saved.read_text(encoding="utf-8")) == {
        "nested": {"keep": True, "change": 2},
    }


def test_settings_api_rejects_invalid_timeout_and_provider():
    import pytest

    with pytest.raises(ValueError, match="timeout"):
        settings_api.write_section("web_search", {"timeout": 0})
    with pytest.raises(ValueError, match="provider"):
        settings_api.write_section("web_search", {"provider": "unknown"})



def test_generator_think_setting_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))
    monkeypatch.setattr("local.config_loader._repo_root", lambda: tmp_path / "no-repo")
    ConfigManager.invalidate()

    settings_api.write_section("generator", {"think": False})

    assert settings_api.read_section("generator")["think"] is False


def test_generator_think_setting_rejects_non_boolean_values():
    import pytest

    with pytest.raises(ValueError, match="think must be a boolean"):
        settings_api.write_section("generator", {"think": "false"})
