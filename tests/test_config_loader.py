"""Tests for layered configuration defaults and legacy-profile migrations."""

from __future__ import annotations

import yaml
import pytest
from pathlib import Path

from local.config_loader import ConfigManager


@pytest.fixture(autouse=True)
def _clear_config_cache():
    ConfigManager.invalidate()
    yield
    ConfigManager.invalidate()


def _write_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


def test_packaged_generator_defaults_match_repository_config():
    root = Path(__file__).resolve().parents[1]
    repo_config = yaml.safe_load((root / "config" / "generator.yaml").read_text(encoding="utf-8"))
    packaged_defaults = yaml.safe_load(
        (root / "src" / "local" / "defaults" / "generator.yaml").read_text(encoding="utf-8")
    )

    assert packaged_defaults == repo_config


def test_load_deep_merges_defaults_repository_and_user_config(tmp_path, monkeypatch):
    user = _write_yaml(tmp_path / "user.yaml", {"name": "custom", "nested": {"user": True}})
    repo = _write_yaml(tmp_path / "repo.yaml", {"nested": {"repo": True}, "repo_only": 1})
    defaults = _write_yaml(tmp_path / "defaults.yaml", {
        "schema": {"type": "function"},
        "nested": {"default": True, "repo": False},
        "default_only": 2,
    })
    monkeypatch.setattr(
        "local.config_loader._config_search_paths",
        lambda _name: [user, repo, defaults],
    )
    ConfigManager.invalidate("layered_test")

    config = ConfigManager.load("layered_test")

    assert config["name"] == "custom"
    assert config["schema"] == {"type": "function"}
    assert config["default_only"] == 2
    assert config["repo_only"] == 1
    assert config["nested"] == {"default": True, "repo": True, "user": True}


def test_load_migrates_stale_critic_defaults_without_rewriting_user_file(tmp_path, monkeypatch):
    user = _write_yaml(tmp_path / "critic-user.yaml", {
        "model": "prometheus-7b:latest",
        "num_ctx": 32000,
        "grade_timeout": 30,
        "temperature": 0.2,
    })
    defaults = _write_yaml(tmp_path / "critic-defaults.yaml", {
        "model": "gemma4:e4b",
        "num_ctx": 8192,
        "grade_timeout": 120,
        "style_rubric": "style rubric",
    })
    original = user.read_text(encoding="utf-8")
    monkeypatch.setattr(
        "local.config_loader._config_search_paths",
        lambda _name: [user, tmp_path / "missing.yaml", defaults],
    )
    ConfigManager.invalidate("critic")

    config = ConfigManager.load("critic")

    assert config["model"] == "gemma4:e4b"
    assert config["num_ctx"] == 8192
    assert config["grade_timeout"] == 120
    assert config["temperature"] == 0.2
    assert config["style_rubric"] == "style rubric"
    assert user.read_text(encoding="utf-8") == original


def test_load_migrates_legacy_generator_context_and_prefill(tmp_path, monkeypatch):
    user = _write_yaml(tmp_path / "generator-user.yaml", {
        "num_ctx": 131072,
        "post_tool_think_prefill": "<|channel>thought\n",
        "temperature": 0.4,
    })
    defaults = _write_yaml(tmp_path / "generator-defaults.yaml", {"num_ctx": 16384})
    monkeypatch.setattr(
        "local.config_loader._config_search_paths",
        lambda _name: [user, tmp_path / "missing.yaml", defaults],
    )
    ConfigManager.invalidate("generator")

    config = ConfigManager.load("generator")

    assert config["num_ctx"] == 16384
    assert "post_tool_think_prefill" not in config
    assert config["temperature"] == 0.4



def test_malformed_user_yaml_falls_back_to_valid_defaults(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    user.write_text("broken: [yaml", encoding="utf-8")
    defaults = _write_yaml(tmp_path / "defaults.yaml", {"timeout": 30, "model": "fallback"})
    monkeypatch.setattr(
        "local.config_loader._config_search_paths",
        lambda _name: [user, tmp_path / "missing.yaml", defaults],
    )
    ConfigManager.invalidate("broken_config")

    assert ConfigManager.load("broken_config") == {"timeout": 30, "model": "fallback"}


def test_config_save_uses_atomic_replace_and_leaves_no_temp_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL2_DATA_DIR", str(tmp_path / "user-data"))
    config = {"model": "gemma4:e4b", "nested": {"enabled": True}}

    ConfigManager.save("atomic_test", config)

    config_dir = tmp_path / "user-data" / "config"
    saved = config_dir / "atomic_test.yaml"
    assert yaml.safe_load(saved.read_text(encoding="utf-8")) == config
    assert list(config_dir.glob(".atomic_test.*.tmp")) == []



def test_legacy_generator_model_migrates_into_default_model_role(tmp_path, monkeypatch):
    user = _write_yaml(tmp_path / "generator-user.yaml", {"model": "legacy-model"})
    defaults = _write_yaml(tmp_path / "generator-defaults.yaml", {
        "models": {"default": "packaged-default", "quality": "quality-model"},
    })
    monkeypatch.setattr(
        "local.config_loader._config_search_paths",
        lambda _name: [user, tmp_path / "missing.yaml", defaults],
    )
    ConfigManager.invalidate("generator")

    config = ConfigManager.load("generator")

    assert config["models"]["default"] == "legacy-model"
    assert config["models"]["quality"] == "quality-model"


def test_packaged_persona_defaults_match_repository_config():
    root = Path(__file__).resolve().parents[1]
    repo_config = yaml.safe_load((root / "config" / "persona.yaml").read_text(encoding="utf-8"))
    packaged_defaults = yaml.safe_load(
        (root / "src" / "local" / "defaults" / "persona.yaml").read_text(encoding="utf-8")
    )

    assert packaged_defaults == repo_config


def test_packaged_remember_this_defaults_match_repository_config():
    root = Path(__file__).resolve().parents[1]
    repo_config = yaml.safe_load((root / "config" / "remember_this.yaml").read_text(encoding="utf-8"))
    packaged_defaults = yaml.safe_load(
        (root / "src" / "local" / "defaults" / "remember_this.yaml").read_text(encoding="utf-8")
    )

    assert packaged_defaults == repo_config
