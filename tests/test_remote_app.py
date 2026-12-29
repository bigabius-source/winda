"""Tests for the lightweight Windows LAN bridge."""
import json

import pytest
from fastapi import HTTPException

from local import remote_app


def test_pin_is_created_and_reused(tmp_path, monkeypatch):
    access_file = tmp_path / "remote_access.json"
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_app, "ACCESS_FILE", access_file)

    pin = remote_app._load_or_create_pin()
    assert len(pin) == 8
    assert pin.isdigit()
    assert json.loads(access_file.read_text(encoding="utf-8"))["pin"] == pin
    assert remote_app._load_or_create_pin() == pin


def test_invalid_pin_file_is_replaced(tmp_path, monkeypatch):
    access_file = tmp_path / "remote_access.json"
    access_file.write_text('{"pin":"bad"}', encoding="utf-8")
    monkeypatch.setattr(remote_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(remote_app, "ACCESS_FILE", access_file)

    pin = remote_app._load_or_create_pin()
    assert len(pin) == 8 and pin.isdigit()
    assert json.loads(access_file.read_text(encoding="utf-8"))["pin"] == pin


def test_authorization_rejects_missing_or_wrong_pin(monkeypatch):
    monkeypatch.setattr(remote_app, "PIN", "12345678")
    with pytest.raises(HTTPException) as missing:
        remote_app._authorize(None)
    assert missing.value.status_code == 401
    with pytest.raises(HTTPException) as wrong:
        remote_app._authorize("87654321")
    assert wrong.value.status_code == 401


def test_authorization_accepts_pin(monkeypatch):
    monkeypatch.setattr(remote_app, "PIN", "12345678")
    remote_app._authorize("12345678")


def test_chat_request_rejects_empty_prompt():
    with pytest.raises(Exception):
        remote_app.ChatRequest(prompt="")


def test_default_browser_connection_uses_existing_chrome_profile():
    assert remote_app.DEFAULT_CDP_URL == "remote-debugging://chrome"
