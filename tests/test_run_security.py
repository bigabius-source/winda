"""Tests for safe local web-server bind defaults."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from local.run import _start_web


def test_web_server_binds_to_loopback_by_default(monkeypatch):
    uvicorn = MagicMock()
    app = object()
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    monkeypatch.setitem(sys.modules, "local.api.gateway", SimpleNamespace(app=app))

    _start_web(8123)

    uvicorn.run.assert_called_once_with(
        app, host="127.0.0.1", port=8123, log_level="warning"
    )


def test_web_server_can_bind_lan_when_explicitly_requested(monkeypatch):
    uvicorn = MagicMock()
    app = object()
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    monkeypatch.setitem(sys.modules, "local.api.gateway", SimpleNamespace(app=app))

    _start_web(8123, host="0.0.0.0")

    uvicorn.run.assert_called_once_with(
        app, host="0.0.0.0", port=8123, log_level="warning"
    )
