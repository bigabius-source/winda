"""Security defaults for the local message bus bind addresses."""

import importlib

import local.transport.bus_config as bus_config


def test_proxy_binds_to_loopback_by_default(monkeypatch):
    monkeypatch.delenv("LOCAL2_PROXY_BIND_HOST", raising=False)
    try:
        importlib.reload(bus_config)
        assert bus_config.PROXY_FRONTEND_BIND_ADDR.startswith("tcp://127.0.0.1:")
        assert bus_config.PROXY_BACKEND_BIND_ADDR.startswith("tcp://127.0.0.1:")
    finally:
        monkeypatch.delenv("LOCAL2_PROXY_BIND_HOST", raising=False)
        importlib.reload(bus_config)


def test_proxy_can_be_explicitly_exposed_to_lan(monkeypatch):
    monkeypatch.setenv("LOCAL2_PROXY_BIND_HOST", "0.0.0.0")
    try:
        importlib.reload(bus_config)
        assert bus_config.PROXY_FRONTEND_BIND_ADDR.startswith("tcp://0.0.0.0:")
        assert bus_config.PROXY_BACKEND_BIND_ADDR.startswith("tcp://0.0.0.0:")
    finally:
        monkeypatch.delenv("LOCAL2_PROXY_BIND_HOST", raising=False)
        importlib.reload(bus_config)
