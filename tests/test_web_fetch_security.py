"""Security regression tests for web_fetch URL validation and redirects."""
import pytest

from local.tools.web_fetch_tool import _validate_url


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://example.com/file",
    "http://localhost/",
    "http://127.0.0.1/",
    "http://10.0.0.1/",
    "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/",
    "http://user:pass@example.com/",
    "http://example.com:8080/",
])
def test_rejects_unsafe_urls(url):
    with pytest.raises(ValueError, match="Unsafe URL"):
        _validate_url(url)


def test_accepts_public_https_hostname(monkeypatch):
    import socket
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    parsed = _validate_url("https://example.com/path")
    assert parsed.hostname == "example.com"
