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
    assert parsed.addresses == ("93.184.216.34",)



def test_dns_answers_are_pinned_and_not_resolved_again(monkeypatch):
    import socket
    from local.tools.web_fetch_tool import _PinnedNetworkBackend

    calls = []
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda host, *args, **kwargs: (
            calls.append(host)
            or [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        ),
    )
    validated = _validate_url("https://example.com/")
    connected = []

    class FakeBackend:
        def connect_tcp(self, host, port, **kwargs):
            connected.append((host, port))
            return "connected"

        def connect_unix_socket(self, *args, **kwargs):
            raise AssertionError("unix sockets are not used for web_fetch")

        def sleep(self, seconds):
            return None

    backend = _PinnedNetworkBackend({"example.com": validated.addresses})
    backend._backend = FakeBackend()
    assert backend.connect_tcp("example.com", 443) == "connected"
    assert connected == [("93.184.216.34", 443)]
    assert calls == ["example.com"]


def test_rejects_mixed_public_and_private_dns_answers(monkeypatch):
    import socket
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
        ],
    )
    with pytest.raises(ValueError, match="Private, loopback"):
        _validate_url("https://rebind.example/")



def test_httpx_transport_accepts_pinned_network_backend():
    import httpx
    from local.tools.web_fetch_tool import _PinnedNetworkBackend

    transport = httpx.HTTPTransport(trust_env=False)
    pinned = _PinnedNetworkBackend({"example.com": ("93.184.216.34",)})
    transport._pool._network_backend = pinned
    assert transport._pool._network_backend is pinned
    transport.close()



def test_pinned_backend_retries_other_validated_public_addresses():
    import httpcore
    from local.tools.web_fetch_tool import _PinnedNetworkBackend

    attempted = []

    class FakeBackend:
        def connect_tcp(self, host, port, **kwargs):
            attempted.append(host)
            if host == "93.184.216.34":
                raise httpcore.ConnectError("unreachable")
            return "connected"

        def connect_unix_socket(self, *args, **kwargs):
            raise AssertionError("unix sockets are not used")

        def sleep(self, seconds):
            return None

    backend = _PinnedNetworkBackend({
        "example.com": ("93.184.216.34", "1.1.1.1"),
    })
    backend._backend = FakeBackend()
    assert backend.connect_tcp("example.com", 443) == "connected"
    assert attempted == ["93.184.216.34", "1.1.1.1"]



def test_accepts_fqdn_trailing_dot_and_uses_its_pinned_address(monkeypatch):
    import socket
    import httpx
    from local.tools.web_fetch_tool import _PinnedNetworkBackend

    lookups = []
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: (
            lookups.append(host)
            or [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        ),
    )
    validated = _validate_url("https://example.com./")
    connected = []

    class FakeBackend:
        def connect_tcp(self, host, port, **kwargs):
            connected.append((host, port))
            return "connected"

        def connect_unix_socket(self, *args, **kwargs):
            raise AssertionError("unix sockets are not used for web_fetch")

        def sleep(self, seconds):
            return None

    backend = _PinnedNetworkBackend({validated.host: validated.addresses})
    backend._backend = FakeBackend()
    httpx_host = httpx.URL("https://example.com./").raw_host.decode("ascii")

    assert validated.host == "example.com"
    assert httpx_host == "example.com."
    assert backend.connect_tcp(httpx_host, 443) == "connected"
    assert connected == [("93.184.216.34", 443)]
    assert lookups == ["example.com"]


def test_rejects_hostname_with_multiple_trailing_dots(monkeypatch):
    import socket

    def unexpected_dns_lookup(*args, **kwargs):
        raise AssertionError("invalid hostname should be rejected before DNS")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_dns_lookup)
    with pytest.raises(ValueError, match="multiple trailing|trailing root dot"):
        _validate_url("https://example.com../")
