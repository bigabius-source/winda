"""WebFetchTool — executes web_fetch tool calls from GeneratorAgent."""
from __future__ import annotations

import ipaddress
import logging
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

from local.config_loader import get_config
from local.protocol.envelope import MessageEnvelope
from local.protocol.subjects import (
    TOOL_ACTIVITY_WEB_FETCH,
    TOOL_CALL_WEB_FETCH,
    TOOL_RESULT_WEB_FETCH,
)
from local.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

CONFIG_NAME = "web_fetch"

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_MAX_REDIRECTS = 5


@dataclass(frozen=True)
class _ValidatedURL:
    parsed: object
    host: str
    addresses: tuple[str, ...]

    def __getattr__(self, name: str):
        return getattr(self.parsed, name)


def _validate_url(url: str) -> _ValidatedURL:
    """Validate a public HTTP(S) destination and retain the exact DNS answers."""
    try:
        parsed = urlsplit(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError("Only http:// and https:// URLs are allowed.")
        if not parsed.hostname or parsed.username is not None or parsed.password is not None:
            raise ValueError("URL must contain a public hostname and no embedded credentials.")
        if parsed.port not in (None, 80, 443):
            raise ValueError("Only standard HTTP/HTTPS ports are allowed.")

        host = parsed.hostname.lower()
        if host.endswith("."):
            host = host[:-1]
        if not host or host.endswith("."):
            raise ValueError("Hostname must contain at most one trailing root dot.")
        host = host.encode("idna").decode("ascii")
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("Local and internal network addresses are not allowed.")

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            try:
                records = socket.getaddrinfo(
                    host,
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                    type=socket.SOCK_STREAM,
                )
            except OSError as exc:
                raise ValueError(f"Could not resolve hostname: {host}") from exc
            addresses = list(dict.fromkeys(
                ipaddress.ip_address(record[4][0]) for record in records
            ))

        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError("Private, loopback, link-local, and reserved IP addresses are not allowed.")
        return _ValidatedURL(parsed, host, tuple(str(address) for address in addresses))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Unsafe URL: {exc}") from exc


class _PinnedNetworkBackend:
    """Connect only to the public IPs validated for this request's hostname."""

    def __init__(self, pinned: dict[str, tuple[str, ...]]) -> None:
        import httpcore
        self._backend = httpcore.SyncBackend()
        self._connect_errors = (OSError, httpcore.ConnectError, httpcore.ConnectTimeout)
        self._pinned = {host.lower(): addresses for host, addresses in pinned.items()}

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        normalized_host = str(host).lower()
        if normalized_host.endswith("."):
            normalized_host = normalized_host[:-1]
        addresses = self._pinned.get(normalized_host)
        if not addresses:
            raise OSError(f"No validated address was pinned for hostname {host!r}.")
        last_error = None
        deadline = time.monotonic() + timeout if timeout is not None else None
        for address in addresses:
            remaining = (
                max(0.0, deadline - time.monotonic())
                if deadline is not None else None
            )
            if remaining is not None and remaining <= 0:
                break
            try:
                return self._backend.connect_tcp(
                    address, port, timeout=remaining,
                    local_address=local_address, socket_options=socket_options,
                )
            except self._connect_errors as exc:
                last_error = exc
        raise last_error or OSError(f"Could not connect to validated addresses for {host!r}.")

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return self._backend.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    def sleep(self, seconds):
        return self._backend.sleep(seconds)


@contextmanager
def _stream(url: str, validated: _ValidatedURL, remaining_timeout: float):
    """Stream through a transport pinned to the DNS answers checked above.

    The original hostname remains in the URL, preserving Host and TLS SNI while
    the socket connects directly to a previously validated public IP.
    """
    import httpx

    transport = httpx.HTTPTransport(trust_env=False)
    transport._pool._network_backend = _PinnedNetworkBackend({
        validated.host: validated.addresses,
    })
    read_timeout = min(remaining_timeout, 2.0)
    timeout = httpx.Timeout(
        connect=remaining_timeout,
        read=read_timeout,
        write=remaining_timeout,
        pool=remaining_timeout,
    )
    with httpx.Client(transport=transport, trust_env=False) as client:
        with client.stream(
            "GET",
            url,
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"},
            follow_redirects=False,
        ) as response:
            yield response


def _read_bounded_body(response, max_bytes: int, deadline: float, timeout: float) -> tuple[bytes, bool]:
    """Read a response without allowing decompression to exceed the body budget.

    HTTPX's iter_bytes() transparently decompresses a decoder chunk before
    yielding it. A small compressed chunk can therefore allocate a very large
    byte string before the caller can enforce its limit. iter_raw() keeps the
    input compressed; zlib's max_length bounds each decompression operation to
    the remaining budget plus one detection byte.
    """
    import zlib

    content_encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if content_encoding in ("", "identity"):
        decompressor = None
    elif content_encoding == "gzip":
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif content_encoding == "deflate":
        decompressor = zlib.decompressobj(zlib.MAX_WBITS)
    else:
        raise ValueError(
            f"Unsupported HTTP content encoding: {content_encoding}. "
            "The server must support identity, gzip, or deflate."
        )

    collected = bytearray()
    for raw_chunk in response.iter_raw():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Web fetch exceeded overall timeout of {timeout}s.")
        if not raw_chunk:
            continue
        remaining = max_bytes - len(collected)
        decoded = (
            raw_chunk if decompressor is None
            else decompressor.decompress(raw_chunk, remaining + 1)
        )
        if len(decoded) > remaining:
            collected.extend(decoded[:remaining])
            return bytes(collected), True
        collected.extend(decoded)
        if decompressor is not None and decompressor.unconsumed_tail:
            return bytes(collected), True

    if decompressor is not None and not decompressor.eof:
        raise ValueError("The compressed HTTP response ended before the stream was complete.")
    return bytes(collected), False


class WebFetchTool(BaseTool):
    TOOL_NAME = "web_fetch"
    ACTIVITY_SUBJECT = TOOL_ACTIVITY_WEB_FETCH
    RESULT_SUBJECT = TOOL_RESULT_WEB_FETCH
    CONFIG_NAME = CONFIG_NAME

    def __init__(self) -> None:
        cfg = get_config(CONFIG_NAME)
        self._max_chars: int = cfg["max_chars"]
        self._timeout: float = cfg["timeout"]
        super().__init__(TOOL_CALL_WEB_FETCH)
        logger.info("web_fetch_tool: max_chars=%s  timeout=%s", self._max_chars, self._timeout)

    def _handle_request(self, envelope: MessageEnvelope) -> None:
        cfg = get_config(CONFIG_NAME) or {}
        self._max_chars = int(cfg.get("max_chars", self._max_chars))
        self._timeout = float(cfg.get("timeout", self._timeout))
        args: dict = envelope.payload.get("args", {})
        url: str = args.get("url", "")
        correlation_id = envelope.correlation_id

        self._publish_activity("request", {"url": url}, correlation_id)
        try:
            result = self._fetch(url)
            result = "[BEGIN UNTRUSTED WEB PAGE DATA]\n" + result + "\n[END UNTRUSTED WEB PAGE DATA]"
        except Exception as exc:
            logger.error("WebFetchTool: fetch failed for %r: %s", url, exc)
            result = f"[error: web_fetch failed: {exc}]"
        self._publish_activity("result", {"result": result[:200]}, correlation_id)
        self._publish_result(result, correlation_id)

    def _fetch(self, url: str) -> str:
        from bs4 import BeautifulSoup

        current_url = url.strip()
        deadline = time.monotonic() + self._timeout
        body = b""
        truncated = False
        content_type = ""
        encoding = "utf-8"
        # Bound decompressed response bytes as well as final characters. UTF-8
        # needs at most four bytes per code point; the small margin allows a
        # final multibyte character to be decoded safely with replacement.
        max_body_bytes = max(4, self._max_chars * 4 + 4)

        for redirect_count in range(_MAX_REDIRECTS + 1):
            remaining_timeout = deadline - time.monotonic()
            if remaining_timeout <= 0:
                raise TimeoutError(f"Web fetch exceeded overall timeout of {self._timeout}s.")
            validated = _validate_url(current_url)
            with _stream(current_url, validated, remaining_timeout) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if location:
                        if redirect_count >= _MAX_REDIRECTS:
                            raise ValueError(f"Too many redirects (maximum {_MAX_REDIRECTS}).")
                        current_url = urljoin(current_url, location)
                        continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                encoding = response.encoding or "utf-8"
                if content_type and not any(
                    kind in content_type
                    for kind in ("text/html", "text/plain", "application/xhtml")
                ):
                    return f"Unsupported content type: {content_type}"

                body, body_truncated = _read_bounded_body(
                    response, max_body_bytes, deadline, self._timeout
                )
                truncated = truncated or body_truncated
                break
        else:
            raise ValueError(f"Too many redirects (maximum {_MAX_REDIRECTS}).")

        try:
            page_text = body.decode(encoding, errors="replace")
        except LookupError:
            page_text = body.decode("utf-8", errors="replace")

        soup = BeautifulSoup(page_text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        content = "\n".join(line for line in text.splitlines() if line.strip())
        if len(content) > self._max_chars:
            content = content[:self._max_chars]
            truncated = True
        if truncated:
            content += f"\n[truncated at {self._max_chars} chars]"
        return content
