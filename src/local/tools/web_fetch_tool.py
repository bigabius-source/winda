"""WebFetchTool — executes web_fetch tool calls from GeneratorAgent."""
from __future__ import annotations

import ipaddress
import logging
import socket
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


def _validate_url(url: str):
    """Validate a public HTTP(S) destination to prevent SSRF and redirect abuse."""
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError("Only http:// and https:// URLs are allowed.")
        if not parsed.hostname or parsed.username is not None or parsed.password is not None:
            raise ValueError("URL must contain a public hostname and no embedded credentials.")
        if parsed.port not in (None, 80, 443):
            raise ValueError("Only standard HTTP/HTTPS ports are allowed.")

        host = parsed.hostname.rstrip(".").lower()
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("Local and internal network addresses are not allowed.")

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            try:
                records = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                             type=socket.SOCK_STREAM)
            except OSError as exc:
                raise ValueError(f"Could not resolve hostname: {host}") from exc
            addresses = [ipaddress.ip_address(record[4][0]) for record in records]

        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError("Private, loopback, link-local, and reserved IP addresses are not allowed.")
        return parsed
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Unsafe URL: {exc}") from exc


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
        args: dict = envelope.payload.get("args", {})
        url: str = args.get("url", "")
        correlation_id = envelope.correlation_id

        self._publish_activity("request", {"url": url}, correlation_id)
        try:
            result = self._fetch(url)
            result = "[BEGIN UNTRUSTED WEB PAGE DATA]\n" + result + "\n[END UNTRUSTED WEB PAGE DATA]"
        except Exception as exc:
            logger.error("WebFetchTool: fetch failed for %r: %s", url, exc)
            result = f"[web_fetch error: {exc}]"
        self._publish_activity("result", {"result": result[:200]}, correlation_id)
        self._publish_result(result, correlation_id)

    def _fetch(self, url: str) -> str:
        import httpx
        from bs4 import BeautifulSoup

        current_url = url.strip()
        response = None
        for redirect_count in range(_MAX_REDIRECTS + 1):
            _validate_url(current_url)
            response = httpx.get(
                current_url,
                timeout=self._timeout,
                headers={"User-Agent": _USER_AGENT},
                follow_redirects=False,
                trust_env=False,
            )
            if response.status_code not in (301, 302, 303, 307, 308):
                response.raise_for_status()
                break
            location = response.headers.get("location")
            if not location:
                response.raise_for_status()
                break
            if redirect_count >= _MAX_REDIRECTS:
                raise ValueError(f"Too many redirects (maximum {_MAX_REDIRECTS}).")
            current_url = urljoin(current_url, location)
        else:
            raise ValueError(f"Too many redirects (maximum {_MAX_REDIRECTS}).")

        if response is None:
            raise RuntimeError("No HTTP response received.")
        content_type = response.headers.get("content-type", "").lower()
        if content_type and not any(kind in content_type for kind in ("text/html", "text/plain", "application/xhtml")):
            return f"Unsupported content type: {content_type}"

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        content = "\n".join(line for line in text.splitlines() if line.strip())
        if len(content) > self._max_chars:
            content = content[:self._max_chars] + f"\n[truncated at {self._max_chars} chars]"
        return content
