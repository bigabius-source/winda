"""WebFetchTool — executes web_fetch tool calls from GeneratorAgent."""
from __future__ import annotations

import ipaddress
import logging
import socket
import time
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
        import httpx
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
            _validate_url(current_url)
            with httpx.stream(
                "GET",
                current_url,
                timeout=remaining_timeout,
                headers={"User-Agent": _USER_AGENT},
                follow_redirects=False,
                trust_env=False,
            ) as response:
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

                collected = bytearray()
                for chunk in response.iter_bytes():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Web fetch exceeded overall timeout of {self._timeout}s.")
                    remaining = max_body_bytes - len(collected)
                    if len(chunk) > remaining:
                        collected.extend(chunk[:remaining])
                        truncated = True
                        break
                    collected.extend(chunk)
                body = bytes(collected)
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
