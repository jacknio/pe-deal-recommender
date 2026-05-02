"""Shared HTTP wrapper with retry/backoff. Respects Retry-After.

Uses stdlib urllib under the hood (HTTP/1.1) because some publishers
(pension sites, FRED) reject or hang on urllib3's default HTTP/2
attempts. Exposes a requests-style Response facade so existing call
sites that touch `.text`, `.content`, `.status_code`, `.json()`, and
`.headers` keep working unchanged.

Usage:
    from backend.data_pipeline.http import get
    r = get(url)
"""
from __future__ import annotations

import http.client
import json as _json
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# Two UAs — browser-style first for publisher sites that reject
# "suspicious" academic user agents, with the courtesy academic UA kept
# as metadata so SEC/FRED can match our identity if they care.
_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0.0.0 Safari/537.36"
)
_ACADEMIC_UA = (
    "PE-RecSys/1.0 (academic research; "
    "contact: gursimransingh4242@gmail.com)"
)

_DEFAULT_HEADERS = {
    "User-Agent": _BROWSER_UA,
    "X-Contact": _ACADEMIC_UA,
    "Accept": "text/html,application/xhtml+xml,application/pdf,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class _Response:
    """requests.Response-like facade over urllib's HTTPResponse.

    Only exposes the attributes used by our scrapers.
    """

    def __init__(self, status_code: int, content: bytes, headers: dict[str, str], url: str):
        self.status_code = status_code
        self.content = content
        self.headers = headers
        self.url = url

    @property
    def text(self) -> str:
        # Try UTF-8 first, fall back to latin-1 on decode error.
        try:
            return self.content.decode("utf-8")
        except UnicodeDecodeError:
            return self.content.decode("latin-1", errors="replace")

    def json(self) -> Any:
        return _json.loads(self.text)

    def raise_for_status(self) -> None:
        if 400 <= self.status_code < 600:
            raise HTTPError(
                f"{self.status_code} HTTP Error for url: {self.url}",
                status_code=self.status_code,
                url=self.url,
            )


class HTTPError(Exception):
    """Non-2xx HTTP response. Carries status_code + url like requests' HTTPError."""

    def __init__(self, msg: str, status_code: int, url: str):
        super().__init__(msg)
        self.status_code = status_code
        self.url = url


class ConnectionError(Exception):
    """Low-level network failure (DNS, timeout, reset)."""


def _do_fetch(url: str, headers: dict[str, str] | None, timeout: float) -> _Response:
    merged_headers = dict(_DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)
    req = urllib.request.Request(url, headers=merged_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return _Response(
                status_code=resp.status,
                content=body,
                headers=dict(resp.headers.items()),
                url=url,
            )
    except urllib.error.HTTPError as e:
        body = b""
        try:
            body = e.read() or b""
        except Exception:
            pass
        return _Response(
            status_code=e.code,
            content=body,
            headers=dict(e.headers.items()) if e.headers else {},
            url=url,
        )
    except urllib.error.URLError as e:
        raise ConnectionError(str(e)) from e
    except (http.client.RemoteDisconnected, http.client.BadStatusLine,
            ConnectionResetError, socket.timeout, TimeoutError) as e:
        raise ConnectionError(str(e)) from e


@retry(
    retry=retry_if_exception_type(ConnectionError),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    reraise=True,
)
def get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    referer: str | None = None,
    timeout: float = 30.0,
) -> _Response:
    """GET with retries on connection errors. Honors Retry-After on 429/503.

    Args:
        url: The URL to fetch.
        headers: Optional extra headers merged on top of defaults.
        referer: Optional Referer header value. Some publisher sites (OSC,
            SBA) enforce same-domain referer checks — pass the landing page
            URL to satisfy them.
        timeout: Per-request timeout in seconds.
    """
    merged: dict[str, str] = dict(headers) if headers else {}
    if referer:
        merged["Referer"] = referer
    effective_headers = merged if merged else None
    r = _do_fetch(url, effective_headers, timeout)
    if r.status_code in (429, 503):
        delay_raw = r.headers.get("Retry-After", "5")
        try:
            delay = int(delay_raw)
        except (TypeError, ValueError):
            delay = 5
        time.sleep(min(delay, 30))
        r = _do_fetch(url, effective_headers, timeout)
    r.raise_for_status()
    return r


__all__ = ["get", "HTTPError", "ConnectionError"]
