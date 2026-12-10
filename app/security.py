"""Bearer authentication, SSRF guard and signing of artifact links."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import socket
import time
from collections import defaultdict, deque
from threading import Lock
from urllib.parse import parse_qs, urlparse

from fastapi import Request

from .config import settings
from .errors import bad_request, unauthorized

_DEMO_SCHEME = "demo://"


def require_api_key(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise unauthorized()
    token = token.strip()
    if not any(hmac.compare_digest(token, key) for key in settings.api_keys):
        raise unauthorized("Access key is not valid")
    return token[:8]


async def validate_source(url: str) -> None:
    """Reject unsupported schemes, embedded credentials and SSRF targets."""
    if url.startswith(_DEMO_SCHEME):
        if not settings.demo_mode:
            raise bad_request("demo:// links are available in demo mode only")
        return

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise bad_request("Photo url must be http(s) or demo://")
    if parsed.scheme == "http" and not settings.allow_http:
        raise bad_request("Only https links are accepted")
    if parsed.username or parsed.password:
        raise bad_request("Photo url must not contain credentials")
    host = parsed.hostname
    if not host:
        raise bad_request("Photo url has no host")
    if settings.allow_private_hosts:
        return

    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    def _resolve() -> list[str]:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        return [info[4][0] for info in infos]

    try:
        addresses = await asyncio.to_thread(_resolve)
    except OSError as exc:
        raise bad_request(f"Cannot resolve photo host: {exc}") from exc

    for raw in addresses:
        ip = ipaddress.ip_address(raw)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise bad_request("Photo host resolves to a private network address")


class RateLimiter:
    """Simple in-memory sliding window limiter per API key."""

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self._limit = limit
        self._window = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def sign_artifact(relative_path: str, ttl_s: int | None = None) -> str:
    ttl = settings.artifact_ttl_s if ttl_s is None else ttl_s
    expires = int(time.time()) + ttl
    message = f"{relative_path}:{expires}".encode()
    signature = hmac.new(
        settings.secret_key.encode(), message, hashlib.sha256
    ).hexdigest()[:32]
    return f"?exp={expires}&sig={signature}"


def verify_artifact(relative_path: str, query: str) -> bool:
    params = parse_qs(query)
    try:
        expires = int(params.get("exp", ["0"])[0])
        signature = params.get("sig", [""])[0]
    except (TypeError, ValueError):
        return False
    if expires < int(time.time()):
        return False
    message = f"{relative_path}:{expires}".encode()
    expected = hmac.new(
        settings.secret_key.encode(), message, hashlib.sha256
    ).hexdigest()[:32]
    return hmac.compare_digest(signature, expected)
