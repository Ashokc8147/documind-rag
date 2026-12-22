"""Authentication support utilities and in-process per-user request limiting."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import HTTPException


def create_guest_token(signing_key: str, lifetime_seconds: int) -> tuple[str, str]:
    if len(signing_key.encode("utf-8")) < 32 or lifetime_seconds < 1:
        raise ValueError("Guest sessions require a 32-character signing key and positive lifetime.")
    owner_id = uuid.uuid4().hex
    payload = json.dumps(
        {"sub": owner_id, "exp": int(time.time()) + lifetime_seconds},
        separators=(",", ":"),
    ).encode("utf-8")
    encoded_payload = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    signature = hmac.new(
        signing_key.encode("utf-8"), encoded_payload.encode("ascii"), hashlib.sha256
    ).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).rstrip(b"=").decode("ascii")
    return f"guest.{encoded_payload}.{encoded_signature}", owner_id


def verify_guest_token(token: str, signing_key: str) -> str | None:
    if len(signing_key.encode("utf-8")) < 32:
        return None
    try:
        prefix, encoded_payload, encoded_signature = token.split(".", 2)
        if prefix != "guest":
            return None
        signature = base64.urlsafe_b64decode(
            encoded_signature + "=" * (-len(encoded_signature) % 4)
        )
        expected = hmac.new(
            signing_key.encode("utf-8"), encoded_payload.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(signature, expected):
            return None
        payload = base64.urlsafe_b64decode(encoded_payload + "=" * (-len(encoded_payload) % 4))
        claims = json.loads(payload)
    except (binascii.Error, ValueError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(claims, dict):
        return None
    owner_id = claims.get("sub")
    expires_at = claims.get("exp")
    if (
        not isinstance(owner_id, str)
        or not isinstance(expires_at, int)
        or isinstance(expires_at, bool)
        or expires_at <= int(time.time())
    ):
        return None
    try:
        if uuid.UUID(owner_id).hex != owner_id:
            return None
    except ValueError:
        return None
    return owner_id


class UserRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("Rate limit and window must be positive.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, user_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            events = self._events[user_id]
            while events and now - events[0] >= self.window_seconds:
                events.popleft()
            if not events and len(self._events) > 1024:
                self._events = defaultdict(
                    deque,
                    {
                        key: timestamps
                        for key, timestamps in self._events.items()
                        if timestamps and now - timestamps[-1] < self.window_seconds
                    },
                )
                events = self._events[user_id]
            if len(events) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - events[0])))
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please retry shortly.",
                    headers={"Retry-After": str(retry_after)},
                )
            events.append(now)
