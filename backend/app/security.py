"""Authentication support utilities and in-process per-user request limiting."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException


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
            if len(events) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - events[0])))
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please retry shortly.",
                    headers={"Retry-After": str(retry_after)},
                )
            events.append(now)
