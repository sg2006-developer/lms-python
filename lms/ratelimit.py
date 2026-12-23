"""Minimal in-process sliding-window rate limiter.

Good enough for the single-process deployment this app uses (one gunicorn
worker, many threads). For multiple processes, swap for Flask-Limiter + Redis.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from functools import wraps
from threading import Lock

from flask import current_app, jsonify, request, session


class RateLimiter:
    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str, limit: int, window: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def rate_limited(config_key: str, scope: str):
    """Limit a route to N calls/minute per user (or per IP when logged out)."""

    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            who = session.get("user_id") or request.headers.get("X-Forwarded-For", request.remote_addr)
            if not limiter.allow(f"{scope}:{who}", current_app.config[config_key]):
                return jsonify({"message": "Too many requests, slow down", "error": "rate_limited"}), 429
            return fn(*args, **kwargs)

        return wrapper

    return deco
