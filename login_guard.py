"""Limits guesses at the six-digit access codes (main login and CPD portfolio)."""
import hmac
import threading
import time

from flask import request

WINDOW_SECONDS = 15 * 60


def client_ip() -> str:
    # nginx runs in the same container, so remote_addr is always 127.0.0.1 in production.
    # Render's edge (Cloudflare) sets CF-Connecting-IP itself and overwrites any sent by the visitor.
    return (request.headers.get("CF-Connecting-IP") or request.remote_addr or "unknown").strip()[:64]


def codes_match(given, expected: str) -> bool:
    # Compare bytes: hmac.compare_digest raises on non-ASCII strings.
    return hmac.compare_digest(str(given).encode("utf-8"), expected.encode("utf-8"))


class AttemptLimiter:
    """Counts failures per address, plus an overall cap against guessing from many addresses."""

    def __init__(self, per_ip: int = 6, overall: int = 50):
        self.per_ip = per_ip
        self.overall = overall
        self._failures = []  # (time, ip), oldest first
        self._lock = threading.Lock()

    def _recent(self):
        cutoff = time.time() - WINDOW_SECONDS
        self._failures = [f for f in self._failures if f[0] > cutoff]
        return self._failures

    def blocked(self, ip: str) -> bool:
        with self._lock:
            recent = self._recent()
            return len(recent) >= self.overall or sum(1 for f in recent if f[1] == ip) >= self.per_ip

    def record_failure(self, ip: str):
        with self._lock:
            self._recent().append((time.time(), ip))

    def reset(self, ip: str):
        with self._lock:
            self._failures = [f for f in self._failures if f[1] != ip]
