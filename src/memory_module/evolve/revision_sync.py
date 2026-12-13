"""One-shot, metadata-only C-13 revision hints. No file access or model calls."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .skillgen import NAME_RE

KEY = "active_skill_revisions"
MAX_SIZE = 4096
MAX_ROWS = 64


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, int]:
    if len(pairs) > MAX_ROWS:
        raise ValueError("too many revisions")
    result = {}
    for name, revision in pairs:
        if (not NAME_RE.fullmatch(name) or name in result or type(revision) is not int
                or not 0 <= revision < 2**63):
            raise ValueError("invalid active revision")
        result[name] = revision
    return result


class CloseRevisions:
    """Bind an authorized control message to one close handler on one link."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._pending = None
        self._epoch = 0
        self._revision = 0
        self._current = ContextVar("close_revisions", default=None)

    def clear(self, *, disconnected=False):
        self._pending = None
        self._epoch += 1
        if disconnected:
            self._revision = 0

    def receive(self, revision: int, raw: Any) -> bool:
        self._pending = None
        if type(revision) is not int or revision <= self._revision:
            return False
        self._revision = revision
        if not isinstance(raw, str) or not raw.isascii() or len(raw) > MAX_SIZE:
            return False
        try:
            entries = json.loads(raw, object_pairs_hook=_pairs)
        except (ValueError, RecursionError):
            return False
        if not isinstance(entries, dict):
            return False
        self._pending = (self._epoch, self._clock() + 5.0, entries)
        return True

    @contextmanager
    def bind_close(self):
        current, self._pending = self._pending, None
        token = self._current.set(current)
        try:
            yield
        finally:
            self._current.reset(token)

    def catalog(self):
        current = self._current.get()
        if current is None or current[0] != self._epoch or self._clock() >= current[1]:
            # Opted in but no fresh metadata: skip the proposal rather than
            # guessing create/patch. TTL and summary still run as usual.
            raise LookupError("no current active revision snapshot")
        return tuple({"name": name, "revision": rev} for name, rev in current[2].items())
