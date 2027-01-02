"""Optional live tightening for the session summary and evolved writes only."""
from __future__ import annotations

from typing import Any, Mapping

LIMITS = {
    "flush_min_turns": {"type": "integer", "minimum": 2, "maximum": 20},
    "session_char_limit": {"type": "integer", "minimum": 600, "maximum": 20_000},
}


class SessionPolicy:
    """One existing worker; no new writes, clients, schedulers or ledgers."""

    def __init__(self, worker: Any) -> None:
        self.pipeline = worker.pipeline
        self.revision = 0
        self.ready = False

    def revoke(self, *, disconnected: bool) -> None:
        # A restarted Core can legitimately restart numbering. Its new limits
        # still cannot relax any stricter limit in this Memory process.
        self.ready = False
        if disconnected:
            self.revision = 0

    def receive(self, revision: int, values: Mapping[str, Any]) -> bool:
        if type(revision) is not int or revision <= self.revision:
            return False
        if values.keys() != LIMITS.keys() or any(
            type(values[key]) is not int or not spec["minimum"] <= values[key] <= spec["maximum"]
            for key, spec in LIMITS.items()
        ):
            return False
        pipeline = self.pipeline
        summary = pipeline.summarizer
        before = summary.settings
        updated = before.with_overrides(
            flush_min_turns=max(before.flush_min_turns, values["flush_min_turns"]),
            session_char_limit=min(before.session_char_limit, values["session_char_limit"]),
        )
        # No yield between validation and consumer changes. The store has its
        # own lock to serialize the aggregate cap with AC-65's recovery retry.
        ceiling = pipeline.backend.tighten_evolved_limit(updated.session_char_limit)
        pipeline.write_limit = min(pipeline.write_limit, ceiling)
        summary._write_limit = min(summary._write_limit, ceiling)
        summary.settings = updated
        self.revision = revision
        self.ready = True
        return updated != before
