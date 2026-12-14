"""Restrictive snapshots for an opted-in worker's existing limits and ledgers."""
from __future__ import annotations

from typing import Any, Mapping

LIMITS = {
    "flush_min_turns": {"type": "integer", "minimum": 2, "maximum": 20},
    "session_char_limit": {"type": "integer", "minimum": 600, "maximum": 20_000},
}
BUDGET_LIMITS = {
    "daily_llm_budget": {"type": "integer", "minimum": 0, "maximum": 1_000_000},
    "daily_budget_skills": {"type": "integer", "minimum": 0, "maximum": 20},
    "session_budget_skills": {"type": "integer", "minimum": 0, "maximum": 3},
}


def declared_limits(*, budgets: bool) -> dict[str, dict[str, Any]]:
    """The legacy two-key and extended five-key snapshots are never mixed."""
    fields = {**LIMITS, **BUDGET_LIMITS} if budgets else LIMITS
    return {key: dict(spec) for key, spec in fields.items()}


class SessionPolicy:
    """One existing worker; no new writes, clients, schedulers or ledgers."""

    def __init__(self, worker: Any, *, budgets: bool = False) -> None:
        self.pipeline = worker.pipeline
        self.skillgen = worker.skillgen
        self.budgets = budgets
        self.fields = declared_limits(budgets=budgets)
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
        if values.keys() != self.fields.keys() or any(
            type(values[key]) is not int or not spec["minimum"] <= values[key] <= spec["maximum"]
            for key, spec in self.fields.items()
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
        changed = updated != before
        if self.budgets:
            # The three LLM clients share this single ledger, including
            # retries and in-flight responses. Do not replace it on a rebind.
            changed |= pipeline.token_budget.tighten(values["daily_llm_budget"])
            if self.skillgen is not None:
                changed |= self.skillgen.budget.tighten(
                    daily=values["daily_budget_skills"], session=values["session_budget_skills"],
                )
        self.revision = revision
        self.ready = True
        return changed
