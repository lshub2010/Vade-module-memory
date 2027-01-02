"""M4b: proposal count limits, not token budgets. No real model, RPC or tool."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.llm import LlmResult
from memory_module.evolve.skillgen import SkillBudget, SkillGenerator
from memory_module.evolve.worker import EvolveWorker

_TURNS = [{
    "turn_id": "t1",
    "state": "completed",
    "tool_calls": [{"tool": name, "ok": True} for name in ("a", "b", "a", "b", "a")],
}]
_NOTE = LlmResult({
    "name": "sort-notes",
    "description": "按主题整理笔记",
    "when_to_use": "需要整理笔记",
    "procedure": ["按主题分组"],
    "pitfalls": ["注意同名主题"],
    "verification": ["核对条目总数"],
})


def _generator(*, settings=None, budget=None):
    gen = SkillGenerator(settings or EvolveSettings(enabled=True), llm=None, budget=budget)
    gen._llm.json_call = AsyncMock(return_value=_NOTE)
    return gen


@pytest.mark.parametrize("daily,session", [(0, 1), (5, 0), (0, 0)])
async def test_zero_skips_generation_and_delivery(daily, session, caplog):
    settings = EvolveSettings.from_env({
        "MEMORY_EVOLVE_ENABLED": "1",
        "MEMORY_EVOLVE_DAILY_BUDGET_SKILLS": str(daily),
        "MEMORY_EVOLVE_SESSION_BUDGET_SKILLS": str(session),
    })
    gen = _generator(settings=settings)
    sink = AsyncMock(return_value={"ok": True})
    worker = EvolveWorker(None, settings, skillgen=gen, propose=sink)
    sid = "0" * 26
    assert not gen.budget.allow(sid)
    assert await worker._skill_evolve(sid, _TURNS) is None
    gen._llm.json_call.assert_not_awaited()
    sink.assert_not_awaited()
    assert "evolve_budget_exceeded trigger=skill_evolve" in caplog.text
    assert sid not in caplog.text


@pytest.mark.parametrize("policy,ledger", [(0, 5), (5, 0), (1, 5), (5, 1)])
async def test_tighter_limit_wins_without_resetting_usage(policy, ledger):
    budget = SkillBudget(session_limit=3, daily_limit=ledger)
    gen = _generator(settings=EvolveSettings(enabled=True, daily_budget_skills=policy), budget=budget)
    if min(policy, ledger) == 1:
        assert await gen.maybe_propose(session_id="one", turns=_TURNS)
    assert await gen.maybe_propose(session_id="two", turns=_TURNS) is None
    assert gen._llm.json_call.await_count == min(policy, ledger)


async def test_defaults_utc_rollover_and_unlimited_token_budget_are_independent():
    now = [86399]
    settings = EvolveSettings(enabled=True, daily_token_budget=0)
    gen = _generator(settings=settings, budget=SkillBudget(1, 5, clock=lambda: now[0]))
    assert gen._llm.budget.unlimited
    for n in range(5):
        assert await gen.maybe_propose(session_id=str(n), turns=_TURNS)
    assert await gen.maybe_propose(session_id="new", turns=_TURNS) is None
    now[0] += 1
    assert await gen.maybe_propose(session_id="0", turns=_TURNS) is None
    assert await gen.maybe_propose(session_id="new", turns=_TURNS)
    assert gen._llm.json_call.await_count == 6


@pytest.mark.parametrize("reply", [_NOTE, LlmResult({})], ids=["valid", "would-retry"])
async def test_tightening_while_waiting_prevents_delivery_or_rewrite(reply):
    gen = _generator()
    original = gen.settings

    async def tighten(*args, **kwargs):
        gen.settings = original.with_overrides(session_budget_skills=0)
        return reply

    gen._llm.json_call.side_effect = tighten
    assert await gen.maybe_propose(session_id="one", turns=_TURNS) is None
    gen._llm.json_call.assert_awaited_once()
    # A suppressed draft must not consume another slot or be replayed.
    gen.settings = original
    gen._llm.json_call.side_effect = None
    assert await gen.maybe_propose(session_id="one", turns=_TURNS)
    assert await gen.maybe_propose(session_id="one", turns=_TURNS) is None


async def test_overlapping_drafts_only_return_one_proposal_for_last_slot():
    gen = _generator()
    both = asyncio.Event()

    async def overlap(*args, **kwargs):
        if gen._llm.json_call.await_count == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=2)
        return _NOTE

    gen._llm.json_call.side_effect = overlap
    results = await asyncio.gather(*(gen.maybe_propose(session_id="same", turns=_TURNS)
                                     for _ in range(2)))
    assert sum(result is not None for result in results) == 1
    assert not gen.budget.allow("same")
