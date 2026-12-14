"""Offline C-18 budget tightening using the ordinary pipeline's actual ledgers."""

import asyncio
import json

import pytest

from memory_module.evolve.llm import DailyBudget
from memory_module.evolve.session_policy import BUDGET_LIMITS, SessionPolicy
from memory_module.evolve.skillgen import SkillBudget

from test_evolve_daily_budget import OUTPUTS, Script, service as service, session


SNAPSHOT = {
    "flush_min_turns": 5, "session_char_limit": 1500, "daily_llm_budget": 200_000,
    "daily_budget_skills": 3, "session_budget_skills": 1,
}


def test_both_ledgers_only_tighten_and_keep_counts_until_their_own_reset():
    now = [86399]
    ledger = DailyBudget(0, lambda: now[0])
    proposals = SkillBudget(3, 20, lambda: now[0])
    assert ledger.try_spend(15)
    proposals.spend("a")
    assert ledger.tighten(12)
    assert not ledger.tighten(0) and not ledger.tighten(16)
    assert ledger.spent == 15 and ledger.remaining() == 0
    assert proposals.tighten(daily=1, session=1)
    assert not proposals.tighten(daily=20, session=3)
    assert not proposals.allow("a") and not proposals.allow("b")
    now[0] += 1
    assert ledger.remaining() == 12 and ledger.spent == 0
    assert not proposals.allow("a") and proposals.allow("b")
    assert proposals.tighten(daily=0, session=0) and not proposals.allow("b")


@pytest.mark.parametrize("key", list(BUDGET_LIMITS))
@pytest.mark.parametrize("bad", [False, True, -1, 1.0, None, "1", "above", "absent"])
def test_invalid_budget_never_partially_applies_to_local_state(service, key, bad):
    store = service(Script(), limit=100)
    policy = SessionPolicy(store.worker, budgets=True)
    payload = dict(SNAPSHOT, flush_min_turns=10, session_char_limit=600)
    if bad == "absent":
        del payload[key]
    else:
        payload[key] = BUDGET_LIMITS[key]["maximum"] + 1 if bad == "above" else bad
    assert not policy.receive(1, payload)
    assert not policy.ready and policy.revision == 0
    assert policy.pipeline.summarizer.settings.flush_min_turns == 5
    assert policy.pipeline.write_limit == 4200 and policy.pipeline.token_budget.limit == 100
    assert store.worker.skillgen.budget.daily_limit == 5


async def test_restricted_ledger_covers_review_summary_proposals_and_rebind(service):
    model = Script(*OUTPUTS)
    store = service(model)
    policy = SessionPolicy(store.worker, budgets=True)
    ledger = policy.pipeline.token_budget
    assert ledger.try_spend(9) and ledger.unlimited
    assert policy.receive(1, dict(SNAPSHOT, daily_llm_budget=9))
    assert not ledger.unlimited and ledger.spent == 9
    assert not policy.receive(2, dict(SNAPSHOT, daily_llm_budget=0))
    store.apply_config(3, {"nudge_interval": 5})
    store.worker.set_llm(model)
    review, closed = await session(store)
    assert review["error"] == "budget" and closed["error"] == "budget"
    assert not model.calls and ledger is store.worker.skillgen._llm.budget
    policy.revoke(disconnected=True)
    assert not policy.ready
    assert not policy.receive(1, SNAPSHOT)
    assert policy.ready and ledger.spent == ledger.limit == 9


@pytest.mark.parametrize("key", ["daily_budget_skills", "session_budget_skills"])
async def test_zero_proposal_only_blocks_proposals_not_review_or_summary(service, key, caplog):
    model = Script(*OUTPUTS)
    store = service(model)
    policy = SessionPolicy(store.worker, budgets=True)
    assert policy.receive(1, {**SNAPSHOT, key: 0})
    review, closed = await session(store)
    assert review["status"] == "reviewed" and closed["status"] == "ok"
    assert len(model.calls) == 2 and "evolve_budget_exceeded" in caplog.text
    assert not store.worker.skillgen.budget._daily


async def test_late_response_still_charged_and_no_retry_above_new_limit(service):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def model(prompt):
        calls.append(prompt)
        entered.set()
        await release.wait()
        return "not json"

    store = service(model)
    policy = SessionPolicy(store.worker, budgets=True)
    ledger = policy.pipeline.token_budget
    pending = asyncio.create_task(policy.pipeline.reviewer._llm.json_call("existing request"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    reserved = ledger.spent
    assert reserved > 0 and policy.receive(1, dict(SNAPSHOT, daily_llm_budget=reserved))
    release.set()
    result = await asyncio.wait_for(pending, timeout=2)
    assert result.error == "budget" and result.attempts == 1
    assert len(calls) == 1 and ledger.spent > ledger.limit and ledger.remaining() == 0


async def test_tighter_proposal_limit_wins_during_existing_model_read(service):
    entered, release = asyncio.Event(), asyncio.Event()

    async def model(prompt):
        entered.set()
        await release.wait()
        return json.dumps({
            "name": "check-notes", "description": "检查笔记", "when_to_use": "查看笔记时",
            "procedure": ["读取笔记", "统计笔记"], "pitfalls": ["跳过空笔记"],
            "verification": ["再次核对数量"],
        })

    store = service(model)
    policy = SessionPolicy(store.worker, budgets=True)
    turns = [{"turn_id": f"t{i}", "state": "completed", "tool_calls": [
        {"tool": ("notes_list", "notes_count")[i % 2], "ok": True},
    ]} for i in range(5)]
    pending = asyncio.create_task(store.worker.skillgen.maybe_propose(session_id="a", turns=turns))
    await asyncio.wait_for(entered.wait(), timeout=2)
    assert policy.receive(1, dict(SNAPSHOT, session_budget_skills=0))
    release.set()
    assert await asyncio.wait_for(pending, timeout=2) is None
    assert not store.worker.skillgen.budget._daily
