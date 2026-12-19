"""FR-9.66 §7.9 group 7: one local UTC-day token ledger, no live services."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.llm import DailyBudget, EvolveLLM
from memory_module.evolve.skillgen import SkillGenerator
from memory_module.evolve.worker import EvolveWorker
from memory_module.server import MemoryService
from memory_module.settings import MemorySettings
from memory_module.tools import estimate_tokens


class Script:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def __call__(self, prompt):
        self.calls.append(prompt)
        response = self.responses[len(self.calls) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    def cost(self, count=None):
        return sum(
            estimate_tokens(prompt) + (estimate_tokens(reply) if isinstance(reply, str) and reply else 0)
            for prompt, reply in zip(self.calls[:count], self.responses)
        )


@pytest.fixture
def service(tmp_path):
    opened = []

    def make(model, *, limit=0, **changes):
        store = MemoryService(
            MemorySettings(data_dir=tmp_path / str(len(opened)), embedding_dim=8),
            evolve=EvolveSettings(
                enabled=True, allow_transcript=True, daily_token_budget=limit,
                nudge_interval=5, flush_min_turns=5, **changes,
            ),
            embedder=FakeEmbedding(dim=8), llm=model, propose=AsyncMock(),
        )
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


async def session(store):
    sid = uuid4().hex
    rows = []
    for n in range(5):
        row = {
            "turn_id": f"t{n}", "state": "completed",
            "tool_calls": [{"tool": ("notes_list", "notes_count")[n % 2], "ok": True}],
        }
        rows.append(row)
        result = await store.handle_event_async("session.turn", {**row, "session_id": sid})
    closed = await store.handle_event_async("session.closed", {"session_id": sid, "turns": rows})
    assert closed["evolve"]["skill_proposal"] is None
    store.worker._propose.assert_not_awaited()
    return result["evolve"]["review"], closed["evolve"]


OUTPUTS = ('{"summary_delta":"review"}', '{"summary":"summary"}', '{"skip":true}')


async def test_service_consumers_share_one_bucket_across_rebind_gate_and_sessions(service):
    model = Script("bad json", *OUTPUTS)
    store = service(model)
    worker = store.worker
    pipeline = worker.pipeline
    ledger = pipeline.token_budget
    assert ledger is pipeline.reviewer._llm.budget is pipeline.summarizer._llm.budget
    assert ledger is worker.skillgen._llm.budget and ledger is not worker.skillgen.budget
    review, closed = await session(store)
    assert review["retried"] and closed["status"] == "ok"
    assert len(model.calls) == 4 and "[parse_error]" in model.calls[1]
    assert ledger.unlimited and ledger.remaining() is None
    assert ledger.spent == model.cost() > 0
    pipeline.consolidate()
    worker.forget_sessions()
    assert ledger.spent == model.cost()  # neither action uses a model or resets usage
    store.apply_config(1, {"evolve_enabled": False, "nudge_interval": 10})
    rejected = await store.handle_event_async("session.turn", {"session_id": uuid4().hex})
    assert "evolve" not in rejected and len(model.calls) == 4
    rebound = Script(*OUTPUTS)
    worker.set_llm(rebound)
    store.apply_config(2, {"evolve_enabled": True, "nudge_interval": 5})
    await session(store)
    assert ledger.spent == model.cost() + rebound.cost()
    assert ledger is pipeline.token_budget and len(rebound.calls) == 3
    assert ledger is not service(Script()).worker.pipeline.token_budget


@pytest.mark.parametrize("covered", [1, 2])
async def test_prior_consumer_can_exhaust_summary_or_proposal_without_erasing_rules(
    service, covered, caplog
):
    pilot = Script(*OUTPUTS)
    await session(service(pilot))
    assert len(pilot.calls) == 3
    model = Script(*OUTPUTS)
    store = service(model, limit=pilot.cost(covered))
    review, closed = await session(store)
    assert review["status"] == "reviewed" and len(model.calls) == covered
    assert store.worker.pipeline.token_budget.remaining() == 0
    assert store.worker.pipeline.token_budget.spent == model.cost()
    if covered == 1:
        assert closed["error"] == "budget" and closed["summary_chars"] == 0
        assert "evolve_budget_exhausted trigger=session_close" in caplog.text
    else:
        assert closed["status"] == "ok" and closed["summary_chars"] > 0
    assert "evolve_budget_exhausted trigger=skill_evolve" in caplog.text
    assert store.worker.skillgen.budget._daily == 0
    # No queued jobs and no reset just because the next session is new.
    result = await store.handle_event_async("session.turn", {
        "session_id": uuid4().hex, "turn_id": "t", "state": "completed", "user_text": "记住甲。",
    })
    assert result["evolve"]["written"] == 1
    assert len(model.calls) == covered


async def test_daily_tokens_zero_does_not_override_zero_proposal_count(service):
    model = Script(*OUTPUTS)
    store = service(model, daily_budget_skills=0)
    await session(store)
    assert len(model.calls) == 2
    assert store.worker.pipeline.token_budget.spent == model.cost()


@pytest.mark.parametrize("initial", ["malformed", '{"not_ok":true}'])
async def test_first_bad_response_and_actual_retry_prompt_both_count(initial):
    model = Script(initial, '{"ok":true}')

    def validate(payload):
        if not payload.get("ok"):
            raise ValueError("missing ok")

    gateway = EvolveLLM(model, EvolveSettings(enabled=True))
    result = await gateway.json_call("input", validate=validate)
    assert result.ok and result.retried and result.attempts == 2
    assert "[parse_error]" in model.calls[1]
    assert gateway.budget.spent == model.cost()


async def test_not_enough_for_larger_retry_no_second_dispatch_or_raw_fallback(caplog):
    model = Script("bad", '{"ok":true}')
    gateway = EvolveLLM(model, EvolveSettings(enabled=True, daily_token_budget=3))
    result = await gateway.json_call("test", label="session_close")
    assert result.error == "budget" and not result.retried and result.attempts == 1
    assert result.raw == "" and model.calls == ["test"]
    assert gateway.budget.spent == 2 and gateway.budget.remaining() == 1
    assert "evolve_budget_exhausted trigger=session_close" in caplog.text


async def test_second_malformed_response_is_charged_before_existing_parse_fallback():
    model = Script("bad", "still bad")
    gateway = EvolveLLM(model, EvolveSettings(enabled=True))
    result = await gateway.json_call("input")
    assert result.error == "parse" and result.raw == "still bad"
    assert result.retried and result.attempts == 2
    assert gateway.budget.spent == model.cost()


async def test_output_that_crosses_the_limit_is_recorded_never_persisted_or_retried(service):
    pilot = Script(*OUTPUTS)
    await session(service(pilot))
    # Exactly enough for review and closing input. No response can be known in advance.
    limit = pilot.cost(1) + estimate_tokens(pilot.calls[1])
    model = Script(*OUTPUTS)
    store = service(model, limit=limit)
    _, closed = await session(store)
    assert closed["error"] == "budget" and closed["summary_chars"] == 0
    assert store.backend.count() == 0 and store.backend.staging_list() == []
    ledger = store.worker.pipeline.token_budget
    assert len(model.calls) == 2 and ledger.spent == model.cost() > limit
    assert ledger.remaining() == 0


@pytest.mark.parametrize("error", [TimeoutError(), ValueError("synthetic")])
async def test_provider_failure_charges_attempted_input_not_an_unknown_reply(error):
    model = Script("bad", error)
    gateway = EvolveLLM(model, EvolveSettings(enabled=True))
    result = await gateway.json_call("input")
    assert result.error in {"timeout", "exception"} and result.retried and result.attempts == 2
    assert gateway.budget.spent == model.cost()
    gateway.set_call(None)
    assert (await gateway.json_call("input")).error == "no_llm"
    assert gateway.budget.spent == model.cost()


async def test_overlapping_requests_cannot_spend_the_same_prompt_balance():
    started, finish = asyncio.Event(), asyncio.Event()

    async def respond(prompt):
        started.set()
        await finish.wait()
        return "{}"

    settings = EvolveSettings(enabled=True, daily_token_budget=3)
    shared = DailyBudget(3, lambda: 123)
    first = EvolveLLM(respond, settings, budget=shared)
    second = EvolveLLM(respond, settings, budget=shared)
    task = asyncio.create_task(first.json_call("12345"))
    await asyncio.wait_for(started.wait(), timeout=1)
    try:
        denied = await asyncio.wait_for(second.json_call("12345"), timeout=1)
        assert denied.error == "budget" and denied.attempts == 0 and shared.spent == 2
    finally:
        finish.set()
    assert (await task).ok
    assert shared.remaining() == 0 and shared.spent == 3


@pytest.mark.parametrize("limit", [0, 8])
def test_utc_rollover_resets_usage_even_in_unlimited_mode(limit):
    clock = [86399]
    ledger = DailyBudget(limit, lambda: clock[0])
    assert ledger.try_spend(8) and ledger.spent == 8
    assert ledger.try_spend(1) == (limit == 0)
    clock[0] = 86400
    assert ledger.remaining() == (limit or None)
    assert ledger.spent == 0 and ledger.try_spend(4) and ledger.spent == 4


def test_manual_worker_shares_without_silently_resetting_a_different_ledger(service):
    pipeline = service(Script(), limit=100).worker.pipeline
    fresh = SkillGenerator(pipeline.settings, llm=None)
    EvolveWorker(pipeline, pipeline.settings, skillgen=fresh)
    assert fresh._llm.budget is pipeline.token_budget
    used = SkillGenerator(pipeline.settings, llm=None)
    assert used._llm.budget.try_spend(1)
    stricter = SkillGenerator(pipeline.settings.with_overrides(daily_token_budget=5), llm=None)
    for gen in (used, stricter):
        with pytest.raises(ValueError, match="same daily token policy"):
            EvolveWorker(pipeline, pipeline.settings, skillgen=gen)
    assert used._llm.budget.spent == 1 and stricter._llm.budget.limit == 5


async def test_skill_schema_rewrite_and_inner_parser_retry_each_hit_same_ledger(service):
    model = Script(OUTPUTS[0], OUTPUTS[1], "{}", "invalid", OUTPUTS[2])
    store = service(model)
    await session(store)
    assert len(model.calls) == 5
    assert "[纠正]" in model.calls[3] and "[parse_error]" in model.calls[4]
    assert store.worker.pipeline.token_budget.spent == model.cost()
    assert store.worker.skillgen.budget._daily == 0


async def test_rebind_mid_call_accounts_old_output_without_replaying_it_to_new_provider():
    next_model = Script("{}")

    async def original(prompt):
        gate.set_call(next_model)
        return "bad"

    gate = EvolveLLM(original, EvolveSettings(enabled=True))
    result = await gate.json_call("old")
    assert result.error == "rebound" and result.attempts == 1
    assert gate.budget.spent == 2 and next_model.calls == []
    assert (await gate.json_call("new")).ok
    assert next_model.calls == ["new"] and gate.budget.spent == 4


@pytest.mark.parametrize("limit", [0, 11])
def test_injected_ledger_cannot_relax_a_finite_local_policy(limit):
    settings = EvolveSettings(enabled=True, daily_token_budget=10)
    with pytest.raises(ValueError, match="exceed local policy"):
        SkillGenerator(settings, llm=None, token_budget=DailyBudget(limit, lambda: 0))
