"""AMEND-19 composition tests. No sockets, model accounts, skills or executable tools.

Core-dependent assertions use the real serializer, adapter and loop methods
when the sibling Core is on PYTHONPATH. A trusted result digest is explicitly a
*fixture* for ordinary review; the default C-06 projection is tested separately.
"""
from __future__ import annotations

import hashlib
import json
import logging
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.lessons import lesson_row, observations
from memory_module.evolve.review import build_skeleton
from memory_module.server import MemoryService
from memory_module.settings import MemorySettings
from memory_module.store import storage_session_id
from memory_module.tools import estimate_tokens


def digest(value):
    source = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(source).hexdigest()


PROOF = digest({"ok": False, "error": {"code": "NO_NOTES"}})
SAFE_CALL = {"tool": "notes_count", "ok": False, "result_digest": PROOF}
SID = uuid4().hex


def event(n, **changes):
    return {
        "session_id": SID, "turn_id": f"T{n:03}", "state": "completed",
        "user_text": f"第{n}轮。", "assistant_text": "ASSISTANT_PRIVATE", "tool_calls": [],
        **changes,
    }


def lesson(turn_id, *, closing=False):
    return {
        "when": "清点笔记", "do": "核对笔记本" if closing else "确认笔记本",
        "pitfall": "不要假定存在笔记", "verify": "检查数量",
        "confidence": 0.98,
        "evidence": {"turn_id": turn_id, "tool": "notes_count", "claim": "没有笔记"},
    }


class Provider:
    def __init__(self, *, propose_lesson=False, negative=False):
        self.reviews = []
        self.closes = []
        self.other = []
        self.proposals = []
        self.propose_lesson = propose_lesson
        self.negative = negative

    async def propose(self, payload):
        self.proposals.append(payload)
        return {"ok": False}

    async def __call__(self, prompt):
        if "轮次骨架：\n" in prompt:
            self.reviews.append(prompt)
            n = len(self.reviews)
            value = {"summary_delta": f"结论{n}"}
            if self.propose_lesson:
                value["candidates"] = [{"text": f"候选{n}:{k}"} for k in range(6)]
                value["lesson"] = lesson(f"T{n * 10:03}")
                if n > 1:
                    value["lesson"]["do"] = "核对归档笔记本"
        elif "输入：\n" in prompt:
            self.closes.append(prompt)
            value = {"summary": "摘要", "negative_feedback": self.negative}
            if self.propose_lesson:
                value.update(
                    facts=[{"text": "不能把失败的内容当成事实"}],
                    lessons=[lesson("T010", closing=True)], skill_candidate=True,
                )
        else:
            self.other.append(prompt)
            value = {}
        return json.dumps(value, ensure_ascii=False)


@pytest.fixture
def service(tmp_path):
    services = []

    def make(provider, **changes):
        store = MemoryService(
            MemorySettings(data_dir=tmp_path, embedding_dim=8),
            embedder=FakeEmbedding(dim=8),
            evolve=EvolveSettings(enabled=True, allow_transcript=True, **changes),
            llm=provider, propose=provider.propose,
        )
        services.append(store)
        return store

    yield make
    for store in services:
        store.close()


def remember(store, text, sid=SID):
    return store.call_tool("remember", {"text": text, "scope": "session"}, session_id=sid)


async def turn(store, row):
    result = await store.handle_event_async("session.turn", row)
    assert result["evolve"]["status"] == "ok"
    return result["evolve"]


async def close(store, payload):
    result = await store.handle_event_async("session.closed", payload)
    assert result["evolve"]["status"] == "ok"
    return result["evolve"]


async def test_ac62_core_injection_and_rolling_close_for_100_turns(service, caplog):
    transcript = pytest.importorskip("vade.events.transcript")
    adapter = pytest.importorskip("vade.memory.adapter")
    engine = pytest.importorskip("vade.loop.engine")
    context = pytest.importorskip("vade.loop.context")
    caplog.set_level(logging.INFO, logger="memory_module.evolve")
    provider = Provider()
    store = service(provider)

    async def call(target, method, params, deadline_ms):
        assert target.module_id == "memory" and method == "memory/read_session"
        assert params["session_id"] == SID and deadline_ms > 0
        return store.handle_rpc(method, params)

    record = NS(
        module_id="memory", connection_id="fixture", instance_id="1",
        enabled=True, manifest={}, health="healthy",
    )
    app = NS(registry=NS(snapshot=lambda: [record]), module_caller=NS(call=call))
    loop = NS(memory=adapter.MemoryAdapter(app), context=context.ContextBuilder())
    session = NS(turns=[], messages=[])
    source = NS(load=lambda sid: session if sid == SID else None)
    sizes = []
    for n in range(1, 101):
        # 50 * 84 = 4200 stored characters; 49 extra separators would overflow.
        remembered = remember(store, f"{n % 50:02}:" + "甲" * 81)
        assert remembered["deduped"] == (n > 50)
        injected = await engine.LoopEngine._read_memory(loop, SID)
        assert 0 < len(injected) <= 4200
        assert context.estimate_tokens(injected) <= 1200
        sizes.append(len(injected))
        key = f"T{n:03}"
        session.turns.append(NS(id=key, user_text=f"row-{n:03}。" + "字" * 600, state="completed"))
        session.messages.append(NS(role="assistant", turn_id=key, content="ASSISTANT_PRIVATE"))
        await turn(store, transcript.turn_payload(source, SID, key))

    assert max(sizes) == 49 * 84 + 48
    outcome = await close(store, transcript.closed_payload(source, SID))
    assert len(provider.reviews) == 10 and len(provider.closes) == 1
    # All 4200 characters are explicit writes: the close cannot overwrite one.
    assert outcome["turns"] == 100 and outcome["summary_chars"] == 0
    assert "trigger=session_close reason=MEMORY_FULL" in caplog.text
    assert store.backend.count(layer="session") == 50
    prompt = provider.closes[0]
    payload = json.loads(prompt.split("输入：\n", 1)[1])
    assert payload["rolling_summary"].splitlines() == [f"结论{n}" for n in range(1, 11)]
    rows = payload["recent_turns"]
    assert [item["turn_id"] for item in rows] == [f"T{n:03}" for n in range(91, 101)]
    assert all(item["user_text"].startswith("row-" + item["turn_id"][1:]) for item in rows)
    assert max(len(item["user_text"]) for item in rows) <= 400
    assert "row-001" not in prompt and "ASSISTANT_PRIVATE" not in prompt
    assert "input_kind=rolling turns=100 tail=10" in caplog.text
    assert "row-" not in caplog.text
    assert provider.other == provider.proposals == []


async def test_ac63_reviews_exactly_twice_and_bound_escaped_skeletons(service):
    provider = Provider(propose_lesson=True)
    store = service(provider)
    seen = []
    for n in range(1, 26):
        calls = [SAFE_CALL] + [
            {"tool": f"n{k}_" + "x" * 120, "ok": True} for k in range(5)
        ]
        row = event(n, user_text=("\x01" * 80 + "。") * 4, tool_calls=calls)
        result = (await turn(store, row))["review"]
        if result["status"] != "buffered":
            assert result["status"] == "reviewed" and result["turns"] == 10
            assert result["candidates"] == 3 and result["lessons"] == 1
            seen.append(n)
    assert seen == [10, 20] and len(provider.reviews) == 2
    for prompt in provider.reviews:
        assert estimate_tokens(prompt) <= 1500
        assert PROOF not in prompt and "ASSISTANT_PRIVATE" not in prompt
        frames = json.loads(prompt.split("轮次骨架：\n", 1)[1])
        assert len(frames) == 10
        for frame in frames:
            assert set(frame) == {
                "turn_id", "state", "first_sentence", "last_sentence", "error_flag", "tool_names",
            }
            assert estimate_tokens(json.dumps(frame, ensure_ascii=False)) <= 120
    assert len(store.backend.staging_list()) == 8
    assert not store.backend.read_session(storage_session_id(SID))
    assert provider.closes == provider.other == provider.proposals == []


async def test_ac65_at_cap_retry_archives_only_same_session_automatic_data(service, monkeypatch):
    store = service(Provider())
    backend = store.backend
    sid = storage_session_id(SID)
    other = uuid4().hex
    await turn(store, event(1, session_id=other, user_text="以后都用英文回答。"))
    untouched, = backend.read_session(storage_session_id(other))
    await turn(store, event(1, user_text="以后都用中文回答。"))
    auto, = backend.read_session(sid)
    assert auto.source == "evolve"
    manual = "甲" * (4200 - len(auto.text))
    keep = remember(store, manual)
    assert remember(store, manual)["deduped"]
    before = backend.count(include_deleted=True)
    with pytest.raises(MemoryFailure) as full:
        remember(store, "乙")
    assert full.value.code == "MEMORY_FULL"
    assert backend.count(include_deleted=True) == before
    assert backend.get(auto.id).text == auto.text
    attempts = []
    original = backend._store_vector

    def trace(rec, vec, *, recover_session):
        attempts.append(recover_session)
        return original(rec, vec, recover_session=recover_session)

    monkeypatch.setattr(backend, "_store_vector", trace)
    result = await turn(store, event(2, user_text="记住甲。"))
    assert attempts == [False, True] and result["written"] == 1 and result["dropped"] == 0
    assert backend.get(keep["id"]).text == manual and backend.get(keep["id"]).source == "user"
    assert backend.get(untouched.id).text == untouched.text
    assert backend.get(auto.id) is None
    archived = backend.get(auto.id, include_deleted=True)
    assert archived.text == auto.text and archived.deleted_at is not None
    assert any(row.text.startswith("记住甲") for row in backend.read_session(sid))
    assert backend.count(include_deleted=True) == before + 1


async def test_ac65_at_cap_without_eligible_rows_does_not_lose_user_data(service, caplog):
    store = service(Provider())
    keep = remember(store, "甲" * 4200)
    result = await turn(store, event(1, user_text="记住乙。"))
    assert result["written"] == 0 and result["dropped"] == 1
    assert "MEMORY_FULL" in caplog.text
    assert store.backend.count(include_deleted=True) == 1
    assert store.backend.get(keep["id"]).text == "甲" * 4200


def trajectory(**changes):
    calls = [
        {"tool": tool, "ok": True, "args_digest": digest({"n": n})}
        for n, tool in enumerate(("notes_list", "notes_count") * 3)
    ]
    # More than five successful calls, two distinct tools: a weak gate
    # would attempt a skill on a negative but nominally completed session.
    rows = [event(n) for n in range(1, 11)]
    rows[0]["tool_calls"] = calls
    rows[-1].update(tool_calls=[SAFE_CALL], **changes)
    return rows


@pytest.mark.parametrize("signal", [{"state": "failed"}, {"negative": True}])
@pytest.mark.parametrize("promote_before_close", [False, True])
async def test_ac66_one_lesson_for_one_observed_failure(service, signal, promote_before_close):
    provider = Provider(propose_lesson=True)
    store = service(provider)
    rows = trajectory(**signal)
    for row in rows:
        result = await turn(store, row)
    assert result["review"]["candidates"] == 0 and result["review"]["lessons"] == 1
    first, = store.backend.staging_list()
    assert first.kind == "lesson"
    pipeline = store.worker.pipeline
    if promote_before_close:
        assert pipeline.consolidate().lessons == 1
    outcome = await close(store, {"session_id": SID, "turns": rows})
    assert outcome["lessons"] == outcome["facts"] == outcome["summary_chars"] == 0
    assert outcome["skill_candidate"] is False and outcome["skill_proposal"] is None
    assert len(provider.reviews) == len(provider.closes) == 1
    assert all(PROOF not in prompt for prompt in provider.reviews + provider.closes)
    assert provider.proposals == provider.other == []
    assert pipeline.consolidate().lessons == int(not promote_before_close)
    assert pipeline.consolidate().lessons == 0
    assert store.backend.staging_list() == [] and store.backend.count() == 1
    found, = store.call_tool("recall", {"query": first.text, "namespace": "agent:lessons"})["items"]
    assert found["kind"] == "lesson" and found["layer"] == "global"
    assert found["confidence"] <= 0.6 and found["verified_at"] is None
    assert found["evidence"] == {
        "turn_id": "T010", "tool": "notes_count", "result_digest": PROOF, "claim": "没有笔记",
    }
    assert all(token in found["text"] for token in ("清点笔记", "确认笔记本", "注意：", "验证："))


async def test_c06_default_projection_does_not_supply_a_result_digest(service):
    transcript = pytest.importorskip("vade.events.transcript")
    provider = Provider(propose_lesson=True)
    store = service(provider)
    rows = trajectory(state="failed")
    turns = [NS(id=row["turn_id"], **row) for row in rows]
    source = NS(load=lambda sid: NS(turns=turns, messages=[]) if sid == SID else None)
    for item in turns:
        await turn(store, transcript.turn_payload(source, SID, item.id))
    closed = transcript.closed_payload(source, SID)
    evidence, = closed["turns"][-1]["tool_calls"]
    assert "args_digest" in evidence and "result_digest" not in evidence
    outcome = await close(store, closed)
    assert outcome["lessons"] == 0 and outcome["skill_proposal"] is None
    assert store.backend.count() == 0 and store.backend.staging_list() == []
    assert provider.proposals == provider.other == []


@pytest.mark.parametrize("signal", [{"state": "failed"}, {"self_corrected": True}])
async def test_failure_learning_opt_out_blocks_review_and_close(service, signal):
    provider = Provider(propose_lesson=True)
    store = service(provider, failure_learning=False)
    rows = trajectory(**signal)
    for row in rows:
        await turn(store, row)
    outcome = await close(store, {"session_id": SID, "turns": rows})
    assert outcome["lessons"] == 0 and outcome["skill_proposal"] is None
    assert store.backend.count() == 0 and store.backend.staging_list() == []
    assert provider.proposals == provider.other == []


@pytest.mark.parametrize("case", ["self_corrected", "self_correction", "provider_negative"])
async def test_no_skill_generation_on_corrections_or_negative_feedback(service, case):
    provider = Provider(propose_lesson=True, negative=case == "provider_negative")
    store = service(provider)
    rows = trajectory(**({} if provider.negative else {case: True}))
    outcome = await close(store, {"session_id": SID, "turns": rows})
    assert outcome["skill_candidate"] is False and outcome["skill_proposal"] is None
    assert provider.proposals == provider.other == []


def test_missing_forged_ambiguous_and_out_of_window_locators_are_not_evidence():
    frame = event(10, tool_calls=[SAFE_CALL])
    shown = build_skeleton(frame).to_dict()
    proof = observations(frame, shown)
    assert lesson_row(lesson("T010"), proof) is not None
    assert not observations(event(10, tool_calls=[SAFE_CALL] * 2), shown)
    assert not observations(frame, {"turn_id": "T010"})
    assert not observations(frame, {**shown, "turn_id": "T011"})
    assert not observations(event(10, tool_calls=[{**SAFE_CALL, "result_digest": "bad"}]), shown)
    assert lesson_row(lesson("T010"), ()) is None
    assert lesson_row(lesson("T001"), proof) is None
    for key, value in (
        ("tool", "notes_list"), ("result_digest", digest({"ok": True})),
        ("claim", "x" * 1025), ("claim", 1),
    ):
        proposed = lesson("T010")
        proposed["evidence"][key] = value
        assert lesson_row(proposed, proof) is None
    for key in ("when", "do", "pitfall", "verify"):
        invalid = lesson("T010")
        del invalid[key]
        assert lesson_row(invalid, proof) is None


async def test_result_evidence_and_text_redaction_apply_to_both_projections(service):
    provider = Provider(propose_lesson=True)
    store = service(provider, redact=("user_text", "result_digest"))
    rows = trajectory(state="failed")
    for row in rows:
        row["user_text"] = "PRIVATE_USER_TEXT"
        await turn(store, row)
    await close(store, {"session_id": SID, "turns": rows, "tail": rows})
    assert len(provider.reviews) == len(provider.closes) == 1
    for prompt in provider.reviews + provider.closes:
        assert PROOF not in prompt and "PRIVATE_USER_TEXT" not in prompt
    assert store.backend.staging_list() == [] and store.backend.count() == 0


async def test_c06_tail_never_joins_on_position_or_ambiguous_id(service):
    provider = Provider()
    store = service(provider)
    rows = [event(n) for n in range(1, 13)]
    for row in rows:
        del row["user_text"]
    tail = [
        {"turn_id": key, "user_text": "HIDDEN"} for key in ("T001", "T004", "T004", "T099")
    ]
    tail.append({"turn_id": "T008", "user_text": "VISIBLE"})
    await close(store, {"session_id": SID, "turns": rows, "tail": tail})
    prompt, = provider.closes
    assert "HIDDEN" not in prompt and prompt.count("VISIBLE") == 1


async def test_distinct_results_keep_strict_single_evidence_with_identical_vectors(service):
    store = service(Provider(), lesson_confidence_floor=0.9)
    backend = store.backend
    for n in (1, 2):
        staged = backend.stage_lesson_once(
            f"当清点笔记时，核对第{n}册；注意：缺页；验证：复核数量",
            "agent:lessons", storage_session_id(SID), [1.0] * 8, 0.9,
            evidence={"turn_id": f"T{n}", "tool": "notes_count",
                      "claim": f"缺少第{n}册", "result_digest": digest({"missing": n})},
        )
        assert staged
    assert store.worker.pipeline.consolidate().lessons == 2
    rows, _ = backend.admin_list(layer="global", namespace="agent:lessons", status="active")
    assert {row.evidence["turn_id"] for row in rows} == {"T1", "T2"}
    for row in rows:
        assert set(row.evidence) == {"turn_id", "tool", "claim", "result_digest"}
        assert row.verified_at is None and row.confidence <= 0.6


@pytest.mark.parametrize("field", ["turns", "tail"])
async def test_reject_conflicting_session_before_accessing_the_model(service, field):
    provider = Provider(propose_lesson=True)
    store = service(provider)
    payload = {"session_id": SID, "turns": trajectory(state="failed"), "tail": [event(10)]}
    payload[field][-1]["session_id"] = uuid4().hex
    with pytest.raises(MemoryFailure) as failure:
        await store.handle_event_async("session.closed", payload)
    assert failure.value.code == "INVALID_ARGUMENT"
    assert provider.reviews == provider.closes == provider.proposals == provider.other == []
    assert store.backend.count() == 0 and store.backend.staging_list() == []


async def test_escape_budget_also_holds_on_parse_retry_and_larger_interval(service):
    prompts = []

    async def retry(prompt):
        prompts.append(prompt)
        return "invalid" if len(prompts) == 1 else "{}"

    retry.propose = None
    store = service(retry, nudge_interval=50)
    for n in range(1, 51):
        result = await turn(store, event(n, user_text="\x02" * 80))
    assert result["review"]["retried"] and len(prompts) == 2
    assert "[parse_error]" in prompts[1]
    assert all(estimate_tokens(prompt) <= 1500 for prompt in prompts)
