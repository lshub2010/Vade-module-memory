"""Exercise the actual review path. The SDK provenance test double is explicit."""
from __future__ import annotations

import asyncio
import json

import pytest

from memory_module import lesson_checks as checks
from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.server import MemoryService, SUBSCRIPTIONS, build_app, _SchemaOnlyService, _supports_evolution
from memory_module.settings import MemorySettings
from memory_module.store import storage_session_id

transport = pytest.importorskip("vade_sdk.transport")
SID = "a" * 32


def turn(n):
    return {"session_id": SID, "turn_id": f"T{n}", "state": "failed", "user_text": "检查笔记",
            "tool_calls": [{"tool": "notes_count", "ok": True,
                            "args_digest": "ARGS_ONLY", "result_digest": f"sha256:{n:064x}"}]}


@pytest.fixture
def service(tmp_path, monkeypatch):
    prompts = []

    async def model(prompt):
        prompts.append(prompt)
        if "轮次骨架：" in prompt:
            last = json.loads(prompt.split("轮次骨架：\n")[-1])[-1]
            return json.dumps({"lesson": {
                "when": "清点笔记", "do": "确认笔记本", "pitfall": "不要假定有记录", "verify": "核对数量",
                "evidence": {"turn_id": last["turn_id"], "tool": "notes_count", "claim": "预期记录不存在"},
            }})
        return "{}"

    monkeypatch.setenv("MEMORY_EVOLVE_ENABLED", "1")
    monkeypatch.setenv("MEMORY_EVOLVE_RESULT_EVIDENCE", "1")
    svc = MemoryService(MemorySettings(data_dir=tmp_path, embedding_dim=8), embedder=FakeEmbedding(dim=8),
                        evolve=EvolveSettings(enabled=True, nudge_interval=5), llm=model)
    yield svc, prompts
    svc.close()


@pytest.mark.parametrize("reason", ["not-opted", "evolve-disabled", "old-sdk", "no-peer", "redacted"])
def test_does_not_advertise_an_unusable_selector(service, monkeypatch, reason):
    svc, _ = service
    if reason == "not-opted":
        monkeypatch.delenv("MEMORY_EVOLVE_RESULT_EVIDENCE")
    elif reason == "evolve-disabled":
        svc.worker = None
        monkeypatch.setenv("MEMORY_EVOLVE_ENABLED", "0")
    elif reason == "old-sdk":
        monkeypatch.delattr(transport, "in_live_event_grant", raising=False)
    elif reason == "no-peer":
        monkeypatch.delattr(transport, "live_event_core_fingerprint", raising=False)
    else:
        monkeypatch.setenv("MEMORY_EVOLVE_REDACT", "result_digest")
        svc.evolve = svc.evolve.with_overrides(redact=("result_digest",))
    for subject in (svc, _SchemaOnlyService(svc.settings)):
        app = build_app(subject)
        assert checks.KEY not in app.manifest()["capabilities"]["config"]["properties"]


def harness(service, monkeypatch):
    if not _supports_evolution():
        pytest.skip("legacy SDK has no evolution authorization lifecycle")
    grants = {}

    def live(app, topic, payload):
        return (grants.get("app") is app and grants.get("payload") is payload
                and topic == "session.turn" and grants.get("task") is asyncio.current_task())

    def peer(app, topic, payload):
        return "f" * 64 if live(app, topic, payload) and grants.get("peer", True) else None

    monkeypatch.setattr(transport, "in_live_event_grant", live, raising=False)
    monkeypatch.setattr(transport, "live_event_core_fingerprint", peer, raising=False)
    svc, _ = service
    app = build_app(svc)
    app._granted_topics = frozenset(SUBSCRIPTIONS)
    grants["app"] = app
    return app, grants


async def test_matching_authenticated_observations_are_not_auto_verified_or_sent_to_llm(service, monkeypatch):
    svc, prompts = service
    app, grant = harness(service, monkeypatch)
    for current in (app, build_app(_SchemaOnlyService(svc.settings))):
        assert current.manifest()["capabilities"]["config"]["properties"][checks.KEY] == {"type": "boolean"}
    for i in range(1, 11):
        data = turn(i)
        grant.update(task=asyncio.current_task(), payload=data)
        result = await app.dispatch_event("session.turn", data)
        assert result["evolve"]["status"] == "ok"
        if i == 5:
            assert svc.worker.pipeline.consolidate().lessons == 1
    assert len(prompts) == 2
    assert all("sha256:" not in p and "result_digest" not in p and "ARGS_ONLY" not in p for p in prompts)
    assert not svc.backend.staging_list()
    row, = svc.backend.admin_list(status="active", namespace=checks.NAMESPACE)[0]
    assert row.confidence <= 0.6 and row.verified_at is None
    assert row.evidence["result_digest"] == turn(5)["tool_calls"][0]["result_digest"]
    preview = checks.verify_local(svc.backend.path, row.id, storage_session_id(SID), None)
    assert preview["turn_ids"] == ["T5", "T10"]
    assert "sha256" not in json.dumps(preview)
    await app._stop_event_delivery()
    assert not svc.backend._lesson_witnesses._pending


@pytest.mark.parametrize("reason", ["direct", "copied", "wrong-task", "no-peer", "partial", "disabled"])
async def test_no_fabricated_proofs_from_dispatch_or_hot_config(service, monkeypatch, reason):
    svc, _ = service
    app, grant = harness(service, monkeypatch)
    await app.dispatch_config(1, {checks.KEY: True})
    assert checks.KEY not in svc.config_values
    for i in range(1, 6):
        data = turn(i)
        grant.update(task=asyncio.current_task(), payload=data)
        if reason == "direct":
            grant.clear()
        elif reason == "copied":
            grant["payload"] = dict(data)
        elif reason == "wrong-task":
            grant["task"] = None
        elif reason == "no-peer":
            grant["peer"] = False
        elif reason == "partial":
            app._granted_topics = frozenset(["session.turn"])
        elif reason == "disabled":
            svc.apply_config(2, {"evolve_enabled": False})
        await app.dispatch_event("session.turn", data)
        assert "result_digest" in data["tool_calls"][0]
    assert svc.backend.staging_list() == [] and svc.backend.count() == 0
    assert not svc.backend._lesson_witnesses._pending


async def test_legacy_and_default_projection_never_accept_a_digest(service, monkeypatch):
    svc, _ = service
    monkeypatch.delenv("MEMORY_EVOLVE_RESULT_EVIDENCE")
    app = build_app(svc)
    if not _supports_evolution():
        assert svc.worker is None
        return
    app._granted_topics = frozenset(SUBSCRIPTIONS)
    for i in range(1, 6):
        await app.dispatch_event("session.turn", turn(i))
    assert svc.backend.staging_list() == [] and svc.backend.count() == 0


async def test_revocation_during_review_cannot_mint_a_witness(service, monkeypatch):
    svc, _ = service
    app, grant = harness(service, monkeypatch)

    async def reviewing(prompt):
        grant["peer"] = False  # lost while the model was preparing its proposal
        return json.dumps({"lesson": {
            "when": "清点笔记", "do": "先计数", "pitfall": "不要猜测", "verify": "核对数量",
            "evidence": {"turn_id": "T5", "tool": "notes_count", "claim": "无记录"},
        }})

    svc.worker.set_llm(reviewing)
    for n in range(1, 6):
        data = turn(n)
        grant.update(task=asyncio.current_task(), payload=data)
        await app.dispatch_event("session.turn", data)
    assert grant["peer"] is False
    assert not svc.backend.staging_list() and svc.backend.count() == 0
