"""Synthetic RFC-0018 notifications and the actual summary and SQLite gates."""
import asyncio
from importlib.util import find_spec

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.session_policy import LIMITS
from memory_module.server import MemoryService, SUBSCRIPTIONS, build_app
from memory_module.settings import MemorySettings
from memory_module.store import MemoryRecord, new_ulid

if find_spec("vade_sdk") is None:
    pytest.skip("requires the optional Vade SDK", allow_module_level=True)

from vade_sdk import transport


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_EVOLVE_SESSION_POLICY", "1")
    store = MemoryService(MemorySettings(data_dir=tmp_path, embedding_dim=8),
                          embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True))
    yield store
    store.close()


def module(service):
    if not hasattr(transport, "in_live_config_grant"):
        pytest.skip("requires SDK config-grant provenance; old SDK leaves live mode disabled")
    app = build_app(service)
    link = transport.Client(app, "", None, None)
    app._transport = link
    app._granted_topics = frozenset(SUBSCRIPTIONS)
    return app, link


PAIR = {"flush_min_turns": 8, "session_char_limit": 600}


def queue(link, revision, values):
    link._dispatch({"method": "module/config", "params": {"revision": revision, "values": values}})


async def send(link, revision, values):
    queue(link, revision, values)
    await asyncio.gather(*link._tasks)


def record(sid, text, source="evolve"):
    return MemoryRecord("", "session", "", sid, text, source=source, embedding=[1.0] * 8)


def effective(service):
    pipeline = service.worker.pipeline
    return pipeline.summarizer.settings.flush_min_turns, pipeline.write_limit


@pytest.mark.parametrize("reason", ["old-sdk", "disabled", "not-opted"])
def test_no_implicitly_managed_worker(service, monkeypatch, reason):
    if reason == "old-sdk":
        monkeypatch.delattr(transport, "in_live_config_grant", raising=False)
    elif reason == "disabled":
        service.worker = None
    else:
        monkeypatch.delenv("MEMORY_EVOLVE_SESSION_POLICY")
    props = build_app(service).manifest()["capabilities"]["config"]["properties"]
    assert not props.keys() & LIMITS.keys()


@pytest.mark.parametrize("reason", [
    "partial", "bad-bool", "bad-size", "bad-turns", "mixed", "direct", "old-link",
    "revoked-grant", "draining", "no-topic", "grant-replaced", "wrong-generation",
])
async def test_denied_or_invalid_changes_neither_consumer(service, reason):
    app, link = module(service)
    values = {**PAIR}
    if reason == "partial":
        del values["session_char_limit"]
    elif reason == "bad-bool":
        values["flush_min_turns"] = True
    elif reason == "bad-size":
        values["session_char_limit"] = 599
    elif reason == "bad-turns":
        values["flush_min_turns"] = 21
    elif reason == "mixed":
        values["nudge_interval"] = 15
    elif reason == "old-link":
        app._transport = transport.Client(app, "", None, None)
    elif reason == "draining":
        app.begin_drain(50)
    elif reason == "no-topic":
        app._granted_topics = frozenset({"session.closed"})
    if reason == "direct":
        await app.dispatch_config(2, values)
    else:
        queue(link, 2, values)
        if reason in {"grant-replaced", "revoked-grant"}:
            await app._stop_event_delivery()
            if reason == "grant-replaced":
                app._granted_topics = frozenset(SUBSCRIPTIONS)
        elif reason == "wrong-generation":
            app._subscription_generation += 1
        await asyncio.gather(*link._tasks)
    assert effective(service) == (6, 4200)
    assert not service.config_values.keys() & LIMITS.keys()


async def test_grant_replay_revocation_reconnect_never_relax_or_reset(service):
    app, link = module(service)
    ledger = service.worker.pipeline.token_budget
    assert ledger.try_spend(25)
    await send(link, 3, PAIR)
    assert effective(service) == (8, 600)
    await send(link, 2, dict(PAIR, flush_min_turns=10))
    await send(link, 3, dict(PAIR, flush_min_turns=11))
    await send(link, 3, PAIR)
    assert effective(service) == (8, 600)
    await send(link, 4, {"flush_min_turns": 2, "session_char_limit": 20_000})
    assert effective(service) == (8, 600)
    await send(link, 5, {"nudge_interval": 12})
    assert service.worker.pipeline.reviewer.settings.nudge_interval == 12
    assert effective(service) == (8, 600)
    await send(link, 6, dict(PAIR, evolve_enabled=False))
    assert not app._granted_topics
    await send(link, 7, dict(PAIR, flush_min_turns=13))
    assert effective(service) == (8, 600)
    app._transport = None
    await app._stop_event_delivery()
    app._transport = new = transport.Client(app, "", None, None)
    app._granted_topics = frozenset(SUBSCRIPTIONS)
    service.apply_config(1, {"evolve_enabled": True})
    await send(link, 20, dict(PAIR, flush_min_turns=14))
    assert effective(service) == (8, 600)
    await send(new, 1, {"flush_min_turns": 9, "session_char_limit": 20_000})
    assert effective(service) == (9, 600)
    assert ledger is service.worker.pipeline.token_budget and ledger.spent == 25


async def test_summary_trigger_uses_new_floor_at_next_close(service):
    app, link = module(service)
    calls = []

    async def fixture(prompt):
        calls.append("summary")
        return '{"summary":"verified"}'

    async def close(count):
        return await app.dispatch_event("session.closed", {
            "session_id": new_ulid(), "turns": [
                {"turn_id": new_ulid(), "state": "completed"} for _ in range(count)
            ],
        })

    service.worker.set_llm(fixture)
    assert "evolve" not in await close(8)  # Storage bookkeeping only until authorized.
    await send(link, 1, PAIR)
    assert (await close(7))["evolve"]["status"] == "skipped"
    assert not calls
    assert (await close(8))["evolve"]["status"] == "ok"
    assert calls == ["summary"]
    await app._stop_event_delivery()
    app._granted_topics = frozenset(SUBSCRIPTIONS)
    assert "evolve" not in await close(8)
    assert calls == ["summary"]


async def test_aggregate_gate_recovery_and_user_rows(service):
    _, link = module(service)
    db = service.backend
    sid = new_ulid()
    user = db.put(record(sid, "中" * 400, source="user"))
    older = db.put_evolved(record(sid, "前" * 201))
    await send(link, 1, PAIR)
    assert db.get(older) and db.get(user)  # updating a policy never archives rows
    with pytest.raises(MemoryFailure) as result:
        db.put_evolved(record(sid, "超" * 201))
    assert result.value.code == "MEMORY_FULL"
    assert db.get(older) and db.get(user)
    # Exact fit after the existing one-retry AC-65 recovery.
    new = db.put_evolved(record(sid, "后" * 200))
    assert db.get(new) and db.get(user) and db.get(older) is None
    assert db.get(older, include_deleted=True).deleted_at is not None
    assert db.put(record(sid, "追加", source="user"))
    assert service.settings.session_inject_char_limit == 4200


async def test_stricter_local_config_survives_remote_limits(service):
    _, link = module(service)
    await send(link, 1, {"flush_min_turns": 2, "session_char_limit": 20_000})
    assert effective(service) == (6, 4200)
    await send(link, 2, {"flush_min_turns": 8, "session_char_limit": 1500})
    assert effective(service) == (8, 1500)
    await send(link, 3, {"flush_min_turns": 6, "session_char_limit": 600})
    assert effective(service) == (8, 600)


async def test_mixed_envelope_cannot_make_an_ac25_hint_valid(service, monkeypatch):
    from memory_module.evolve.revision_sync import CloseRevisions, KEY

    monkeypatch.setenv("MEMORY_EVOLVE_ACTIVE_REVISIONS", "1")
    received = []
    monkeypatch.setattr(CloseRevisions, "receive", lambda *_: received.append(True))
    _, link = module(service)
    await send(link, 1, {**PAIR, KEY: "{}"})
    assert not received and effective(service) == (6, 4200)
