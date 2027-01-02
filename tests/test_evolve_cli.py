"""CLI + SDK wiring for M4b: the manual `consolidate` entry and event routing."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.settings import MemorySettings
from memory_module.store import new_ulid

ROOT = Path(__file__).resolve().parents[1]


def _run(args, env_extra, tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'src'}",
        "MEMORY_DATA_DIR": str(tmp_path),
        "MEMORY_EMBEDDING_DIM": "8",
        **env_extra,
    }
    return subprocess.run(
        [sys.executable, "-m", "memory_module.evolve", *args],
        capture_output=True, text=True, env=env, timeout=60,
    )


def test_consolidate_cli_refuses_when_disabled_and_leaves_no_db(tmp_path):
    result = _run(["consolidate", "--json"], {"MEMORY_EVOLVE_ENABLED": "0"}, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "evolve disabled" in result.stderr
    assert not (tmp_path / "memory.db").exists()


def test_consolidate_cli_runs_and_reports_json(tmp_path):
    result = _run(
        ["consolidate", "--json", "--kind", "manual"],
        {"MEMORY_EVOLVE_ENABLED": "1", "MEMORY_EVOLVE_DAILY_TOKEN_BUDGET": "0"},
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["run_id"] >= 1


def test_build_app_routes_events_through_both_layers(tmp_path, event_sdk):
    from memory_module.server import MemoryService, build_app

    service = MemoryService(
        MemorySettings(data_dir=tmp_path, embedding_dim=8),
        embedder=FakeEmbedding(dim=8),
        evolve=EvolveSettings(enabled=True, daily_token_budget=0),
    )
    app = build_app(service)
    session_id = new_ulid()

    class Granted:
        async def request(self, method, params, *, timeout):
            assert method == "events/subscribe"
            assert params["topics"] == ["session.turn", "session.closed"]
            return {"accepted": params["topics"], "rejected": []}

    async def scenario():
        app._transport = Granted()
        await app._start_event_delivery()
        stored = await app.call_tool(
            "remember",
            {"text": "会话记忆", "scope": "session"},
            context={"session_id": session_id},
        )
        assert stored["ok"] is True
        await app.dispatch_event(
            "session.turn",
            {"session_id": session_id, "turn_id": new_ulid(), "state": "completed",
             "user_text": "以后都用中文回答", "tool_calls": []},
        )
        closed = await app.dispatch_event(
            "session.closed",
            {"session_id": session_id, "closed_at": 1_700_000_000_000, "turns": []},
        )
        await app._stop_event_delivery()
        return closed

    closed = asyncio.run(scenario())
    # M4a's TTL path answered...
    assert closed["handled"] is True
    # ...and M4b ran in the same delivery instead of replacing it.
    assert "evolve" in closed
    service.close()


def test_subscription_off_denied_or_granted_pending_only(tmp_path, event_sdk):
    from uuid import uuid4
    from memory_module.server import MemoryService, build_app

    async def scenario(enabled, allowed):
        calls = []
        generated = []

        async def llm(prompt):
            generated.append(True)
            return json.dumps({
                "name": "organize-notes", "description": "Group notes by subject",
                "when_to_use": "When organizing study notes", "procedure": ["Group related notes"],
                "pitfalls": ["Do not omit undated entries"], "verification": ["Compare note counts"],
            })

        class Link:
            async def request(self, method, params, *, timeout):
                calls.append((method, params))
                if method == "events/subscribe":
                    return {"accepted": params["topics"] if allowed else []}
                assert method == "skill/proposal"
                return {"status": "pending"}

        service = MemoryService(
            MemorySettings(data_dir=tmp_path / f"{enabled}-{allowed}", embedding_dim=8),
            embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=enabled), llm=llm,
        )
        app = build_app(service)
        app._transport = Link()
        sid = uuid4().hex
        try:
            await app._start_event_delivery()
            await asyncio.sleep(0)
            await app.dispatch_event("session.turn", {
                "session_id": sid, "turn_id": uuid4().hex, "state": "completed", "user_text": "以后都用中文回答。",
            })
            turns = [{"state": "completed", "turn_id": uuid4().hex,
                      "tool_calls": [{"tool": "notes_list", "ok": True}, {"tool": "notes_count", "ok": True}]}
                     for _ in range(3)]
            reply = await app.dispatch_event("session.closed", {"session_id": sid, "turns": turns})
            if enabled and allowed:
                assert reply["evolve"]["skill_proposal"]["status"] == "proposed"
                assert [item[0] for item in calls] == ["events/subscribe", "skill/proposal"]
                assert calls[1][1]["derived_from"]["session_id"] == sid
                assert calls[1][1]["action"] == "create"
                assert service.backend.count(layer="session") == 1
                assert service.backend.get_last_consolidate()["kind"] == "startup_backfill"
                assert generated == [True]
            else:
                assert [item[0] for item in calls] == (["events/subscribe"] if enabled else [])
                assert generated == [] and service.backend.count() == 0
                assert service.backend.get_last_consolidate() is None
            assert not (tmp_path / "skills").exists()
        finally:
            await app._stop_event_delivery()
            service.close()

    for enabled, allowed in [(False, False), (True, False), (True, True)]:
        asyncio.run(scenario(enabled, allowed))


def test_live_hot_controls_keep_local_opt_in_and_reauthorize(tmp_path, event_sdk):
    from memory_module.server import MemoryService, build_app

    class Link:
        def __init__(self):
            self.grants = []

        async def request(self, method, params, *, timeout):
            assert method == "events/subscribe"
            self.grants.append(params["topics"])
            return {"accepted": params["topics"]}

    async def scenario(opt_in):
        service = MemoryService(
            MemorySettings(data_dir=tmp_path / str(opt_in), embedding_dim=8),
            embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=opt_in),
        )
        app = build_app(service)
        app._transport = link = Link()
        try:
            await app._start_event_delivery()
            await asyncio.sleep(0)
            cfg = {"evolve_enabled": True, "nudge_interval": 5}
            if not opt_in:
                await app.dispatch_config(1, cfg)
                assert service.worker is None and app._event_task is None
                assert not link.grants
                return

            sid = new_ulid()
            worker = service.worker
            reviewer = worker.pipeline.reviewer
            old_scheduler = app._event_task
            assert old_scheduler is not None and not old_scheduler.done()
            for _ in range(7):
                await app.dispatch_event("session.turn", {
                    "session_id": sid, "turn_id": new_ulid(), "state": "completed",
                    "user_text": "继续", "tool_calls": [],
                })
            assert reviewer.turns_seen(sid) == 7 and len(reviewer.buffered(sid)) == 7
            assert (await app.dispatch_config(1, cfg))["applied"]
            assert reviewer.turns_seen(sid) == 7 and len(reviewer.buffered(sid)) == 5
            assert not (await app.dispatch_config(1, cfg))["applied"]
            assert not (await app.dispatch_config(2, {"nudge_interval": 4}))["applied"]
            assert service.evolve.nudge_interval == 5
            assert app._event_task is old_scheduler and len(link.grants) == 1

            assert (await app.dispatch_config(3, {"evolve_enabled": False}))["applied"]
            assert old_scheduler.cancelled() and app._event_task is None
            assert not app._granted_topics and not worker._counters
            assert reviewer.turns_seen(sid) == 0 and not reviewer.buffered(sid)
            assert service.rpc.evolve is None
            assert not (await app.dispatch_event("session.turn", {"session_id": sid}))["handled"]
            assert (await app.call_tool("remember", {"text": "chapter 2"}))["ok"]

            assert (await app.dispatch_config(4, cfg))["applied"]
            assert len(link.grants) == 2 and app._granted_topics
            assert app._event_task is not None and app._event_task is not old_scheduler
            assert service.rpc.evolve.enabled
        finally:
            await app._stop_event_delivery()
            service.close()

    asyncio.run(scenario(False))
    asyncio.run(scenario(True))


@pytest.mark.parametrize("missing", [
    "on_event", "on_config", "subscribe_events", "set_event_delivery_enabled", "propose_skill",
    "_start_event_delivery", "_stop_event_delivery",
])
async def test_legacy_event_sdk_keeps_memory_working_without_evolution(
    tmp_path, monkeypatch, caplog, sdk, missing,
):
    """Exercise the actual 0.2.0+b01 fallback and incomplete SDK upgrades."""
    from memory_module.evolve.revision_sync import KEY
    from memory_module.evolve.session_policy import LIMITS
    from memory_module.server import MemoryService, build_app

    monkeypatch.delattr(sdk.ModuleApp, missing, raising=False)
    monkeypatch.setenv("MEMORY_EVOLVE_ACTIVE_REVISIONS", "1")
    monkeypatch.setenv("MEMORY_EVOLVE_SESSION_POLICY", "1")
    service = MemoryService(
        MemorySettings(data_dir=tmp_path, embedding_dim=8),
        embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True), llm=object(),
    )
    try:
        app = build_app(service)
        assert "SDK lacks authorized event delivery" in caplog.text
        assert not app.check()
        config = app.manifest()["capabilities"]["config"]["properties"]
        assert not (config.keys() & (set(LIMITS) | {KEY}))
        assert not (await app.dispatch_config(1, {"evolve_enabled": True}))["applied"]
        await app.dispatch_event("session.closed", {"session_id": new_ulid(), "turns": []})
        await app._stop_event_delivery()
        assert service.worker is None and service.llm is None
        assert not service.config_values
        assert (await app.dispatch_rpc("memory/admin_stats", {}))["evolve"] is None
        saved = await app.call_tool("remember", {"text": "兼容旧版 SDK"})
        assert saved["ok"]
        found = await app.call_tool("recall", {"query": "旧版"})
        assert found["result"]["items"][0]["id"] == saved["result"]["id"]
    finally:
        service.close()


def test_legacy_runtime_does_not_construct_worker_or_model(tmp_path, monkeypatch, sdk):
    from memory_module import server

    monkeypatch.delattr(sdk.ModuleApp, "subscribe_events", raising=False)
    monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_EVOLVE_ENABLED", "1")
    monkeypatch.setenv("MEMORY_EVOLVE_LLM_BASE_URL", "https://unused.invalid")
    monkeypatch.setattr(server, "OpenAICompatLLM", lambda **kw: pytest.fail("model constructed"))
    monkeypatch.setattr(server, "EvolveWorker", lambda *a, **kw: pytest.fail("worker constructed"))
    service = server._runtime_service()
    try:
        assert not service.evolve.enabled
        assert not server.build_app(service).check()
    finally:
        service.close()
