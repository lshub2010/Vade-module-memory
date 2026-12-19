"""Real C-01 loopback: Core, Python SDK and Memory with local, synthetic data only.

Run as a script in a development environment with the Core package, its
compiled protocol binding, the Python SDK and memory_module on PYTHONPATH.
Uses ephemeral keys, isolated directories and no configured upstream provider.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn

from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.server import MemoryService, build_app
from memory_module.settings import MemorySettings
from vade.__main__ import build_module_crypto
from vade.app import App, install_components, make_rpc_handler
from vade.config import load_config
from vade.memory.adapter import MemoryAdapter
from vade.session.models import Event, Session, Turn, TurnState, new_id
from vade.transport.server import CoreApp
from vade_sdk.transport import fingerprint_of, load_or_create_key, serve

HOST = "127.0.0.1"
MODULE_ID = "com.example.memory"
NAME = "organize-notes"


async def mock_llm(prompt):
    assert NAME not in prompt, "the revision feed must not enter model input"
    return json.dumps({
        "name": NAME, "description": "Group notes by subject",
        "when_to_use": "When organizing study notes", "procedure": ["Group related notes"],
        "pitfalls": ["Do not omit undated entries"], "verification": ["Compare note counts"],
    })


async def wait_for(condition, task):
    deadline = time.monotonic() + 8
    while not condition():
        if task.done():
            raise RuntimeError(f"server exited early: {task.result()}")
        if time.monotonic() >= deadline:
            raise TimeoutError("local lifecycle timed out")
        await asyncio.sleep(0.02)


def add_turns(store, sid):
    for _ in range(3):
        turn = Turn(
            id=new_id(), session_id=sid, state=TurnState.COMPLETED,
            tool_calls=({"tool": "notes_list", "ok": True}, {"tool": "notes_count", "ok": True}),
        )
        events = [
            Event(sid, 0, topic, {"turn_id": turn.id}) for topic in ("turn.queued", "turn.completed")
        ]
        store.append_sequenced(sid, [], events, turns=[turn])


class ObservedMemory(MemoryService):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = []

    async def handle_event_async(self, topic, payload=None):
        self.events.append((topic, payload["session_id"]))
        return await super().handle_event_async(topic, payload)


async def check(root: Path, *, revision_fixture=False):
    key = root / "memory.key"
    _, public = load_or_create_key(key)
    fp = fingerprint_of(public)
    if revision_fixture:
        os.environ.update(
            VADE_ACTIVE_REVISION_PEER=f"{MODULE_ID}#main@{hashlib.sha256(public).hexdigest()}",
            VADE_ACTIVE_REVISION_NAMES=NAME,
            MEMORY_EVOLVE_ACTIVE_REVISIONS="1",
        )
    data = root / "core"
    data.mkdir()
    config = root / "core.toml"
    config.write_text(
        f'[core]\nlisten="{HOST}:8765"\ndata_dir={json.dumps(str(data))}\nlog_level="warning"\n'
        f'[evolve]\nenabled=true\nallow_transcript=true\nallowlist=["{MODULE_ID}:{fp}"]\n',
        encoding="utf-8",
    )
    app = App(load_config(toml_path=str(config)))
    await app.startup()
    install_components(app, strict=False)
    app.whitelist.add(MODULE_ID, "main", fp, public_key=public)
    core = CoreApp(
        config=app.config, identity=app.identity, registry=app.registry, pairing=app.pairing,
        whitelist=app.whitelist, make_crypto=build_module_crypto(app), on_rpc=make_rpc_handler(app),
        data_dir=data, policy_mode="default",
    )
    server = uvicorn.Server(
        uvicorn.Config(core, host=HOST, port=0, log_level="warning", proxy_headers=False)
    )
    service = ObservedMemory(
        MemorySettings(data_dir=root / "memory", embedding_dim=8),
        embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True), llm=mock_llm,
    )
    module = build_app(service)
    os.environ.update(MODULE_KEY_PATH=str(key), CORE_PUBLIC_KEY=app.identity.public_key.hex())
    server_task = asyncio.create_task(server.serve())
    module_task = None
    try:
        await wait_for(lambda: server.started, server_task)
        port = server.servers[0].sockets[0].getsockname()[1]
        module_task = asyncio.create_task(serve(module, f"ws://{HOST}:{port}"))
        await wait_for(lambda: module._granted_topics == {"session.closed", "session.turn"}, module_task)
        print("PASS: pinned registration and explicit event grants")
        sid = new_id()
        assert len(sid) == 32
        bus = app.event_bus
        bus.store.create_session(Session(id=sid, created_at=int(time.time() * 1000)))
        result = await app.router.call(
            f"{MODULE_ID}/remember", {"text": "group notes", "scope": "session"}, session_id=sid,
        )
        assert result.ok, result.code
        adapter = MemoryAdapter(app)
        rows = await adapter.read_session(sid)
        assert len(rows) == 1 and rows[0].text == "group notes", rows
        assert not await adapter.read_session(new_id())
        print("PASS: Core-generated session, injected tool call, private RPC and session isolation")
        add_turns(bus.store, sid)
        assert bus.emit_closed(sid) == 1
        await bus.drain()
        proposals = app.skill_proposals
        await wait_for(lambda: proposals.state(NAME) == "pending", module_task)
        meta = json.loads((proposals.pending_root / NAME / "meta.json").read_text(encoding="utf-8"))
        assert meta["derived_from"]["session_id"] == sid
        assert not (proposals.skills_dir / NAME).exists()
        accepted = [("session.turn", sid)] * 3 + [("session.closed", sid)]
        assert service.events == accepted
        print("PASS: ordered turns and close -> pending proposal only; no install")

        if revision_fixture:
            assert meta["action"] == "create"
            assert "active_skill_revisions" not in service.config_values
            # The existing pending file is NOT promoted. Supply a separate,
            # read-only C-11 metadata fixture instead of approving anything.
            state = SimpleNamespace(name=NAME, revision=4, status="active", available=True)
            loader = app.skill_loader
            assert proposals.loader is loader
            getter = loader.get
            assert getter(NAME) is None

            def existing(name, *, include_pending=False):
                if name == NAME and not include_pending:
                    return state
                return getter(name, include_pending=include_pending)

            sid3 = new_id()
            bus.store.create_session(Session(id=sid3, created_at=int(time.time() * 1000)))
            add_turns(bus.store, sid3)
            path = proposals.pending_root / NAME / "meta.json"
            with patch.object(loader, "get", side_effect=existing):
                assert bus.emit_closed(sid3) == 1
                await bus.drain()
                await wait_for(lambda: json.loads(path.read_text())["derived_from"]["session_id"] == sid3,
                               module_task)
            updated = json.loads(path.read_text())
            assert updated["action"] == "patch" and updated["base_revision"] == 4
            assert updated["status"] == "pending" and getter(NAME) is None
            assert not (proposals.skills_dir / NAME).exists()
            assert "active_skill_revisions" not in service.config_values
            accepted += [("session.turn", sid3)] * 3 + [("session.closed", sid3)]
            assert service.events == accepted
            print("PASS: synthetic active revision 4 -> patch pending; no approval or execution")

        scheduler = module._event_task
        assert scheduler is not None and not scheduler.done()
        for interval in (5, 10):
            app.admin.set_live("evolve.nudge_interval", interval)
            assert app.admin.apply_hot("evolve.nudge_interval", interval)
            await wait_for(lambda: service.worker.pipeline.reviewer.settings.nudge_interval == interval, module_task)
        assert module._event_task is scheduler
        print("PASS: live nudge interval 5 -> 10 without restarting the scheduler")
        app.admin.set_live("evolve.enabled", False)
        assert app.admin.apply_hot("evolve.enabled", False)
        sid2 = new_id()
        bus.store.create_session(Session(id=sid2, created_at=int(time.time() * 1000)))
        add_turns(bus.store, sid2)
        assert bus.pump(sid2) == 0
        assert bus.emit_closed(sid2) == 0
        await bus.drain()
        assert not bus.table.subscribers("session.closed")
        assert service.events == accepted
        await wait_for(lambda: module._event_task is None, module_task)
        assert scheduler.cancelled() and not module._granted_topics
        assert len(await adapter.read_session(sid)) == 1
        print("PASS: hot disable stops events and scheduler; stored memories stay available")
        app.admin.set_live("evolve.enabled", True)
        assert app.admin.apply_hot("evolve.enabled", True)
        await wait_for(lambda: module._granted_topics == {"session.closed", "session.turn"}, module_task)
        assert bus.table.subscribers("session.closed") and module._event_task is not scheduler
        assert module._event_task is not None and not module._event_task.done()
        assert service.events == accepted
        print("PASS: re-enabled with fresh grants only, no replay while disabled")
    finally:
        module.request_stop()
        try:
            if module_task:
                await asyncio.wait_for(module_task, timeout=5)
        finally:
            server.should_exit = True
            await asyncio.wait_for(server_task, timeout=5)
            service.close()
            await app.shutdown()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        os.chdir(root)
        for key in tuple(os.environ):
            if key not in {"PATH", "VADE_PROTOCOL_PY", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"}:
                os.environ.pop(key)
        os.environ["HOME"] = str(root)
        parser = argparse.ArgumentParser()
        parser.add_argument("--revision-fixture", action="store_true")
        asyncio.run(check(root, revision_fixture=parser.parse_args().revision_fixture))
