"""C-01 loopback only. No external upstream, tool invocation or real model."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import uvicorn

from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.server import MemoryService, build_app
from memory_module.settings import MemorySettings
from memory_module.store import MemoryRecord, storage_session_id
from vade.__main__ import build_module_crypto
from vade.app import App, install_components, make_rpc_handler
from vade.config import load_config
from vade.session.models import Event, Session, Turn, TurnState, new_id
from vade.transport.server import CoreApp
from vade_sdk.transport import fingerprint_of, load_or_create_key, serve

from check_core_lifecycle import HOST, MODULE_ID, wait_for


class ObservedMemory(MemoryService):
    """Observe consumer results, not just Core socket sends."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closed = {}

    async def handle_event_async(self, topic, payload=None):
        result = await super().handle_event_async(topic, payload)
        if topic == "session.closed":
            self.closed[payload["session_id"]] = result["evolve"]
        return result

    def handle_event(self, topic, payload=None):
        result = super().handle_event(topic, payload)
        if topic == "session.closed":
            self.closed[payload["session_id"]] = {"status": "storage-only"}
        return result


async def check(root):
    key = root / "test.key"
    _, public = load_or_create_key(key)
    fp = fingerprint_of(public)
    pin = f"{MODULE_ID}#main@{hashlib.sha256(public).hexdigest()}"
    os.environ.update(MEMORY_EVOLVE_SESSION_POLICY="1", VADE_MEMORY_POLICY_PEER=pin.replace("#main@", "#twin@"))
    data = root / "core"
    data.mkdir()
    config = root / "core.toml"
    config.write_text(
        f'[core]\nlisten="{HOST}:8765"\ndata_dir={json.dumps(str(data))}\nlog_level="warning"\n'
        f'[evolve]\nenabled=true\nallow_transcript=true\nallowlist=["{MODULE_ID}:{fp}"]\n'
        'flush_min_turns=6\nsession_char_limit=4200\n',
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
    summaries = []

    async def fixture(_):
        summaries.append("summary")
        return json.dumps({"summary": "摘" * 100})

    service = ObservedMemory(
        MemorySettings(data_dir=root / "memory", embedding_dim=8), embedder=FakeEmbedding(dim=8),
        evolve=EvolveSettings(enabled=True), llm=fixture,
    )
    module = build_app(service)
    os.environ.update(MODULE_KEY_PATH=str(key), CORE_PUBLIC_KEY=app.identity.public_key.hex())
    server_task = asyncio.create_task(server.serve())
    module_task = None
    try:
        await wait_for(lambda: server.started, server_task)
        port = server.servers[0].sockets[0].getsockname()[1]
        module_task = asyncio.create_task(serve(module, f"ws://{HOST}:{port}"))
        granted = lambda: module._granted_topics == {"session.closed", "session.turn"}
        await wait_for(granted, module_task)
        bus = app.event_bus
        ledger = service.worker.pipeline.token_budget

        async def close(n, *, chars=0, disabled=False):
            sid = new_id()
            bus.store.create_session(Session(id=sid, created_at=int(time.time() * 1000)))
            if chars:
                row_id = service.backend.put(MemoryRecord(
                    "", "session", "", storage_session_id(sid), "文" * chars, embedding=[1.0] * 8,
                ))
            for _ in range(n):
                turn = Turn(id=new_id(), session_id=sid, state=TurnState.COMPLETED, tool_calls=())
                events = [Event(sid, 0, t, {"turn_id": turn.id}) for t in ("turn.queued", "turn.completed")]
                bus.store.append_sequenced(sid, [], events, turns=[turn])
            assert bus.emit_closed(sid) == (0 if disabled else 1)
            await bus.drain()
            if disabled:
                assert sid not in service.closed
                return sid
            await wait_for(lambda: sid in service.closed, module_task)
            if chars:
                assert service.backend.get(row_id).text == "文" * chars
            return service.closed[sid]

        assert (await close(6))["status"] == "storage-only" and not summaries
        print("PASS: other instance pin cannot supply limits")
        os.environ["VADE_MEMORY_POLICY_PEER"] = pin
        assert (await close(6))["summary_chars"] == 100 and len(summaries) == 1
        print("PASS: granted original 6-turn close invokes local summary fixture")

        # Temporary in-memory config change; not a claim of C-16 PUT or ACK.
        app.admin.set_live("evolve.flush_min_turns", 8)
        app.admin.set_live("evolve.session_char_limit", 600)
        assert (await close(7))["status"] == "skipped" and len(summaries) == 1
        assert (await close(8, chars=500))["summary_chars"] == 100
        assert (await close(8, chars=501))["summary_chars"] == 0
        assert len(summaries) == 3
        print("PASS: 7 skipped; 8 accepted; 500+100 fits, 501+100 refused, user rows intact")

        app.admin.set_live("evolve.enabled", False)
        assert app.admin.apply_hot("evolve.enabled", False)
        await wait_for(lambda: not module._granted_topics, module_task)
        sid = await close(8, disabled=True)
        app.admin.set_live("evolve.flush_min_turns", 2)
        app.admin.set_live("evolve.session_char_limit", 20_000)
        app.admin.set_live("evolve.enabled", True)
        assert app.admin.apply_hot("evolve.enabled", True)
        await wait_for(granted, module_task)
        assert (await close(6))["status"] == "skipped"
        assert sid not in service.closed and len(summaries) == 3
        print("PASS: disable prevented delivery; new grant neither replayed nor widened")

        old = module._transport
        await old.close()
        await wait_for(lambda: module._transport is not old and granted(), module_task)
        assert (await close(8, chars=501))["summary_chars"] == 0 and len(summaries) == 4
        app.admin.set_live("evolve.flush_min_turns", 9)
        assert (await close(8))["status"] == "skipped"
        assert len(summaries) == 4 and service.worker.pipeline.token_budget is ledger
        print("PASS: new authenticated link retained stricter caps, tightened to 9, same ledger")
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
        asyncio.run(check(root))
