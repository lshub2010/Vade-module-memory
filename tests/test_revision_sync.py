"""AC-25 metadata is opt-in, transient, non-enumerable and never model input."""
import asyncio
from importlib.util import find_spec
import json

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.evolve.config import EvolveSettings
from memory_module.evolve.revision_sync import KEY, CloseRevisions
from memory_module.server import MemoryService, build_app
from memory_module.settings import MemorySettings
from memory_module.store import new_ulid


@pytest.mark.parametrize("raw", [
    None, [], "[]", "null", "{}", '{"x":9}', '{"organize-notes":-1}', '{"organize-notes":1.2}',
    '{"organize-notes":true}', '{"organize-notes":4,"organize-notes":77}', '{"NOTES":4}',
    '{"organize-notes":{"revision":2}}', '{"organize-notes":9223372036854775808}',
    " " * 4097, json.dumps({f"note-{i}": i for i in range(65)}),
])
def test_strict_subset_and_no_stale_fallback(raw):
    hint = CloseRevisions()
    assert hint.receive(1, '{"organize-notes":4}')
    if raw == "{}":
        assert hint.receive(2, raw)
        with hint.bind_close():
            assert hint.catalog() == ()
        return
    assert not hint.receive(2, raw)
    with hint.bind_close(), pytest.raises(LookupError):
        hint.catalog()


def test_one_use_expiry_revocation_and_fresh_link():
    now = [0.0]
    hint = CloseRevisions(clock=lambda: now[0])
    data = '{"organize-notes":4}'
    assert hint.receive(1, data)
    with pytest.raises(LookupError):
        hint.catalog()
    with hint.bind_close():
        assert hint.catalog() == ({"name": "organize-notes", "revision": 4},)
    with hint.bind_close(), pytest.raises(LookupError):
        hint.catalog()
    assert not hint.receive(1, data)
    assert hint.receive(2, data)
    with hint.bind_close(), pytest.raises(LookupError):
        now[0] = 5
        hint.catalog()
    assert hint.receive(3, data)
    with hint.bind_close(), pytest.raises(LookupError):
        hint.clear()
        hint.catalog()
    assert not hint.receive(2, data)
    hint.clear(disconnected=True)
    assert hint.receive(1, "{}")


def test_memory_requires_both_opt_ins_and_existing_authorization(tmp_path, monkeypatch):
    if find_spec("vade_sdk") is None:
        pytest.skip("requires the optional Vade SDK")

    async def scenario(local, revisions, granted):
        if revisions:
            monkeypatch.setenv("MEMORY_EVOLVE_ACTIVE_REVISIONS", "1")
        else:
            monkeypatch.delenv("MEMORY_EVOLVE_ACTIVE_REVISIONS", raising=False)
        calls = []
        model_calls = []

        async def llm(prompt):
            assert "organize-notes" not in prompt and "private-name" not in prompt
            model_calls.append(True)
            return json.dumps({
                "name": "organize-notes", "description": "Group notes by subject",
                "when_to_use": "When organizing study notes", "procedure": ["Group related notes"],
                "pitfalls": ["Keep undated entries"], "verification": ["Compare note counts"],
            })

        class Link:
            async def request(self, method, params, *, timeout):
                if method == "events/subscribe":
                    return {"accepted": params["topics"] if granted else []}
                assert method == "skill/proposal"
                calls.append(params)
                return {"status": "pending"}

        svc = MemoryService(
            MemorySettings(data_dir=tmp_path/new_ulid(), embedding_dim=8),
            embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=local), llm=llm,
        )
        app = build_app(svc)
        assert (KEY in app.manifest()["capabilities"]["config"]["properties"]) is (local and revisions)
        app._transport = Link()
        values = {KEY: '{"organize-notes":4,"private-name":8}'}
        turns = [{"turn_id": new_ulid(), "state": "completed",
                  "tool_calls": [{"tool": "notes_list", "ok": True}, {"tool": "notes_count", "ok": True}]}
                 for _ in range(3)]
        try:
            assert not (await app.dispatch_config(1, values))["applied"]
            await app._start_event_delivery()
            await asyncio.sleep(0)
            accepted = local and revisions and granted
            assert (await app.dispatch_config(2, values))["applied"] is accepted
            assert KEY not in svc.config_values
            if not accepted:
                assert not calls and not model_calls
                return
            for _ in range(2):
                await app.dispatch_event("session.closed", {"session_id": new_ulid(), "turns": turns})
            assert len(calls) == len(model_calls) == 1
            assert calls[0]["action"] == "patch" and calls[0]["base_revision"] == 4
            assert (await app.dispatch_config(3, values))["applied"]
            await app.dispatch_config(4, {"evolve_enabled": False})
            await app.dispatch_config(5, {"evolve_enabled": True})
            await app.dispatch_event("session.closed", {"session_id": new_ulid(), "turns": turns})
            assert len(calls) == len(model_calls) == 1
        finally:
            await app._stop_event_delivery()
            svc.close()

    for args in [(False, True, True), (True, False, True), (True, True, False), (True, True, True)]:
        asyncio.run(scenario(*args))
