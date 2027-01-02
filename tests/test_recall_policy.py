"""Restricted read caps do not grant an event subscription or touch stored records."""
import json

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.recall_policy import FIELDS, RecallPolicy
from memory_module.server import MemoryService, build_app, main
from memory_module.settings import MemorySettings


class Link:
    pass


@pytest.fixture
def service(tmp_path):
    store = MemoryService(MemorySettings(data_dir=tmp_path, embedding_dim=8),
                          embedder=FakeEmbedding(dim=8))
    yield store
    store.close()


def snapshot(k=2, budget=300):
    return {"recall_k_max": k, "recall_unit_limit": budget}


@pytest.mark.parametrize("key", FIELDS)
@pytest.mark.parametrize("bad", [True, False, 0, -1, 2001, None, "2", 2.0, "missing"])
def test_invalid_snapshots_never_become_ready(service, key, bad):
    policy, link = RecallPolicy(service), Link()
    values = snapshot()
    if bad == "missing":
        del values[key]
    else:
        values[key] = bad
    before = service.settings
    assert not policy.receive(link, 1, values) and not policy.ready(link)
    assert service.settings is before and service.rpc.settings is before and service.tools.settings is before


def test_monotone_complete_snapshot_only_and_no_rebuild(service):
    policy, current, fresh = RecallPolicy(service), Link(), Link()
    db, embed = service.backend, service.embedder
    for revision in (0, True, -1, 1.0):
        assert not policy.receive(current, revision, snapshot())
    assert not policy.receive(current, 2, {**snapshot(), "evolve_enabled": True})
    assert not policy.ready(current) and not policy.ready(None)
    assert policy.receive(current, 2, snapshot())
    assert policy.ready(current) and not policy.ready(fresh)
    assert not policy.receive(current, 1, snapshot(k=1))
    assert not policy.receive(current, 2, snapshot(k=1))
    assert not policy.receive(fresh, 1, snapshot(k=20, budget=2000))
    assert policy.ready(fresh) and not policy.ready(current)
    assert service.settings.recall_k_max == 2 and service.settings.recall_token_limit == 300
    assert policy.receive(fresh, 2, snapshot(k=1, budget=200))
    assert service.settings is service.tools.settings is service.rpc.settings
    assert service.backend is db and service.embedder is embed and not service.worker
    assert service.config_revision == 0 and service.config_values == {}


def test_default_and_explicit_valid_k_clip_to_current_lower_cap_without_changing_rows(service):
    policy, link = RecallPolicy(service), Link()
    assert policy.receive(link, 1, snapshot(k=2, budget=800))
    for i in range(7):
        service.call_tool("remember", {"text": f"本地记录 {i}"})
    assert service.call_tool("recall", {"query": "记录"})["count"] == 2
    assert service.call_tool("recall", {"query": "记录", "k": 20})["count"] == 2
    assert service.tools.recall("记录", k=1)["count"] == 1
    assert policy.receive(link, 2, snapshot(k=1, budget=200))
    assert service.tools.recall("记录")["count"] == 1
    for invalid in (0, 21, True, "1", 1.5):
        with pytest.raises(MemoryFailure) as e:
            service.tools.recall("记录", k=invalid)
        assert e.value.code == "INVALID_ARGUMENT"
    assert service.backend.count() == 7
    row = service.call_tool("remember", {"text": "甲" * 1500, "namespace": "agent:long"})
    found = service.call_tool("recall", {"query": "甲", "namespace": "agent:long"})
    assert found["count"] == 1 and found["items"][0]["text"].endswith("…")
    assert len(json.dumps(found, ensure_ascii=False).encode("utf-8")) <= 200
    assert len(service.backend.get(row["id"]).text) == 1500


def test_standalone_uses_only_local_cap_even_when_live_mode_is_selected(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_RECALL_K_MAX", "1")
    monkeypatch.setenv("MEMORY_RECALL_POLICY", "1")
    for i in range(3):
        assert main(["--standalone", "remember", "--args", json.dumps({"text": f"note {i}"})]) == 0
        capsys.readouterr()
    assert main(["--standalone", "recall", "--args", '{"query":"note"}']) == 0
    assert json.loads(capsys.readouterr().out)["result"]["count"] == 1


@pytest.mark.parametrize("mode", ["default", "enabled", "unsupported"])
async def test_ordinary_read_policy_ignores_direct_dispatch_and_never_subscribes(
    service, monkeypatch, capsys, mode,
):
    transport = pytest.importorskip("vade_sdk.transport")
    monkeypatch.setenv("MEMORY_RECALL_POLICY", "0" if mode == "default" else "1")
    monkeypatch.delenv("MEMORY_EVOLVE_ENABLED", raising=False)
    if mode == "unsupported":
        monkeypatch.delattr(transport, "in_authenticated_config", raising=False)
    supported = mode == "enabled" and callable(getattr(transport, "in_authenticated_config", None))
    app = build_app(service)
    assert main(["--check"]) == 0
    props = app.manifest()["capabilities"]["config"]["properties"]
    assert json.loads(capsys.readouterr().out)["capabilities"]["config"]["properties"] == props
    assert props.keys() & FIELDS.keys() == (FIELDS.keys() if supported else set())
    assert not getattr(app, "_requested_topics", None) and not getattr(app, "_granted_topics", None)
    assert not (await app.dispatch_config(3, snapshot()))["applied"]
    assert not (await app.dispatch_config(4, dict(snapshot(), evolve_enabled=True)))["applied"]
    assert not service.worker and service.settings.recall_k_max == 20
    assert not service.config_values
    assert (await app.call_tool("remember", {"text": "local"}))["ok"]
    recalled = await app.call_tool("recall", {"query": "local"})
    if mode == "default":
        assert recalled["ok"] and recalled["result"]["count"] == 1
    else:
        assert not recalled["ok"] and recalled["error"]["code"] == "UNAVAILABLE"
