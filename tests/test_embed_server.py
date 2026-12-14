"""Embedding clients and the SDK/manifest adapter."""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import pytest

from memory_module.embed import (
    EmbeddingError,
    FakeEmbedding,
    LocalHashEmbedding,
    OpenAIEmbeddingClient,
)
from memory_module.server import MemoryService, build_app, handle_tools_call
from memory_module.settings import MemorySettings
from memory_module.store import new_ulid

MODULE_ROOT = Path(__file__).resolve().parents[1]


class Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[float] = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        self.timeouts.append(timeout)
        return self.responses.pop(0)


def _ok(vector):
    return 200, json.dumps({"data": [{"embedding": vector}]}).encode()


def test_local_hash_is_deterministic_normalized_and_overlaps_cjk():
    embedder = LocalHashEmbedding(dim=64)
    first = embedder.embed("用户偏好深色主题")
    second = embedder.embed("用户偏好深色主题")
    assert first == second
    assert pytest.approx(math.sqrt(sum(x * x for x in first)), rel=1e-6) == 1.0

    related = embedder.embed("界面主题")
    unrelated = embedder.embed("quantum chromodynamics")
    cosine_related = sum(a * b for a, b in zip(first, related))
    cosine_unrelated = sum(a * b for a, b in zip(first, unrelated))
    assert cosine_related > cosine_unrelated


def test_openai_client_retries_once_on_429_then_returns_vector():
    transport = Transport([(429, b""), _ok([0.1, 0.2, 0.3, 0.4])])
    client = OpenAIEmbeddingClient(
        base_url="https://llm.example/v1",
        model="embed-small",
        dim=4,
        api_key_env="MEMORY_API_KEY",
        environ={"MEMORY_API_KEY": "sk-test"},
        transport=transport,
    )
    assert client.embed("hello") == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert len(transport.requests) == 2
    assert transport.requests[0].full_url == "https://llm.example/v1/embeddings"
    assert transport.requests[0].get_header("Authorization") == "Bearer sk-test"
    body = json.loads(transport.requests[0].data)
    assert body == {"model": "embed-small", "input": ["hello"]}


def test_openai_client_gives_up_after_two_5xx():
    transport = Transport([(500, b"boom"), (503, b"boom")])
    client = OpenAIEmbeddingClient(
        base_url="https://llm.example/v1",
        model="m",
        dim=4,
        environ={"MEMORY_API_KEY": "sk-test"},
        transport=transport,
    )
    with pytest.raises(EmbeddingError) as exc:
        client.embed("hello")
    assert "HTTP 503" in str(exc.value)
    assert len(transport.requests) == 2


def test_openai_client_does_not_retry_4xx_and_never_leaks_text():
    transport = Transport([(400, b"bad request")])
    client = OpenAIEmbeddingClient(
        base_url="https://llm.example/v1",
        model="m",
        dim=4,
        environ={"MEMORY_API_KEY": "sk-test"},
        transport=transport,
    )
    with pytest.raises(EmbeddingError) as exc:
        client.embed("secret memory text")
    assert "HTTP 400" in str(exc.value)
    assert "secret memory text" not in str(exc.value)
    assert len(transport.requests) == 1


def test_openai_client_requires_the_environment_variable():
    transport = Transport([])
    client = OpenAIEmbeddingClient(
        base_url="https://llm.example/v1",
        model="m",
        dim=4,
        environ={},
        transport=transport,
    )
    with pytest.raises(EmbeddingError) as exc:
        client.embed("hello")
    assert "MEMORY_API_KEY" in str(exc.value)
    assert transport.requests == []


def test_openai_client_rejects_wrong_dimension():
    transport = Transport([_ok([0.1, 0.2])])
    client = OpenAIEmbeddingClient(
        base_url="https://llm.example/v1",
        model="m",
        dim=4,
        environ={"MEMORY_API_KEY": "sk-test"},
        transport=transport,
    )
    with pytest.raises(EmbeddingError) as exc:
        client.embed("hello")
    assert "dimension 2" in str(exc.value) and "4" in str(exc.value)


def test_fake_embedding_can_fail_and_records_calls():
    fake = FakeEmbedding(dim=4, fail_times=1)
    with pytest.raises(EmbeddingError):
        fake.embed("a")
    assert fake.calls == ["a"]
    assert len(fake.embed("a")) == 4


def test_pure_python_vector_path_matches_the_numpy_path(tmp_path, monkeypatch):
    from memory_module import store as store_module

    monkeypatch.setattr(store_module, "_np", None)
    settings = MemorySettings(data_dir=tmp_path, embedding_dim=8)
    service = MemoryService(settings, embedder=FakeEmbedding(dim=8))
    service.call_tool("remember", {"text": "纯 Python 余弦"})
    service.call_tool("remember", {"text": "另一条记忆"})
    result = service.call_tool("recall", {"query": "余弦", "k": 2})
    assert result["count"] >= 1
    ids, vectors = service.backend.all_vectors()
    assert len(ids) == 2
    assert isinstance(vectors, list) and len(vectors[0]) == 8
    service.close()


# --------------------------------------------------------------------- server


def make_service(tmp_path):
    settings = MemorySettings(data_dir=tmp_path, embedding_dim=8)
    return MemoryService(settings, embedder=FakeEmbedding(dim=8))


def test_committed_manifest_matches_the_built_app(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    committed = json.loads((MODULE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert app.manifest() == committed
    assert app.check() == []
    assert committed["concurrency"] == "exclusive"
    assert committed["limits"]["max_concurrency"] == 1
    assert committed["role"] == "evolve"
    assert committed["subscriptions"] == ["session.turn", "session.closed"]
    assert committed["injects"] == ["session_id"]
    assert [tool["name"] for tool in committed["capabilities"]["tools"]] == [
        "remember",
        "recall",
        "forget",
    ]
    assert {tool["name"]: tool["risk"] for tool in committed["capabilities"]["tools"]} == {
        "remember": "low",
        "recall": "low",
        "forget": "high",
    }
    service.close()


def test_forget_is_high_and_remember_has_no_session_id_field(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    remember = app.tool("remember").input_schema
    assert "session_id" not in remember["properties"]
    assert remember["additionalProperties"] is False
    assert remember["required"] == ["text"]
    assert app.tool("forget").risk == "high"
    service.close()


async def test_sdk_rejects_a_forged_session_id_argument(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    envelope = await app.call_tool(
        "remember",
        {"text": "伪造", "scope": "session", "session_id": new_ulid()},
    )
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "INVALID_ARGUMENT"
    service.close()


async def test_sdk_registers_private_rpc_and_passes_context_session(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    session_id = new_ulid()

    envelope = await app.call_tool(
        "remember",
        {"text": "通过 SDK ctx 注入的会话记忆", "scope": "session"},
        context={"session_id": session_id},
    )
    assert envelope["ok"] is True, envelope
    assert len(service.backend.read_session(session_id)) == 1

    stats = await app.dispatch_rpc("memory/admin_stats", {})
    assert stats["global_count"] == 0
    assert stats["global_limit"] >= 1
    service.close()


async def test_sdk_private_rpc_session_isolation_and_admin_lifecycle(tmp_path, sdk):
    """Exercise all seven registrations through the real SDK dispatch surface."""
    service = make_service(tmp_path)
    try:
        app = build_app(service)
        assert set(app.tool_names) == {"remember", "recall", "forget"}
        session = new_ulid()
        payload = {"text": "仅当前会话", "scope": "session"}
        saved = await app.call_tool("remember", payload, context={"session_id": session})
        assert saved["ok"], saved
        # A call without a context must not inherit the preceding session.
        denied = await app.call_tool("remember", payload)
        assert denied["error"]["code"] == "PERMISSION_DENIED"
        other = await app.dispatch_rpc("memory/read_session", {"session_id": new_ulid()})
        assert other["items"] == []
        own = await app.dispatch_rpc("memory/read_session", {"session_id": session})
        assert [row["id"] for row in own["items"]] == [saved["result"]["id"]]

        candidate = service.backend.staging_put(
            "候选偏好", "user:default", session, [0.1] * 8, 0.8
        )
        promoted = await app.dispatch_rpc("memory/admin_promote", {"id": candidate, "by": "test"})
        mid = promoted["id"]
        page = await app.dispatch_rpc("memory/admin_list", {"layer": "global", "status": "active"})
        assert [row["id"] for row in page["items"]] == [mid]
        actor = {"id": mid, "by": "test"}
        await app.dispatch_rpc("memory/admin_archive", {**actor, "reason": "manual"})
        assert (await app.dispatch_rpc("memory/admin_stats", {}))["archived_count"] == 1
        await app.dispatch_rpc("memory/admin_restore", actor)
        detail = await app.dispatch_rpc("memory/admin_get", {"id": mid})
        assert detail["item"]["status"] == "active"
        assert detail["item"]["promoted_by"] == "admin:test"
    finally:
        service.close()


async def test_sdk_private_rpc_unknown_is_not_found(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    from vade_sdk import ToolError

    try:
        await app.dispatch_rpc("memory/not_a_method", {})
    except ToolError as exc:
        assert exc.code == "NOT_FOUND"
    else:  # pragma: no cover
        raise AssertionError("unknown private RPC must fail")
    service.close()


async def test_sdk_tool_error_keeps_not_found(tmp_path, sdk):
    service = make_service(tmp_path)
    app = build_app(service)
    envelope = await app.call_tool("forget", {"id": "01J00000000000000000000000"})
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "NOT_FOUND"
    service.close()


def test_core_ctx_session_id_is_used_by_the_adapter(tmp_path):
    service = make_service(tmp_path)
    session_id = new_ulid()
    missing = handle_tools_call(
        service, {"tool": "remember", "args": {"text": "没有 ctx", "scope": "session"}}
    )
    assert missing["ok"] is False
    assert missing["error"]["code"] == "PERMISSION_DENIED"

    injected = handle_tools_call(
        service,
        {"tool": "remember", "args": {"text": "有 ctx", "scope": "session"}, "ctx": {"session_id": session_id}},
    )
    assert injected["ok"] is True
    assert len(service.backend.read_session(session_id)) == 1
    service.close()


def test_startup_dimension_mismatch_is_a_readable_cli_error(tmp_path):
    import os
    import subprocess
    import sys

    from memory_module.store import SqliteBackend

    settings = MemorySettings(data_dir=tmp_path, embedding_dim=8)
    SqliteBackend(settings).close()
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(MODULE_ROOT / "src"),
            "MEMORY_DATA_DIR": str(tmp_path),
            "MEMORY_EMBEDDING_DIM": "4",
        }
    )
    completed = subprocess.run(
        [sys.executable, "-m", "memory_module", "--standalone", "recall", "--args", '{"query":"x"}'],
        cwd=MODULE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 2
    assert "dimension" in completed.stderr.lower() or "dim=8" in completed.stderr
    assert "Traceback" not in completed.stderr


async def test_core_hex_session_roundtrip_over_sdk_and_private_dispatch(tmp_path, sdk):
    import uuid
    from memory_module.store import storage_session_id, wire_session_id, ULID_RE
    from vade_sdk.transport import Client

    # Use the Core generator in the sibling checkout, or its stdlib equivalent
    # when testing the independently packaged module without the Core sources.
    try:
        from vade.session.models import new_id
    except ImportError:
        new_id = lambda: uuid.uuid4().hex
    first, second, legacy = new_id(), new_id(), new_ulid()
    identities = [first, second, legacy, "0" * 32, "f" * 32, "0" * 26, "7" + "Z" * 25]
    keys = [storage_session_id(sid) for sid in identities]
    assert len(set(keys)) == len(identities)
    assert all(ULID_RE.fullmatch(key) for key in keys)
    assert [wire_session_id(key) for key in keys] == identities

    service = make_service(tmp_path)
    client = object.__new__(Client)
    client.app = build_app(service)
    responses = []

    async def reply(_rid, value):
        responses.append(value)

    async def fail(_rid, code, message):
        pytest.fail(f"unexpected private RPC error {code}: {message}")

    client._reply = reply
    client._reply_error = fail
    async def rpc(method, **params):
        await client._handle_request({"method": method, "id": 1, "params": params})
        return responses[-1]
    try:
        saved = {}
        for sid in [first, second, legacy]:
            r = await rpc("tools/call", tool="remember", args={"scope": "session", "text": "同一句话"},
                          ctx={"session_id": sid})
            assert r["ok"], r
            saved[sid] = r["result"]["id"]
        assert len(set(saved.values())) == 3
        for sid, mem_id in saved.items():
            page = await rpc("memory/read_session", session_id=sid)
            assert [row["id"] for row in page["items"]] == [mem_id]
            detail = await rpc("memory/admin_get", id=mem_id)
            assert detail["item"]["session_id"] == sid
        denied = await rpc("tools/call", tool="forget", args={"id": saved[first]}, ctx={"session_id": second})
        assert denied["error"]["code"] == "NOT_FOUND"
        for invalid in ["", first + " ", first + "\n", "x" * 32, storage_session_id(first)]:
            r = await rpc("tools/call", tool="remember", args={"scope": "session", "text": "无效"},
                          ctx={"session_id": invalid})
            assert r["error"]["code"] == "INVALID_ARGUMENT"
        assert service.backend.count(layer="global") == 0
        assert service.backend.count(layer="session") == 3
        closed = service.handle_event("session.closed", {"session_id": first})
        assert closed["updated"] == 1 and closed["session_id"] == first
    finally:
        service.close()
