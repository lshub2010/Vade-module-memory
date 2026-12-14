"""Admin pagination/stats, staging promotion, archive/restore, private RPC shapes."""

from __future__ import annotations

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.server import MemoryService
from memory_module.settings import MemorySettings
from memory_module.store import new_ulid


class Clock:
    def __init__(self, start: int = 1_700_000_000) -> None:
        self.now = start

    def __call__(self) -> int:
        self.now += 1
        return self.now


def make_service(tmp_path, **overrides):
    kwargs = dict(
        data_dir=tmp_path,
        embedding_dim=8,
        global_capacity=100,
        session_capacity=50,
        session_inject_char_limit=4200,
        recall_token_limit=800,
    )
    kwargs.update(overrides)
    settings = MemorySettings(**kwargs)
    clock = Clock()
    return MemoryService(settings, embedder=FakeEmbedding(dim=8), clock=clock), clock


def test_admin_list_paginates_every_row_exactly_once(tmp_path):
    service, _ = make_service(tmp_path)
    ids = [service.call_tool("remember", {"text": f"分页记忆 {index}"})["id"] for index in range(60)]

    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        items, cursor = service.backend.admin_list(status="active", limit=10, cursor=cursor)
        seen.extend(item.id for item in items)
        pages += 1
        if cursor is None:
            break
        assert pages < 20
    assert len(seen) == 60
    assert len(set(seen)) == 60
    assert set(seen) == set(ids)
    assert pages == 6
    service.close()


def test_admin_list_filters_and_keyword_search(tmp_path):
    service, _ = make_service(tmp_path)
    service.call_tool("remember", {"text": "alpha 主题", "tags": ["alpha"], "namespace": "user:default"})
    service.call_tool("remember", {"text": "beta 主题", "tags": ["beta"], "namespace": "agent:reviewer"})
    service.call_tool("remember", {"text": "gamma 主题", "tags": ["gamma"], "namespace": "user:default"})

    by_tag, _ = service.backend.admin_list(q="beta", limit=10)
    assert [item.text for item in by_tag] == ["beta 主题"]

    by_namespace, _ = service.backend.admin_list(namespace="user:default", limit=10)
    assert {item.text for item in by_namespace} == {"alpha 主题", "gamma 主题"}

    first = service.call_tool("remember", {"text": "时间边界"})
    created = service.backend.get(first["id"]).created_at
    before, _ = service.backend.admin_list(t_to=created - 1, limit=10)
    assert first["id"] not in {item.id for item in before}
    after, _ = service.backend.admin_list(t_from=created, limit=10)
    assert first["id"] in {item.id for item in after}
    service.close()


def test_admin_stats_and_staging_promotion(tmp_path):
    service, _ = make_service(tmp_path, global_capacity=7)
    session_id = new_ulid()
    vec = [0.1] * 8
    staging_id = service.backend.staging_put("候选结论：走本地向量", "agent:reviewer", session_id, vec, 0.55)
    again = service.backend.staging_put(
        "候选结论：走本地向量", "agent:reviewer", new_ulid(), vec, 0.7
    )
    assert again == staging_id
    staging = service.backend.staging_list("agent:reviewer")
    assert len(staging) == 1
    assert len(staging[0].seen_sessions) == 2
    assert staging[0].confidence == 0.7

    stats = service.backend.admin_stats()
    assert stats == {
        "global_count": 0,
        "global_limit": 7,
        "staging_count": 1,
        "archived_count": 0,
        "oldest_at": None,
    }

    result = service.handle_rpc("memory/admin_promote", {"id": staging_id, "by": "alice"})
    assert result["ok"] is True and len(result["id"]) == 26
    promoted = service.backend.get(result["id"])
    assert promoted is not None
    assert promoted.layer == "global"
    assert promoted.promoted_by == "admin:alice"
    assert promoted.importance == 5.0
    assert service.backend.staging_list() == []

    with pytest.raises(MemoryFailure) as exc:
        service.handle_rpc("memory/admin_promote", {"id": staging_id, "by": "alice"})
    assert exc.value.code == "NOT_FOUND"
    service.close()


def test_staging_lesson_requires_evidence(tmp_path):
    service, _ = make_service(tmp_path)
    with pytest.raises(MemoryFailure) as exc:
        service.backend.staging_put("教训", "agent:lessons", new_ulid(), [0.1] * 8, 0.5, kind="lesson")
    assert exc.value.code == "INVALID_ARGUMENT"
    staging_id = service.backend.staging_put(
        "教训",
        "agent:lessons",
        new_ulid(),
        [0.1] * 8,
        0.5,
        kind="lesson",
        evidence={
            "turn_id": "01J00000000000000000000000",
            "tool": "memory",
            "result_digest": "sha256:1a2b",
            "claim": "x",
        },
    )
    item, _ = service.backend.admin_list(status="staging", limit=10)
    assert [row.id for row in item] == [staging_id]
    assert item[0].layer == "staging"
    detail, chain = service.backend.admin_get(staging_id)
    assert detail.id == staging_id and detail.status == "staging" and chain == []
    service.close()


def test_admin_archive_and_restore_round_trip(tmp_path):
    service, _ = make_service(tmp_path)
    rec = service.call_tool("remember", {"text": "可归档可恢复"})
    archived = service.handle_rpc("memory/admin_archive", {"id": rec["id"], "reason": "manual", "by": "alice"})
    assert archived == {"ok": True}
    assert service.backend.get(rec["id"]) is None
    assert service.call_tool("recall", {"query": "归档", "k": 5})["count"] == 0

    archived_items, _ = service.backend.admin_list(status="archived", limit=10)
    assert [item.id for item in archived_items] == [rec["id"]]
    assert service.backend.admin_stats()["archived_count"] == 1

    restored = service.handle_rpc("memory/admin_restore", {"id": rec["id"], "by": "alice"})
    assert restored == {"ok": True}
    assert service.backend.get(rec["id"]).deleted_at is None  # type: ignore[union-attr]
    assert service.call_tool("recall", {"query": "归档", "k": 5})["count"] == 1

    with pytest.raises(MemoryFailure):
        service.handle_rpc("memory/admin_restore", {"id": rec["id"], "by": "alice"})
    service.close()


def test_forget_cannot_be_undone_through_admin_restore(tmp_path):
    service, _ = make_service(tmp_path)
    rec = service.call_tool("remember", {"text": "forget 不可恢复"})
    service.call_tool("forget", {"id": rec["id"]})
    with pytest.raises(MemoryFailure) as exc:
        service.handle_rpc("memory/admin_restore", {"id": rec["id"], "by": "alice"})
    assert exc.value.code == "PERMISSION_DENIED"
    service.close()


def test_admin_get_returns_both_sides_of_the_supersedes_chain(tmp_path):
    service, _ = make_service(tmp_path)
    old = service.call_tool("remember", {"text": "规则是 8080"})
    mid = service.call_tool("remember", {"text": "规则是 8081"})
    new = service.call_tool("remember", {"text": "规则是 8082"})
    service.backend.supersede(old["id"], mid["id"])
    service.backend.supersede(mid["id"], new["id"])

    item = service.handle_rpc("memory/admin_get", {"id": mid["id"]})
    assert item["item"]["id"] == mid["id"]
    assert item["item"]["status"] == "superseded"
    assert {row["id"] for row in item["chain"]} == {old["id"], new["id"]}

    old_detail = service.handle_rpc("memory/admin_get", {"id": old["id"]})
    assert old_detail["item"]["status"] == "superseded"
    assert old_detail["chain"][0]["id"] == mid["id"]
    service.close()


def test_read_session_rpc_shape_has_no_transcript_fields(tmp_path):
    service, _ = make_service(tmp_path)
    session_id = new_ulid()
    service.call_tool("remember", {"text": "会话条目一", "scope": "session"}, session_id=session_id)
    result = service.handle_rpc("memory/read_session", {"session_id": session_id, "limit": 10})
    assert len(result["items"]) == 1
    assert set(result["items"][0]) == {"id", "text", "tags", "created_at"}

    admin_item = service.handle_rpc("memory/admin_get", {"id": result["items"][0]["id"]})["item"]
    assert "user_text" not in admin_item
    assert "assistant_text" not in admin_item
    assert "transcript" not in admin_item

    with pytest.raises(MemoryFailure) as exc:
        service.handle_rpc("memory/read_session", {"session_id": "not-a-ulid"})
    assert exc.value.code == "INVALID_ARGUMENT"
    service.close()


def test_events_and_consolidate_watermark(tmp_path):
    service, _ = make_service(tmp_path)
    assert service.handle_event("session.turn", {"session_id": new_ulid()})["handled"] is False
    assert service.handle_event("unknown.topic", {})["handled"] is False

    with pytest.raises(MemoryFailure) as exc:
        service.handle_event("session.closed", {})
    assert exc.value.code == "INVALID_ARGUMENT"

    assert service.backend.get_last_consolidate() is None
    first = service.backend.record_consolidate("scheduled", {"promoted": 2, "merged": 1})
    second = service.backend.record_consolidate("manual", {"promoted": 0})
    assert second == first + 1
    explicit = service.backend.record_consolidate(99, "manual", {"promoted": 3})
    assert explicit == 99
    last = service.backend.get_last_consolidate()
    assert last is not None
    assert last["kind"] == "manual"
    assert last["stats"] == {"promoted": 3}
    service.close()


def test_restore_respects_the_global_quota(tmp_path):
    """Restoring must not push `global` past its capacity.

    Regression (review P2-3): `admin_restore` flipped `deleted_at` without the
    quota check a write performs, so an admin could archive/restore in a loop
    and end up above `global_capacity` — the next real write then evicted an
    entry nobody chose.
    """
    service, _ = make_service(tmp_path, global_capacity=2)
    first = service.call_tool("remember", {"text": "第一条"})
    service.call_tool("remember", {"text": "第二条"})
    service.handle_rpc("memory/admin_archive", {"id": first["id"], "reason": "manual", "by": "alice"})
    service.call_tool("remember", {"text": "第三条"})

    service.handle_rpc("memory/admin_restore", {"id": first["id"], "by": "alice"})
    stats = service.backend.admin_stats()
    assert stats["global_count"] <= 2, stats
    service.close()


def test_purge_keeps_recoverable_archive_rows(tmp_path):
    """Only `forget` rows are physically purged; quota/admin archives stay.

    Regression (review P2-2): `purge_deleted` deleted every soft-deleted row
    after 7 days, leaving an `archive` row that `admin_restore` could no longer
    revive.
    """
    service, clock = make_service(tmp_path)
    forgotten = service.call_tool("remember", {"text": "会被真正删掉"})
    service.call_tool("forget", {"id": forgotten["id"]})
    archived = service.call_tool("remember", {"text": "归档后仍可恢复"})
    service.handle_rpc("memory/admin_archive", {"id": archived["id"], "reason": "manual", "by": "alice"})

    for _ in range(8 * 86400):
        clock()

    removed = service.backend.purge_deleted()
    assert removed == 1
    assert service.backend.get(forgotten["id"], include_deleted=True) is None
    assert service.backend.get(archived["id"], include_deleted=True) is not None
    assert service.handle_rpc("memory/admin_restore", {"id": archived["id"], "by": "alice"}) == {"ok": True}
    service.close()


def test_recall_include_session_without_injection_is_an_error(tmp_path):
    """`include_session=true` without ctx must fail loudly, not return global only.

    Regression (review P2-4): the call silently searched only the global layer,
    so the model believed it had seen the session context.
    """
    service, _ = make_service(tmp_path)
    service.call_tool("remember", {"text": "全局记忆"})
    with pytest.raises(MemoryFailure) as exc:
        service.call_tool("recall", {"query": "全局记忆", "include_session": True})
    assert exc.value.code == "INVALID_ARGUMENT"
    assert "session_id" in exc.value.message
    service.close()


def test_admin_list_accepts_float_unix_seconds(tmp_path):
    """C-08 types `from`/`to` as `number`; a float must not become a 400.

    Regression (post-release review P1-1): core sent `1700000000.0` and the
    module's integer parser rejected it, so every time-filtered list failed.
    """
    service, clock = make_service(tmp_path)
    service.call_tool("remember", {"text": "时间过滤"})
    now = int(clock())
    page = service.handle_rpc(
        "memory/admin_list",
        {"from": float(now - 3600), "to": float(now + 3600), "limit": 10},
    )
    assert page["items"], page
    service.close()


def test_archive_reason_is_stored_in_full_at_the_contract_limit(tmp_path):
    """The 300-char contract bound must reach storage, not stop at the RPC."""
    service, _ = make_service(tmp_path)
    rec = service.call_tool("remember", {"text": "长理由"})
    reason = "理" * 300
    assert service.handle_rpc(
        "memory/admin_archive", {"id": rec["id"], "reason": reason, "by": "alice"}
    ) == {"ok": True}
    row = service.backend._conn.execute(
        "SELECT reason FROM archive WHERE id=?", (rec["id"],)
    ).fetchone()
    assert len(row["reason"]) == 300

    service.close()

    service2, _ = make_service(tmp_path)
    rec2 = service2.call_tool("remember", {"text": "超长理由"})
    with pytest.raises(MemoryFailure) as exc:
        service2.handle_rpc(
            "memory/admin_archive", {"id": rec2["id"], "reason": "理" * 301, "by": "alice"}
        )
    assert exc.value.code == "INVALID_ARGUMENT"
    service2.close()


def test_admin_list_rejects_non_finite_time_filters(tmp_path):
    service, _ = make_service(tmp_path)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(MemoryFailure) as exc:
            service.handle_rpc("memory/admin_list", {"from": bad, "limit": 10})
        assert exc.value.code == "INVALID_ARGUMENT", bad
    service.close()


# ---------------------------------------------------------------- RFC-0017
def _evolve_stats(tmp_path, monkeypatch, *, enabled=True, base_url="", model="",
                  key_env="MEMORY_API_KEY", key_value=""):
    from memory_module.evolve.config import EvolveSettings

    monkeypatch.setenv(key_env, key_value)
    settings = MemorySettings(
        data_dir=tmp_path, embedding_dim=8, global_capacity=100,
        session_capacity=50, session_inject_char_limit=4200, recall_token_limit=800,
        evolve_llm_base_url=base_url, evolve_llm_model=model,
        evolve_llm_api_key_env=key_env,
    )
    llm = object() if base_url else None
    service = MemoryService(
        settings, embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=enabled), llm=llm,
    )
    return service.handle_rpc("memory/admin_stats", {})


def test_evolve_stats_is_null_when_evolve_is_disabled(tmp_path, monkeypatch):
    assert _evolve_stats(tmp_path, monkeypatch, enabled=False)["evolve"] is None


def test_evolve_stats_reports_not_configured_without_a_base_url(tmp_path, monkeypatch):
    block = _evolve_stats(tmp_path, monkeypatch, base_url="")["evolve"]
    assert block["enabled"] is True and block["read_only"] is True
    assert block["configured"] is False
    assert block["base_url"] is None
    assert block["label"] == "cheap" and block["model_id"] == "cheap"


def test_evolve_stats_reports_the_real_model_id_and_verbatim_base_url(tmp_path, monkeypatch):
    block = _evolve_stats(
        tmp_path, monkeypatch, base_url="https://up.example/v1",
        model="vendor-small", key_value="",
    )["evolve"]
    assert block["configured"] is True
    assert block["model_id"] == "vendor-small"
    assert block["base_url"] == "https://up.example/v1"
    assert block["key_present"] is False  # empty variable is presence=False, not an error


def test_evolve_stats_never_contains_the_key_value(tmp_path, monkeypatch):
    import json
    secret = "sk-live-9f3c1a7e5b2d4c8f-not-real"
    stats = _evolve_stats(
        tmp_path, monkeypatch, base_url="https://up.example/v1",
        model="vendor-small", key_env="MY_TEST_KEY", key_value=secret,
    )
    block = stats["evolve"]
    assert block["api_key_env"] == "MY_TEST_KEY"
    assert block["key_present"] is True
    # RFC-0017 A5: the whole response must be clean, not just the block.
    assert secret not in json.dumps(stats)


# ---------------------------------------------------------------- RFC-0018
def test_apply_config_rebuilds_the_client_and_is_idempotent_by_revision(tmp_path, monkeypatch):
    from memory_module.evolve.config import EvolveSettings

    settings = MemorySettings(
        data_dir=tmp_path, embedding_dim=8, global_capacity=100,
        session_capacity=50, session_inject_char_limit=4200, recall_token_limit=800,
        evolve_llm_base_url="", evolve_llm_model="",
    )
    service = MemoryService(
        settings, embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True), llm=None,
    )
    assert service.llm is None

    assert service.apply_config(1, {"evolve_llm_base_url": "https://up.example/v1",
                                    "evolve_llm_model": "vendor-small"}) is True
    # `MemorySettings` is frozen: the service holds a NEW snapshot, the caller's
    # object is untouched (that is what makes a revision atomic).
    assert service.settings.evolve_llm_base_url == "https://up.example/v1"
    assert service.settings.evolve_llm_model == "vendor-small"
    assert service.llm is not None
    # The stats view must reflect the new endpoint without a restart (A9).
    block = service.handle_rpc("memory/admin_stats", {})["evolve"]
    assert block["configured"] is True and block["base_url"] == "https://up.example/v1"
    assert block["model_id"] == "vendor-small"

    # A reconnect resends the same revision *and* the same values: nothing may
    # be rebuilt. (A different payload under the same revision is a restarted
    # core, covered by `test_apply_config_accepts_a_restarted_cores_lower_revision`.)
    assert service.apply_config(1, {"evolve_llm_base_url": "https://up.example/v1",
                                    "evolve_llm_model": "vendor-small"}) is False
    assert service.settings.evolve_llm_base_url == "https://up.example/v1"


def test_apply_config_accepts_a_restarted_cores_lower_revision(tmp_path):
    """RFC-0018: core's revision counter is in memory; the module's is not lost.

    After a core restart the first `module/config` push is revision=1 again while
    this process still holds revision=5. Using the revision alone as the guard
    discarded that push and starved the module until core happened to count past
    5 — a config that never lands. The payload disambiguates: a lower revision
    with different values is a real change, the same values are a resend.
    """
    from memory_module.evolve.config import EvolveSettings

    settings = MemorySettings(
        data_dir=tmp_path, embedding_dim=8, global_capacity=100,
        session_capacity=50, session_inject_char_limit=4200, recall_token_limit=800,
        evolve_llm_base_url="", evolve_llm_model="",
    )
    service = MemoryService(
        settings, embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True), llm=None,
    )

    assert service.apply_config(5, {"evolve_llm_base_url": "https://a.example/v1",
                                    "evolve_llm_model": "vendor-a"}) is True
    assert service.config_revision == 5
    assert service.settings.evolve_llm_model == "vendor-a"

    # Restarted core: revision=1, but a different endpoint/model. Must land.
    restarted = {"evolve_llm_base_url": "https://b.example/v1", "evolve_llm_model": "vendor-b"}
    assert service.apply_config(1, restarted) is True
    assert service.settings.evolve_llm_base_url == "https://b.example/v1"
    assert service.settings.evolve_llm_model == "vendor-b"

    # ...and the resend of that same push is still an idempotent no-op.
    assert service.apply_config(1, dict(restarted)) is False
    assert service.settings.evolve_llm_model == "vendor-b"


def test_apply_config_rebinds_the_worker_model_client(tmp_path, monkeypatch):
    """A pushed endpoint must reach the worker, not only `admin_stats`.

    `EvolvePipeline` froze the startup callable into each consumer's `EvolveLLM`
    at construction. Rebuilding `service.llm` without rebinding them meant the
    stats view said "configured" while `turn_review` / `session_close` still
    degraded with `reason=no_llm` — seen, but not applied.
    """
    from memory_module.evolve.config import EvolveSettings

    settings = MemorySettings(
        data_dir=tmp_path, embedding_dim=8, global_capacity=100,
        session_capacity=50, session_inject_char_limit=4200, recall_token_limit=800,
        evolve_llm_base_url="", evolve_llm_model="",
    )
    service = MemoryService(
        settings, embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True), llm=None,
    )
    worker = service.worker
    assert worker is not None
    assert worker.pipeline.reviewer._llm._call is None
    assert worker.pipeline.summarizer._llm._call is None

    # No network: the rebuilt client is a sentinel we can follow by identity.
    rebuilt = object()
    monkeypatch.setattr("memory_module.server.build_evolve_llm", lambda *a, **kw: rebuilt)

    assert service.apply_config(1, {
        "evolve_llm_base_url": "https://up.example/v1",
        "evolve_llm_model": "vendor-small",
    }) is True

    assert service.llm is rebuilt
    assert worker.pipeline.reviewer._llm._call is rebuilt
    assert worker.pipeline.summarizer._llm._call is rebuilt
    assert worker.skillgen is not None and worker.skillgen._llm._call is rebuilt


def test_apply_config_clears_the_client_when_the_endpoint_is_emptied(tmp_path):
    from memory_module.evolve.config import EvolveSettings

    settings = MemorySettings(
        data_dir=tmp_path, embedding_dim=8, global_capacity=100,
        session_capacity=50, session_inject_char_limit=4200, recall_token_limit=800,
        evolve_llm_base_url="https://up.example/v1",
    )
    service = MemoryService(
        settings, embedder=FakeEmbedding(dim=8), evolve=EvolveSettings(enabled=True),
        llm=object(),
    )
    assert service.llm is not None
    assert service.apply_config(2, {"evolve_llm_base_url": ""}) is True
    # Empty endpoint = no upstream: the four triggers fall back to pure rules,
    # which is the documented behaviour, not an error.
    assert service.llm is None
    assert service.worker is not None
    # An emptied endpoint must reach the worker too — a stale client would keep
    # calling a decommissioned upstream.
    assert service.worker.pipeline.reviewer._llm._call is None
    assert service.handle_rpc("memory/admin_stats", {})["evolve"]["configured"] is False


def test_wire_paging_reuses_backend_cursor_without_skips_or_truncating_rows(tmp_path):
    from memory_module.wire import MAX_RESULT_BYTES, wire_bytes

    service, _ = make_service(tmp_path)
    expected = {}
    try:
        for i in range(13):
            text = f"{i}:" + ('🌍"\\\n' * 1800)
            row = service.call_tool("remember", {"text": text})
            expected[row["id"]] = text
        seen = []
        page = {}
        while True:
            page = service.handle_rpc("memory/admin_list", {
                "status": "active", "limit": 200, "cursor": page.get("next_cursor"),
            })
            assert wire_bytes(page) <= MAX_RESULT_BYTES
            assert 0 < len(page["items"]) < len(expected)
            for row in page["items"]:
                assert expected[row["id"]] == row["text"]
                assert row["id"] not in seen
                seen.append(row["id"])
            if not page["next_cursor"]:
                break
        assert seen == list(reversed(expected))
    finally:
        service.close()


def test_read_session_wire_budget_includes_large_tags_and_preserves_order(tmp_path):
    from memory_module.wire import MAX_RESULT_BYTES, wire_bytes

    service, _ = make_service(tmp_path)
    sid = new_ulid()
    tags = [f"{i:02}" + "🌗" * 30 for i in range(16)]
    try:
        for i in range(40):
            service.call_tool("remember", {"scope": "session", "text": f"标签 {i}", "tags": tags}, session_id=sid)
        ranked = service.backend.read_session(sid, 50)
        assert len(ranked) == 40
        page = service.handle_rpc("memory/read_session", {"session_id": sid})
        assert wire_bytes(page) <= MAX_RESULT_BYTES
        rows = page["items"]
        assert 0 < len(rows) < len(ranked)
        assert [row["id"] for row in rows] == [r.id for r in ranked[:len(rows)]]
        assert all(row["tags"] == tags for row in rows)
        assert len(service.backend.read_session(sid, 50)) == 40
    finally:
        service.close()


def test_admin_cannot_claim_success_for_a_single_overlarge_legacy_item(tmp_path):
    import json

    from memory_module.store import MemoryRecord

    service, _ = make_service(tmp_path)
    try:
        evidence = {"turn_id": new_ulid(), "tool": "review", "result_digest": "sha256:123",
                    "claim": "覆核" * 12_000}
        mid = service.backend.put(MemoryRecord(
            "", "global", "agent:lessons", "", "须复核", kind="lesson",
            evidence={**evidence, "claim": "覆核"}, embedding=[1.0] * 8,
        ))
        # Current validation rejects this shape. Model a pre-fix SQLite
        # record explicitly and reopen the fixture, not the public write path.
        service.backend._conn.execute("UPDATE memories SET evidence=? WHERE id=?",
                                      (json.dumps(evidence), mid))
        service.close()
        service, _ = make_service(tmp_path)
        for method, args in (("memory/admin_list", {}), ("memory/admin_get", {"id": mid})):
            with pytest.raises(MemoryFailure) as error:
                service.handle_rpc(method, args)
            assert error.value.code == "PAYLOAD_TOO_LARGE"
        assert service.backend.get(mid).evidence == evidence
    finally:
        service.close()


@pytest.mark.parametrize("value", [{}, {"o": True}, {"o": 1.5}, {"o": 2**70}, {"o": -1}, {"o": "1"}])
def test_admin_rejects_non_cursor_offsets_before_query(tmp_path, value):
    import base64
    import json

    service, _ = make_service(tmp_path)
    cursor = base64.urlsafe_b64encode(json.dumps(value).encode()).decode()
    try:
        with pytest.raises(MemoryFailure) as error:
            service.handle_rpc("memory/admin_list", {"cursor": cursor})
        assert error.value.code == "INVALID_ARGUMENT"
    finally:
        service.close()


def test_c16_staging_is_a_status_and_detail_is_flat(tmp_path):
    service, _ = make_service(tmp_path)
    try:
        sid = new_ulid()
        staged = service.backend.staging_put("分组", "agent:reviewer", sid, [0.1] * 8, 0.4)
        item, = service.handle_rpc("memory/admin_list", {"status": "staging"})["items"]
        assert item["id"] == staged and item["layer"] == "global"
        assert item["status"] == "staging" and item["supersedes"] == []
        detail = service.handle_rpc("memory/admin_get", {"id": staged})
        assert all(detail[k] == v for k, v in item.items())
        assert detail["item"] == item and detail["chain"] == []
        assert not service.handle_rpc("memory/admin_list", {"layer": "session", "status": "staging"})["items"]
        assert not service.call_tool("recall", {"query": "分组"})["items"]
        assert service.backend.count(layer="global") == 0
    finally:
        service.close()


def test_c16_predecessor_is_an_array_and_successors_are_not_predecessors(tmp_path):
    service, _ = make_service(tmp_path)
    try:
        first, middle, last = [service.call_tool("remember", {"text": x})["id"]
                               for x in ("春季", "夏季", "秋季")]
        service.backend.supersede(first, middle)
        service.backend.supersede(middle, last)
        page = service.handle_rpc("memory/admin_list", {})
        assert {row["id"]: row["supersedes"] for row in page["items"]} == {
            first: [], middle: [first], last: [middle],
        }
        detail = service.handle_rpc("memory/admin_get", {"id": middle})
        assert detail["id"] == middle and detail["supersedes"] == [first]
        assert detail["item"]["supersedes"] == [first]
        assert {row["id"] for row in detail["chain"]} == {first, last}
        assert all(set(row) == {"id", "status", "created_at"} for row in detail["chain"])
    finally:
        service.close()


def test_c16_large_detail_omits_only_the_redundant_legacy_alias(tmp_path):
    from memory_module.wire import MAX_RESULT_BYTES, wire_bytes

    service, _ = make_service(tmp_path)
    try:
        text = "🌕" * 8192
        key = service.call_tool("remember", {"text": text})["id"]
        detail = service.handle_rpc("memory/admin_get", {"id": key})
        assert detail["id"] == key and detail["text"] == text and detail["chain"] == []
        assert "item" not in detail and wire_bytes(detail) <= MAX_RESULT_BYTES
        assert wire_bytes({**detail, "item": detail}) > MAX_RESULT_BYTES
    finally:
        service.close()
