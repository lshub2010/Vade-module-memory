"""Pure tool behaviour: dedupe, two-layer isolation, supersedes, validation."""

from __future__ import annotations

import json

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.server import MemoryService
from memory_module.settings import MemorySettings
from memory_module.store import MemoryRecord, new_ulid


class Clock:
    def __init__(self, start: int = 1_700_000_000) -> None:
        self.now = start

    def __call__(self) -> int:
        self.now += 1
        return self.now


def make_service(tmp: object, **overrides: object) -> tuple[MemoryService, Clock, FakeEmbedding]:
    kwargs = dict(
        data_dir=tmp,
        embedding_dim=8,
        global_capacity=100,
        session_capacity=20,
        session_inject_char_limit=4200,
        recall_token_limit=800,
        ttl_days=7,
    )
    kwargs.update(overrides)
    settings = MemorySettings(**kwargs)  # type: ignore[arg-type]
    clock = Clock()
    embedder = FakeEmbedding(dim=settings.embedding_dim)
    return MemoryService(settings, embedder=embedder, clock=clock), clock, embedder


def test_remember_twice_is_one_row_and_second_is_deduped(tmp_path):
    service, _, _ = make_service(tmp_path)
    first = service.call_tool("remember", {"text": "用户偏好深色主题", "tags": ["pref"]})
    second = service.call_tool("remember", {"text": "  用户偏好深色主题  ", "tags": ["other"]})

    assert first["deduped"] is False
    assert second["deduped"] is True
    assert second["id"] == first["id"]
    assert service.backend.count() == 1
    item = service.backend.get(first["id"])
    assert item is not None
    assert item.tags == ["pref"]  # first write wins; a duplicate is not an update


def test_global_and_session_same_text_are_two_rows(tmp_path):
    service, _, _ = make_service(tmp_path)
    session_id = new_ulid()
    global_rec = service.call_tool("remember", {"text": "项目代号 Orion"})
    session_rec = service.call_tool(
        "remember", {"text": "项目代号 Orion", "scope": "session"}, session_id=session_id
    )

    assert global_rec["id"] != session_rec["id"]
    assert service.backend.count() == 2

    default = service.call_tool("recall", {"query": "项目代号", "k": 5})
    assert [item["layer"] for item in default["items"]] == ["global"]

    both = service.call_tool(
        "recall", {"query": "项目代号", "k": 5, "include_session": True}, session_id=session_id
    )
    assert {item["layer"] for item in both["items"]} == {"global", "session"}


def test_two_sessions_never_share_a_row(tmp_path):
    service, _, _ = make_service(tmp_path)
    a, b = new_ulid(), new_ulid()
    first = service.call_tool("remember", {"text": "我偏好深色主题", "scope": "session"}, session_id=a)
    second = service.call_tool("remember", {"text": "我偏好深色主题", "scope": "session"}, session_id=b)

    assert first["id"] != second["id"]
    assert service.backend.count(layer="session") == 2
    assert [rec.id for rec in service.backend.read_session(a)] == [first["id"]]
    assert [rec.id for rec in service.backend.read_session(b)] == [second["id"]]

    hits_a = service.call_tool(
        "recall", {"query": "深色主题", "k": 10, "include_session": True}, session_id=a
    )
    assert {item["id"] for item in hits_a["items"]} == {first["id"]}


def test_namespace_is_a_global_partition(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.call_tool("remember", {"text": "默认用户偏好", "namespace": "user:default"})
    service.call_tool("remember", {"text": "评审代理偏好", "namespace": "agent:reviewer"})

    only_agent = service.call_tool("recall", {"query": "偏好", "k": 5, "namespace": "agent:reviewer"})
    assert len(only_agent["items"]) == 1
    assert only_agent["items"][0]["namespace"] == "agent:reviewer"

    all_namespaces = service.call_tool("recall", {"query": "偏好", "k": 5})
    assert len(all_namespaces["items"]) == 2


def test_forget_is_soft_and_second_forget_is_not_found(tmp_path):
    service, _, _ = make_service(tmp_path)
    rec = service.call_tool("remember", {"text": "这条会被删除"})
    assert service.call_tool("forget", {"id": rec["id"]}) == {"ok": True, "id": rec["id"]}
    assert service.call_tool("recall", {"query": "删除", "k": 5})["count"] == 0

    with pytest.raises(MemoryFailure) as exc:
        service.call_tool("forget", {"id": rec["id"]})
    assert exc.value.code == "NOT_FOUND"

    archived, cursor = service.backend.admin_list(status="archived", limit=10)
    assert [item.id for item in archived] == [rec["id"]]


def test_supersedes_keeps_both_rows_but_hides_old_from_default_recall(tmp_path):
    service, _, _ = make_service(tmp_path)
    old = service.call_tool("remember", {"text": "端口配置为 8080"})
    new = service.call_tool("remember", {"text": "端口配置改为 9090"})
    service.backend.supersede(old["id"], new["id"])

    default = service.call_tool("recall", {"query": "端口配置", "k": 10})
    assert {item["id"] for item in default["items"]} == {new["id"]}

    with_history = service.call_tool(
        "recall", {"query": "端口配置", "k": 10, "include_superseded": True}
    )
    assert {item["id"] for item in with_history["items"]} == {old["id"], new["id"]}
    by_id = {item["id"]: item for item in with_history["items"]}
    assert by_id[old["id"]]["superseded_by"] == new["id"]
    assert by_id[old["id"]]["status"] == "superseded"
    assert by_id[new["id"]]["supersedes"] == [old["id"]]
    assert by_id[new["id"]]["status"] == "active"
    assert "supersedes" not in default["items"][0] and "status" not in default["items"][0]

    current, chain = service.backend.admin_get(new["id"])
    assert current.supersedes == old["id"]
    assert old["id"] in {item.id for item in chain}
    assert service.backend.get(old["id"]).superseded_by == new["id"]  # type: ignore[union-attr]


def test_history_omits_pointers_to_rows_outside_the_visible_page(tmp_path):
    service, _, _ = make_service(tmp_path, recall_token_limit=350)
    try:
        old = service.call_tool("remember", {"text": "旧分组" + "甲" * 260})["id"]
        new = service.call_tool("remember", {"text": "新分组" + "乙" * 260})["id"]
        service.backend.supersede(old, new)
        for k in (1, 2):
            result = service.call_tool("recall", {"query": "新分组", "k": k, "include_superseded": True})
            only, = result["items"]
            assert only["id"] in {old, new} and only["supersedes"] == []
            assert "superseded_by" not in only
            encoded = json.dumps(result, ensure_ascii=False)
            assert (new if only["id"] == old else old) not in encoded
            assert len(encoded.encode("utf-8")) <= 350
    finally:
        service.close()


def test_lesson_requires_evidence_and_starts_unverified(tmp_path):
    service, _, embedder = make_service(tmp_path)
    vec = embedder.embed("一条教训")
    lesson = MemoryRecord(
        id="",
        layer="global",
        namespace="agent:lessons",
        session_id="",
        text="不要在未验证时清空索引",
        kind="lesson",
        evidence=None,
        embedding=vec,
    )
    with pytest.raises(MemoryFailure) as exc:
        service.backend.put(lesson)
    assert exc.value.code == "INVALID_ARGUMENT"

    # C-12 `Evidence` is closed and requires all four keys: a partial dict is
    # still not evidence (a lesson without a locatable result is an opinion).
    lesson.evidence = {"turn_id": "01J00000000000000000000000", "tool": "memory", "claim": "验证前不要清空"}
    with pytest.raises(MemoryFailure) as exc:
        service.backend.put(lesson)
    assert exc.value.code == "INVALID_ARGUMENT"
    assert "result_digest" in exc.value.message

    lesson.evidence = {
        "turn_id": "01J00000000000000000000000",
        "tool": "memory",
        "result_digest": "sha256:9f2c",
        "claim": "验证前不要清空",
    }
    lesson_id = service.backend.put(lesson)
    stored = service.backend.get(lesson_id)
    assert stored is not None
    assert stored.kind == "lesson"
    assert stored.verified_at is None
    assert stored.evidence is not None
    recalled = service.call_tool("recall", {"query": "一条教训", "namespace": "agent:lessons"})["items"][0]
    assert recalled["kind"] == "lesson" and recalled["evidence"] == lesson.evidence
    assert recalled["verified_at"] is None


def test_session_scope_needs_core_injection_and_rejects_namespace(tmp_path):
    service, _, _ = make_service(tmp_path)
    with pytest.raises(MemoryFailure) as exc:
        service.call_tool("remember", {"text": "无会话上下文", "scope": "session"})
    assert exc.value.code == "PERMISSION_DENIED"

    with pytest.raises(MemoryFailure) as exc:
        service.call_tool(
            "remember",
            {"text": "错误命名空间", "scope": "session", "namespace": "agent:reviewer"},
            session_id=new_ulid(),
        )
    assert exc.value.code == "INVALID_ARGUMENT"


def test_session_id_is_not_a_tool_argument(tmp_path):
    service, _, _ = make_service(tmp_path)
    with pytest.raises(MemoryFailure) as exc:
        service.call_tool(
            "remember", {"text": "伪造会话", "scope": "session", "session_id": new_ulid()}
        )
    assert exc.value.code == "INVALID_ARGUMENT"
    assert service.backend.count() == 0


def test_missing_required_tool_argument_is_structured(tmp_path):
    service, _, _ = make_service(tmp_path)
    for name in ("remember", "recall", "forget"):
        with pytest.raises(MemoryFailure) as exc:
            service.call_tool(name, {})
        assert exc.value.code == "INVALID_ARGUMENT"
    service.close()


@pytest.mark.parametrize(
    "args, code",
    [
        ({"text": ""}, "INVALID_ARGUMENT"),
        ({"text": "x" * 8193}, "PAYLOAD_TOO_LARGE"),
        ({"text": "ok", "tags": ["x"] * 17}, "INVALID_ARGUMENT"),
        ({"text": "ok", "tags": ["x" * 33]}, "INVALID_ARGUMENT"),
        ({"text": "ok", "namespace": "Invalid Namespace"}, "INVALID_ARGUMENT"),
        ({"text": "ok", "scope": "both"}, "INVALID_ARGUMENT"),
    ],
)
def test_remember_argument_edges(tmp_path, args, code):
    service, _, _ = make_service(tmp_path)
    with pytest.raises(MemoryFailure) as exc:
        service.call_tool("remember", args)
    assert exc.value.code == code


def test_recall_argument_edges(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.call_tool("remember", {"text": "一些内容"})
    for args in (
        {"query": ""},
        {"query": "内容", "k": 0},
        {"query": "内容", "k": 21},
        {"query": "内容", "namespace": "bad namespace"},
        {"query": "内容", "include_session": "yes"},
    ):
        with pytest.raises(MemoryFailure) as exc:
            service.call_tool("recall", args)
        assert exc.value.code == "INVALID_ARGUMENT"


def test_recall_token_budget_clips_only_the_returned_copy(tmp_path):
    service, _, _ = make_service(tmp_path, recall_token_limit=240)
    service.call_tool("remember", {"text": "记忆" * 100})
    result = service.call_tool("recall", {"query": "记忆", "k": 5})
    item = result["items"][0]
    assert item["text"].startswith("记") and item["text"].endswith("…")
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 240
    stored = service.backend.get(item["id"])
    assert stored is not None and len(stored.text) == 200
    service.close()


@pytest.mark.parametrize("limit", [32, 40])
def test_recall_no_hit_when_metadata_alone_exceeds_budget(tmp_path, limit):
    service, _, _ = make_service(tmp_path, recall_token_limit=limit)
    mid = service.call_tool("remember", {"text": "短文本"})["id"]
    result = service.call_tool("recall", {"query": "短文本"})
    assert result == {"items": [], "count": 0}
    assert service.backend.get(mid).hit_count == 0


def test_recall_budgets_tags_escaping_and_skips_oversized_metadata(tmp_path):
    service, _, embedder = make_service(tmp_path, recall_token_limit=320)
    query = 'A"\\\n\t' * 100
    first = service.call_tool("remember", {"text": query, "tags": [f"{i}" * 24 for i in range(8)]})
    second = service.backend.put(MemoryRecord(
        "", "global", "user:default", "", query + "!",
        tags=["有空格", "审阅"], embedding=[-x for x in embedder.embed(query)],
    ))
    result = service.call_tool("recall", {"query": query})
    assert result["count"] == 1
    item = result["items"][0]
    assert item["id"] == second and item["text"].endswith("…")
    assert item["tags"] == ["有空格", "审阅"]
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 320
    assert service.backend.get(first["id"]).hit_count == 0
    assert service.backend.get(second).hit_count == 1


def test_recall_lessons_include_complete_evidence_or_are_skipped(tmp_path):
    service, _, embedder = make_service(tmp_path, recall_token_limit=3200)
    query = "检索有据可查的经验"
    saved = {}
    for i in range(5):
        text = f"条件 {i}：\n" + "复核结果" * 97
        evidence = {
            "turn_id": new_ulid(), "tool": "review",
            "result_digest": "sha256:" + str(i) * 64, "claim": "交叉复核" * 100,
        }
        mid = service.backend.put(MemoryRecord(
            "", "global", "agent:lessons", "", text,
            kind="lesson", evidence=evidence, embedding=embedder.embed(query),
        ))
        saved[mid] = text, evidence
    result = service.call_tool("recall", {"query": query, "namespace": "agent:lessons"})
    assert 0 < result["count"] == len(result["items"]) < len(saved)
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 3200
    returned = {row["id"] for row in result["items"]}
    for row in result["items"]:
        assert (row["text"], row["evidence"]) == saved[row["id"]]
        assert row["kind"] == "lesson" and row["verified_at"] is None
    for mid in saved:
        assert service.backend.get(mid).hit_count == (1 if mid in returned else 0)


def test_recall_utf8_budget_preserves_wire_envelope_and_storage(tmp_path):
    service, _, _ = make_service(tmp_path, recall_token_limit=100_000)
    for digit in "012":
        service.call_tool("remember", {"text": "🌏" * 8191 + digit})
    result = service.call_tool("recall", {"query": "🌏"})
    assert result["count"] == 2
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 60 * 1024
    wire = {"jsonrpc": "2.0", "id": "f" * 32, "result": {"ok": True, "result": result, "duration_ms": 1}}
    assert len(json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 65519
    last = result["items"][-1]
    assert last["text"].endswith("…")
    assert len(service.backend.get(last["id"]).text) == 8192
