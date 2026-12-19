"""Recall budgets the complete JSON consumed by Core, without editing evidence."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import pytest

from memory_module.embed import FakeEmbedding
from memory_module.server import MemoryService, build_app
from memory_module.settings import MemorySettings
from memory_module.store import MemoryRecord
from memory_module.tools import MemoryTools


def wire_bytes(result):
    # Independent oracle: Core's tool-message serialization, not a budget helper.
    return len(json.dumps(result, ensure_ascii=False, default=str).encode("utf-8"))


def record(index=0, text="content", **kwargs):
    return MemoryRecord(
        id=f"{index:026d}", layer="global", namespace="user:default",
        session_id="", text=text, confidence=0.9, score=0.83, **kwargs,
    )


def result_for(records):
    items = []
    for rec in records:
        item = {
            "id": rec.id, "text": rec.text, "tags": list(rec.tags), "layer": rec.layer,
            "namespace": rec.namespace, "confidence": rec.confidence, "score": rec.score,
        }
        if rec.kind == "lesson":
            item.update(kind=rec.kind, evidence=rec.evidence, verified_at=rec.verified_at)
        items.append(item)
    return {"items": items, "count": len(items)}


class RankedRows:
    def __init__(self, records):
        self.records = records
        self.hits = []

    def search(self, vector, k, namespace, **kwargs):
        return self.records[:k]

    def record_hits(self, ids):
        self.hits.extend(ids)


def tools_for(records, limit):
    backend = RankedRows(records)
    settings = MemorySettings(embedding_dim=8, recall_token_limit=limit)
    return MemoryTools(backend, FakeEmbedding(dim=8), settings), backend


@pytest.mark.parametrize("limit", [32, 64])
@pytest.mark.parametrize("records", [[], [record()]])
def test_small_budget_returns_valid_empty_result_and_does_not_record_hits(limit, records):
    tools, backend = tools_for(records, limit)
    result = tools.recall("query")
    assert result == {"items": [], "count": 0}
    assert wire_bytes(result) <= limit
    assert backend.hits == []
    items, used = tools._budget(records)
    assert items == [] and used == wire_bytes(result)


@pytest.mark.parametrize("delta", [0, 1])
def test_exact_fit_keeps_full_text_without_a_marker(delta):
    rows = [record(text="中文 and English 🙂")]
    expected = result_for(rows)
    limit = wire_bytes(expected) + delta
    tools, backend = tools_for(rows, limit)
    assert tools.recall("query") == expected
    assert backend.hits == [rows[0].id]


def test_one_byte_over_limit_clips_only_the_text():
    rows = [record(text="abcdefghij")]
    expected = result_for(rows)
    limit = wire_bytes(expected) - 1
    tools, _ = tools_for(rows, limit)
    expected["items"][0]["text"] = "abcdef…"
    result = tools.recall("query")
    assert result == expected
    assert wire_bytes(result) == limit
    assert rows[0].text == "abcdefghij"


@pytest.mark.parametrize("text", [
    "中文召回" * 40,
    "🙂🚀" * 50,
    "ABC中文🙂" * 40,
    '\\"\n\t\x00中🙂' * 40,
])
def test_unicode_and_json_escapes_are_charged_after_serialization(text):
    rows = [record(text=text)]
    expected = result_for(rows)
    expected["items"][0]["text"] = ""
    limit = wire_bytes(expected) + 17
    tools, _ = tools_for(rows, limit)
    result = tools.recall("query")
    returned = result["items"][0]["text"]
    assert returned.endswith("…") and text.startswith(returned[:-1])
    assert wire_bytes(result) <= limit
    assert json.loads(json.dumps(result, ensure_ascii=False)) == result
    # Exhaustively check the small fixture's prefixes independently of binary search.
    for prefix in range(len(text)):
        candidate = text[:prefix].rstrip() + "…"
        expected["items"][0]["text"] = candidate
        if len(candidate) > len(returned):
            assert wire_bytes(expected) > limit


@pytest.mark.parametrize("room, clipped", [(2, None), (3, "…"), (5, "…"), (6, "中…")])
def test_marker_cost_and_unicode_boundary(room, clipped):
    rows = [record(text="中文" * 10)]
    expected = result_for(rows)
    expected["items"][0]["text"] = ""
    limit = wire_bytes(expected) + room
    tools, backend = tools_for(rows, limit)
    result = tools.recall("query")
    if clipped is None:
        assert result == {"items": [], "count": 0}
        assert backend.hits == []
    else:
        expected["items"][0]["text"] = clipped
        assert result == expected
        assert backend.hits == [rows[0].id]
    assert wire_bytes(result) <= limit


@pytest.mark.parametrize("metadata", ["evidence", "tags"])
def test_oversized_metadata_preserves_rank_prefix_and_is_never_clipped(metadata):
    first = record(text="first")
    if metadata == "evidence":
        first.kind = "lesson"
        # All fields respect the companion Core C-12 Evidence limits.
        first.evidence = {
            "turn_id": "0" * 26, "tool": "shell",
            "result_digest": "sha256:" + "a" * 64, "claim": "中" * 1024,
        }
    else:
        first.tags = [str(i) + "中" * 30 for i in range(16)]
    rows = [first, record(1, text="later row would fit")]
    before = deepcopy(first.to_dict())
    tools, backend = tools_for(rows, 800)
    assert tools.recall("query") == {"items": [], "count": 0}
    assert first.to_dict() == before
    assert backend.hits == []


@pytest.mark.parametrize("count", [10, 20])
@pytest.mark.parametrize("delta", [-1, 0])
def test_aggregate_budget_includes_separators_and_count_digits(count, delta):
    rows = [record(i, text="x") for i in range(count)]
    expected = result_for(rows)
    limit = wire_bytes(expected) + delta
    tools, backend = tools_for(rows, limit)
    result = tools.recall("query", k=count)
    kept = rows if delta == 0 else rows[:-1]
    assert result == result_for(kept)
    assert wire_bytes(result) <= limit
    assert backend.hits == [rec.id for rec in kept]


def test_clipped_lesson_keeps_evidence_and_persisted_rows(tmp_path):
    settings = MemorySettings(data_dir=tmp_path, embedding_dim=8, recall_token_limit=460)
    embedder = FakeEmbedding(dim=8)
    service = MemoryService(settings, embedder=embedder)
    evidence = {
        "turn_id": "0" * 26, "tool": "shell", "result_digest": "sha256:a",
        "claim": "先验证结果",
    }
    try:
        first = record(text="中文教训" * 100, kind="lesson", evidence=evidence,
                       tags=["review"], verified_at=123, embedding=embedder.embed("query"), created_at=2)
        second = record(1, text="later", embedding=embedder.embed("query"), created_at=1)
        for rec in (first, second):
            service.backend.put(rec)
        before = deepcopy(service.backend.get(first.id).to_dict())
        result = service.call_tool("recall", {"query": "query", "k": 2})
        assert result["count"] == 1 and result["items"][0]["id"] == first.id
        item = result["items"][0]
        assert item["text"].endswith("…") and item["text"] != first.text
        assert item["evidence"] == evidence and item["verified_at"] == 123
        assert item["tags"] == ["review"] and item["kind"] == "lesson"
        assert wire_bytes(result) <= settings.recall_token_limit
        assert service.backend.get(first.id).hit_count == 1
        assert service.backend.get(second.id).hit_count == 0
    finally:
        service.close()
    reopened = MemoryService(settings, embedder=embedder)
    try:
        stored = reopened.backend.get(first.id)
        for field in ("text", "evidence", "tags", "kind", "verified_at"):
            assert getattr(stored, field) == before[field]
        assert stored.hit_count == 1 and reopened.backend.get(second.id).hit_count == 0
    finally:
        reopened.close()


def test_real_sdk_envelope_preserves_the_budgeted_result(tmp_path):
    pytest.importorskip("vade_sdk")
    settings = MemorySettings(data_dir=tmp_path, embedding_dim=8, recall_token_limit=300)
    service = MemoryService(settings, embedder=FakeEmbedding(dim=8))
    try:
        service.call_tool("remember", {"text": "中文🙂\\\"\n" * 100})
        expected = service.call_tool("recall", {"query": "中文"})
        envelope = asyncio.run(build_app(service).call_tool("recall", {"query": "中文"}))
        assert envelope["ok"] is True
        assert envelope["result"] == expected
        assert expected["count"] == 1 and expected["items"][0]["text"].endswith("…")
        assert wire_bytes(envelope["result"]) <= settings.recall_token_limit
    finally:
        service.close()
