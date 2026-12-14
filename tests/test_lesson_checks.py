"""AC-66 private local checks. No SDK, internet, model, shell, or live database."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pytest

from memory_module import lesson_checks as checks
from memory_module.embed import FakeEmbedding
from memory_module.errors import MemoryFailure
from memory_module.evolve.config import EvolveSettings
from memory_module.rpc import MEMORY_RPC_METHODS
from memory_module.server import MemoryService, TOOL_METADATA
from memory_module.settings import MemorySettings
from memory_module.store import new_ulid, storage_session_id

SID = "a" * 32
SESSION = storage_session_id(SID)
OTHER = storage_session_id("b" * 32)
PEER = "1" * 64
BODY = "当清点笔记时，确认笔记本；注意：不要假定存在笔记；验证：核对数量"
CLAIM = "预期的笔记不存在"
TOOL = "notes_count"
FIRST = "sha256:" + "a" * 64
SECOND = "sha256:" + "b" * 64
ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def service(tmp_path, ceiling=0.6):
    svc = MemoryService(MemorySettings(data_dir=tmp_path, embedding_dim=8),
                        embedder=FakeEmbedding(dim=8),
                        evolve=EvolveSettings(enabled=True, lesson_confidence_floor=ceiling))
    try:
        yield svc
    finally:
        svc.close()


def evidence(n, *, tool=TOOL, claim=CLAIM, digest=None):
    return dict(turn_id=f"T{n}", tool=tool, result_digest=digest or (FIRST if n == 1 else SECOND),
                claim=claim)


def payload(proof, sid=SESSION, **call):
    return dict(session_id=sid, turn_id=proof["turn_id"], state="failed", tool_calls=[{
        "tool": proof["tool"], "result_digest": proof["result_digest"], "ok": True,
        "args_digest": "ARGS_NOT_EVIDENCE", **call,
    }])


def stage(backend, sid, proof, text=BODY):
    return backend.stage_lesson_once(text, checks.NAMESPACE, sid, [1.0] * 8, 0.98, evidence=proof)


def deliver(backend, ledger, n, *, sid=SESSION, peer=PEER, proof=None, text=BODY, turn=None):
    proof = proof or evidence(n)
    with ledger.delivery(peer, "session.turn", turn or payload(proof, sid)):
        return stage(backend, sid, proof, text)


def first_lesson(svc, *, promote=True):
    ledger = svc.backend.configure_lessons(svc.evolve.lesson_confidence_floor, collect=True)
    assert deliver(svc.backend, ledger, 1)
    staged, = svc.backend.staging_list()
    if not promote:
        return ledger, staged.id
    assert svc.worker.pipeline.consolidate().lessons == 1
    found, = svc.backend.admin_list(status="active", namespace=checks.NAMESPACE)[0]
    assert found.confidence <= 0.6 and found.verified_at is None
    return ledger, found.id


def pair(tmp_path):
    with service(tmp_path) as svc:
        ledger, mid = first_lesson(svc)
        assert not deliver(svc.backend, ledger, 2)
        assert svc.backend.staging_list() == []
        assert svc.backend.get(mid).verified_at is None
        assert svc.worker.pipeline.consolidate().lessons == 0
    return mid


def cli(tmp_path, mid, *args, sid=SID, expected=0, **env):
    child = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT / "src"),
             "MEMORY_DATA_DIR": str(tmp_path), "MEMORY_EVOLVE_ENABLED": "1",
             "MEMORY_EVOLVE_RESULT_EVIDENCE": "1", "PYTHONUTF8": "1", **env}
    cmd = [sys.executable, "-m", "memory_module.evolve", "verify-lesson",
           "--id", mid, "--session-id", sid, *args]
    run = subprocess.run(cmd, env=child, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert run.returncode == expected, run.stderr
    assert FIRST not in run.stdout + run.stderr and SECOND not in run.stdout + run.stderr
    if expected != 0:
        assert not run.stdout and BODY not in run.stderr and CLAIM not in run.stderr
        return None
    return json.loads(run.stdout)


def test_offline_cli_preview_confirmation_and_recall_on_restart(tmp_path):
    mid = pair(tmp_path)
    preview = cli(tmp_path, mid)
    assert preview["text"] == BODY and preview["claim"] == CLAIM
    assert preview["turn_ids"] == ["T1", "T2"] and preview["core_fingerprint"] == PEER
    assert preview["status"] == "unverified"
    token = preview["confirmation"]
    cli(tmp_path, mid, sid="b" * 32, expected=1)
    cli(tmp_path, mid, "--confirm", "0" * 64, expected=1)
    cli(tmp_path, mid, "--confirm", token, sid="b" * 32, expected=1)
    assert cli(tmp_path, mid) == preview
    with service(tmp_path) as svc:
        assert svc.backend.get(mid).verified_at is None
        assert svc.backend.get(mid).confidence <= 0.6
    verified = cli(tmp_path, mid, "--confirm", token)
    assert verified["confidence"] == 0.8 and verified["status"] == "verified"
    cli(tmp_path, mid, "--confirm", token, expected=1)
    with service(tmp_path) as svc:
        row, = svc.call_tool("recall", {"query": BODY, "namespace": checks.NAMESPACE})["items"]
        assert row["verified_at"] == verified["verified_at"] and row["confidence"] == 0.8
        assert row["evidence"] == evidence(1)
        assert not any("verif" in name for name in (*TOOL_METADATA, *MEMORY_RPC_METHODS))
        with pytest.raises(MemoryFailure):
            svc.handle_rpc("memory/admin_verify", {"id": mid})
        rows = svc.backend._conn.execute("SELECT * FROM lesson_witnesses").fetchall()
        assert len(rows) == 2 and all(r["confirmed_at"] == verified["verified_at"] for r in rows)
        stored = json.dumps([dict(r) for r in rows], ensure_ascii=False)
        assert not any(value in stored for value in (SID, SESSION, BODY, CLAIM, TOOL, FIRST, SECOND))


@pytest.mark.parametrize("env", [
    {"MEMORY_EVOLVE_ENABLED": "0"}, {"MEMORY_EVOLVE_RESULT_EVIDENCE": "0"},
    {"MEMORY_EVOLVE_REDACT": "result_digest"}, {"MEMORY_EVOLVE_REDACT": "tool_calls"},
])
def test_policy_closed_cli_never_opens_data(tmp_path, env):
    path = tmp_path / "unused"
    cli(path, new_ulid(), expected=2, **env)
    assert not path.exists()


@pytest.mark.parametrize("reason", [
    "session", "peer", "claim", "tool", "same-turn", "same-digest", "both-replayed",
    "changed-text", "failed-call", "ambiguous", "unconfirmed-model", "revoked",
    "ungranted", "mismatched-session", "close-only", "missing-digest", "invalid-digest",
])
def test_no_substitute_for_a_distinct_genuine_observation(tmp_path, reason):
    with service(tmp_path) as svc:
        db = svc.backend
        ledger, mid = first_lesson(svc)
        proof = evidence(2)
        if reason == "session":
            deliver(db, ledger, 2, sid=OTHER)
        elif reason == "peer":
            deliver(db, ledger, 2, peer="2" * 64)
        elif reason == "claim":
            deliver(db, ledger, 2, proof=evidence(2, claim="其他断言"))
        elif reason == "tool":
            deliver(db, ledger, 2, proof=evidence(2, tool="notes_list"))
        elif reason == "same-turn":
            deliver(db, ledger, 2, proof=evidence(1, digest=SECOND))
        elif reason == "same-digest":
            deliver(db, ledger, 2, proof=evidence(2, digest=FIRST))
        elif reason == "both-replayed":
            deliver(db, ledger, 1)
        elif reason == "changed-text":
            deliver(db, ledger, 2, text=BODY + "不同")
        elif reason == "failed-call":
            deliver(db, ledger, 2, turn=payload(proof, ok=False))
        elif reason == "ambiguous":
            data = payload(proof)
            data["tool_calls"] *= 2
            deliver(db, ledger, 2, turn=data)
        elif reason == "unconfirmed-model":
            with ledger.delivery(PEER, "session.turn", payload(proof)):
                assert not stage(db, SESSION, evidence(2, digest="sha256:" + "c" * 64))
        elif reason == "revoked":
            with ledger.delivery(PEER, "session.turn", payload(proof)):
                ledger.revoke()
                assert not stage(db, SESSION, proof)
        elif reason == "ungranted":
            assert not stage(db, SESSION, proof)
        elif reason == "mismatched-session":
            with ledger.delivery(PEER, "session.turn", payload(proof)):
                assert not stage(db, OTHER, proof)
        elif reason == "close-only":
            with ledger.delivery(PEER, "session.closed", {"session_id": SESSION, "turns": [payload(proof)]}):
                assert not stage(db, SESSION, proof)
        elif reason == "missing-digest":
            data = payload(proof)
            del data["tool_calls"][0]["result_digest"]
            deliver(db, ledger, 2, turn=data)
        else:
            deliver(db, ledger, 2, proof=evidence(2, digest="sha256:123"))
        with pytest.raises(MemoryFailure):
            checks.verify_local(db.path, mid, SESSION, None)
        assert db.get(mid).verified_at is None and db.get(mid).confidence <= 0.6


@pytest.mark.parametrize("ceiling", [0.0, 0.4, 0.6, 0.95])
def test_manual_promotion_clamped_and_distinct_from_verification(tmp_path, ceiling):
    with service(tmp_path, ceiling) as svc:
        ledger, staged = first_lesson(svc, promote=False)
        assert not deliver(svc.backend, ledger, 2)
        assert len(svc.backend.staging_list()) == 1
        mid = svc.handle_rpc("memory/admin_promote", {"id": staged, "by": "tester"})["id"]
        row = svc.backend.get(mid)
        assert row.confidence == min(ceiling, 0.6) and row.verified_at is None
        assert checks.verify_local(svc.backend.path, mid, SESSION, None)["status"] == "unverified"


def test_restore_does_not_resurrect_a_pending_confirmation(tmp_path):
    mid = pair(tmp_path)
    token = cli(tmp_path, mid)["confirmation"]
    with service(tmp_path) as svc:
        assert svc.backend.admin_archive(mid, "撤回", "local")
        assert svc.backend._conn.execute("SELECT count(*) FROM lesson_witnesses").fetchone()[0] == 0
        assert svc.backend.admin_restore(mid, "local")
    cli(tmp_path, mid, "--confirm", token, expected=1)


@pytest.mark.parametrize("column", ["text", "evidence", "superseded_by", "source", "created_at"])
def test_stale_preview_does_not_authorize_modified_row(tmp_path, column):
    mid = pair(tmp_path)
    path = tmp_path / "memory.db"
    token = checks.verify_local(path, mid, SESSION, None)["confirmation"]
    with sqlite3.connect(path) as db:
        value = {"text": "changed", "evidence": json.dumps(evidence(1, claim="changed")),
                 "superseded_by": new_ulid(), "source": "import", "created_at": 1}[column]
        db.execute(f"UPDATE memories SET {column}=? WHERE id=?", (value, mid))
    with pytest.raises(MemoryFailure):
        checks.verify_local(path, mid, SESSION, token)


def test_pair_expiry_and_single_use_under_concurrent_confirmation(tmp_path, monkeypatch):
    mid = pair(tmp_path)
    path = tmp_path / "memory.db"
    token = checks.verify_local(path, mid, SESSION, None)["confirmation"]
    future = time.time_ns() + (checks.MAX_AGE + 1) * 10**9
    with monkeypatch.context() as patch:
        patch.setattr(checks.time, "time_ns", lambda: future)
        with pytest.raises(MemoryFailure):
            checks.verify_local(path, mid, SESSION, token)

    def attempt(_):
        try:
            return checks.verify_local(path, mid, SESSION, token)["status"]
        except MemoryFailure:
            return "denied"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == ["denied", "verified"]


def test_no_witness_table_or_proof_for_plain_staging_and_manual_claims(tmp_path):
    with service(tmp_path) as svc:
        db = svc.backend
        stage(db, SESSION, evidence(1))
        stage(db, SESSION, evidence(2))
        assert svc.worker.pipeline.consolidate().lessons == 1
        row, = db.admin_list(status="active", namespace=checks.NAMESPACE)[0]
        assert not db._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='lesson_witnesses'"
        ).fetchone()
        with pytest.raises(MemoryFailure):
            checks.verify_local(db.path, row.id, SESSION, None)


def test_strip_never_mutates_the_core_projection():
    data = payload(evidence(1))
    copied = checks.strip_digests("session.closed", {"turns": [data], "tail": [data]})
    for key in ("turns", "tail"):
        assert "result_digest" not in copied[key][0]["tool_calls"][0]
        assert copied[key][0]["tool_calls"][0]["args_digest"] == "ARGS_NOT_EVIDENCE"
    assert data["tool_calls"][0]["result_digest"] == FIRST


@pytest.mark.parametrize("change", [
    {"tool": 1}, {"turn_id": "x" * 129}, {"result_digest": "x" * 257},
    {"claim": "x" * 1025}, {"claim": []}, {"unknown": "not-C-12"},
])
def test_closed_evidence_contract_applies_to_staging_and_live_rows(tmp_path, change):
    from memory_module.store import MemoryRecord

    with service(tmp_path) as svc:
        proof = {**evidence(1), **change}
        with pytest.raises(MemoryFailure):
            svc.backend.staging_put(BODY, checks.NAMESPACE, SESSION, [1.0] * 8, 0.6,
                                    kind="lesson", evidence=proof)
        with pytest.raises(MemoryFailure):
            svc.backend.put(MemoryRecord("", "global", checks.NAMESPACE, "", BODY,
                                         kind="lesson", evidence=proof, embedding=[1.0] * 8))


def test_general_put_cannot_assert_verified_and_similarity_ties_prefer_facts(tmp_path):
    from memory_module.store import MemoryRecord

    with service(tmp_path) as svc:
        record = MemoryRecord("", "global", checks.NAMESPACE, "", BODY, kind="lesson",
                              evidence=evidence(1), embedding=[1.0] * 8, verified_at=1,
                              source="evolve", created_at=200)
        with pytest.raises(MemoryFailure):
            svc.backend.put(record)
        record.verified_at = None
        lid = svc.backend.put(record)
        assert svc.backend.get(lid).confidence == 0.6
        fid = svc.backend.put(MemoryRecord("", "global", "user:default", "", "事实",
                                           embedding=[1.0] * 8, created_at=100))
        assert [r.id for r in svc.backend.search([1.0] * 8, 2, "")] == [fid, lid]
