"""Private AC-66 witnesses, separate from the four-field C-12 Evidence object.

Only the SDK's authenticated event callback opens a collection scope. A model
may propose a locator, but never creates a witness. No transcript, argument,
result body, secret or raw session ID is stored here. Verification is a local
operator command, not an RPC, a tool, or an automatic result of consolidation.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from .errors import MemoryFailure

KEY = "transcript_result_digest_v1"
NAMESPACE = "agent:lessons"
_HEX = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_:./-]{0,127}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_NS = 1_000_000_000
MAX_AGE = 30 * 86400
MAX_WITNESSES = 4096
MAX_PENDING = 1024
REDACTED = frozenset(("result_digest", "tool_calls", "tool_names", "tool", "ok", "turn_id", "session_id"))


def _hash(*items: Any) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _anchor(text: str, proof: Mapping[str, Any]) -> str:
    return _hash("lesson-v1", NAMESPACE, text, proof)


def _valid(proof: Any) -> bool:
    return (isinstance(proof, dict) and proof.keys() == {"turn_id", "tool", "result_digest", "claim"}
            and all(isinstance(x, str) for x in proof.values())
            and bool(_NAME.fullmatch(proof["turn_id"]) and _NAME.fullmatch(proof["tool"])
                     and _DIGEST.fullmatch(proof["result_digest"]))
            and 0 < len(proof["claim"].strip()) <= len(proof["claim"]) <= 1024)


def strip_digests(topic: str, payload: Any) -> Any:
    """Do not pass ungranted locators to the ordinary unverified lesson path."""
    if not isinstance(payload, Mapping):
        return payload

    def clean(turn: Any) -> Any:
        if not isinstance(turn, Mapping) or not isinstance(turn.get("tool_calls"), list):
            return turn
        return {**turn, "tool_calls": [
            {k: v for k, v in call.items() if k != "result_digest"} if isinstance(call, Mapping)
            else call for call in turn["tool_calls"]
        ]}

    data = clean(payload)
    if topic == "session.closed":
        for key in ("turns", "tail"):
            if isinstance(data.get(key), list):
                data = {**data, key: [clean(turn) for turn in data[key]]}
    return data


@dataclass(frozen=True)
class Witness:
    peer: str
    session: str
    turn: str
    tool: str
    result: str
    seen_ns: int


class ResultWitnesses:
    """Bounded join keys, scoped to one live SDK grant and one handler call."""

    def __init__(self) -> None:
        self._pending: OrderedDict[tuple[str, str, str, str], Witness] = OrderedDict()
        self._context: ContextVar[Any] = ContextVar("memory_lesson_delivery", default=None)
        self._live: object | None = None
        self._check_grant: Callable[[], bool] | None = None

    def revoke(self) -> None:
        self._live = None
        self._check_grant = None
        self._pending.clear()

    @contextmanager
    def delivery(self, peer: str, topic: str, data: Mapping[str, Any],
                 *, still_granted: Callable[[], bool] | None = None) -> Iterator[None]:
        """Called synchronously on the original callback task, before any await."""
        session = _hash("session-v1", data["session_id"])
        if not isinstance(peer, str) or not _HEX.fullmatch(peer):
            raise MemoryFailure("PERMISSION_DENIED", "no authenticated Core peer")
        lease = self._live = object()
        self._check_grant = still_granted
        token = self._context.set((lease, peer, session))
        try:
            # A close may cite already observed turns; its repeated projection
            # never mints another witness or reconstructs one after reconnect.
            if topic == "session.turn":
                self._observe(peer, session, data)
            yield
        finally:
            self._context.reset(token)
            self._live = None
            self._check_grant = None
            if topic == "session.closed":
                for key in list(self._pending):
                    if key[:2] == (peer, session):
                        del self._pending[key]

    def _observe(self, peer: str, session: str, data: Mapping[str, Any]) -> None:
        turn = data.get("turn_id")
        calls = data.get("tool_calls")
        if not isinstance(turn, str) or not _NAME.fullmatch(turn):
            return
        if not isinstance(calls, list) or len(calls) > 16:
            return
        seen: set[str] = set()
        valid: dict[str, str] = {}
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            tool, result = call.get("tool"), call.get("result_digest")
            if not isinstance(tool, str) or not _NAME.fullmatch(tool):
                continue
            if tool in seen:
                valid.pop(tool, None)  # turn + tool cannot disambiguate repeated calls
                continue
            seen.add(tool)
            if call.get("ok") is True and isinstance(result, str) and _DIGEST.fullmatch(result):
                valid[tool] = _hash("result-v1", result)
        for tool, result in valid.items():
            key = peer, session, turn, tool
            self._pending.setdefault(key, Witness(peer, session, turn, tool, result, time.time_ns()))
            if len(self._pending) > MAX_PENDING:
                self._pending.popitem(last=False)

    def resolve(self, session_id: str, proof: dict[str, Any]) -> Witness | None:
        current = self._context.get()
        if not current or self._live is not current[0] or not _valid(proof):
            return None
        # A slow review must not outlive the grant, and a task that merely
        # inherited the context cannot spend the original handler's proof.
        if self._check_grant is not None and not self._check_grant():
            return None
        _, peer, session = current
        if session != _hash("session-v1", session_id):
            return None
        item = self._pending.get((peer, session, proof["turn_id"], proof["tool"]))
        if (item is None or item.result != _hash("result-v1", proof["result_digest"])
                or not 0 <= time.time_ns() - item.seen_ns <= 3600 * _NS):
            return None
        return item


def add_witness(db: sqlite3.Connection, item: Witness, text: str,
                proof: dict[str, Any], *, first: bool) -> bool:
    """Called under the store's write transaction; no private DDL before opt-in."""
    if not _valid(proof) or proof["tool"] != item.tool:
        return False
    db.execute("""
        CREATE TABLE IF NOT EXISTS lesson_witnesses (
            anchor TEXT NOT NULL, slot INTEGER NOT NULL CHECK(slot IN (1,2)),
            peer TEXT NOT NULL, session TEXT NOT NULL, turn_id TEXT NOT NULL,
            tool_hash TEXT NOT NULL, result_hash TEXT NOT NULL UNIQUE,
            seen_ns INTEGER NOT NULL, confirmed_at INTEGER,
            PRIMARY KEY(anchor,slot), UNIQUE(peer,session,turn_id,tool_hash)
        )
    """)
    db.execute("DELETE FROM lesson_witnesses WHERE seen_ns<?", (time.time_ns() - MAX_AGE * _NS,))
    anchor, tool_hash = _anchor(text, proof), _hash("tool-v1", item.tool)
    if first:
        if (item.turn != proof["turn_id"] or item.result != _hash("result-v1", proof["result_digest"])):
            return False
    else:
        origin = db.execute(
            "SELECT * FROM lesson_witnesses WHERE anchor=? AND slot=1", (anchor,),
        ).fetchone()
        if (origin is None or origin["peer"] != item.peer or origin["session"] != item.session
                or origin["tool_hash"] != tool_hash or origin["turn_id"] == item.turn
                or origin["result_hash"] == item.result or origin["seen_ns"] >= item.seen_ns
                or origin["confirmed_at"] is not None):
            return False
    if db.execute("SELECT count(*) FROM lesson_witnesses").fetchone()[0] >= MAX_WITNESSES:
        return False
    return db.execute("""
        INSERT OR IGNORE INTO lesson_witnesses
        (anchor,slot,peer,session,turn_id,tool_hash,result_hash,seen_ns)
        VALUES(?,?,?,?,?,?,?,?)
    """, (anchor, 1 if first else 2, item.peer, item.session, item.turn,
          tool_hash, item.result, item.seen_ns)).rowcount == 1


def discard(db: sqlite3.Connection, text: str, proof: dict[str, Any] | None) -> None:
    if proof and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lesson_witnesses'"
    ).fetchone():
        db.execute("DELETE FROM lesson_witnesses WHERE anchor=?", (_anchor(text, proof),))


def verify_local(path: Path, memory_id: str, session_id: str, confirm: str | None) -> dict[str, Any]:
    """Read-only preview or one atomically confirmed 0.8 transition, offline.

    Do not initialize a normal service here. It would run startup purge and
    embedding metadata checks, unrelated to the single row under review.
    """
    denied = MemoryFailure("PERMISSION_DENIED", "no matching pair of eligible observations")
    if path.is_symlink() or not path.is_file():
        raise denied
    mode = "ro" if confirm is None else "rw"
    uri = path.resolve().as_uri() + "?mode=" + mode
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN" if confirm is None else "BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT text,evidence,created_at,confidence FROM memories
                 WHERE id=? AND kind='lesson' AND layer='global' AND namespace=?
                   AND source='evolve' AND session_id='' AND deleted_at IS NULL
                   AND superseded_by IS NULL AND verified_at IS NULL AND confidence BETWEEN 0 AND 0.6
            """, (memory_id, NAMESPACE)).fetchone()
            if row is None:
                raise denied
            proof = json.loads(row["evidence"])
            if not _valid(proof):
                raise denied
            anchor = _anchor(row["text"], proof)
            pair = db.execute("""
                SELECT * FROM lesson_witnesses
                 WHERE anchor=? AND session=? AND confirmed_at IS NULL ORDER BY slot
            """, (anchor, _hash("session-v1", session_id))).fetchall()
            if len(pair) != 2:
                raise denied
            first, second = pair
            now = time.time_ns()
            if (first["slot"] != 1 or second["slot"] != 2 or first["peer"] != second["peer"]
                    or not _HEX.fullmatch(first["peer"])
                    or first["tool_hash"] != second["tool_hash"]
                    or first["tool_hash"] != _hash("tool-v1", proof["tool"])
                    or first["turn_id"] != proof["turn_id"] or first["turn_id"] == second["turn_id"]
                    or first["result_hash"] != _hash("result-v1", proof["result_digest"])
                    or first["result_hash"] == second["result_hash"]
                    or not now - MAX_AGE * _NS <= first["seen_ns"] < second["seen_ns"] <= now
                    or row["created_at"] > now // _NS):
                raise denied
            challenge = _hash("approve-v1", memory_id, dict(first), dict(second),
                              row["created_at"], row["confidence"])
            if confirm is None:
                return {"id": memory_id, "status": "unverified", "text": row["text"],
                        "claim": proof["claim"], "tool": proof["tool"],
                        "turn_ids": [first["turn_id"], second["turn_id"]],
                        "core_fingerprint": first["peer"], "confirmation": challenge}
            if not _HEX.fullmatch(confirm) or not hmac.compare_digest(confirm, challenge):
                raise denied
            stamp = now // _NS
            if db.execute("""
                UPDATE memories SET confidence=0.8, verified_at=?
                 WHERE id=? AND verified_at IS NULL AND deleted_at IS NULL AND superseded_by IS NULL
            """, (stamp, memory_id)).rowcount != 1:
                raise denied
            if db.execute("""
                UPDATE lesson_witnesses SET confirmed_at=? WHERE anchor=? AND confirmed_at IS NULL
            """, (stamp, anchor)).rowcount != 2:
                raise denied
            return {"id": memory_id, "status": "verified", "confidence": 0.8, "verified_at": stamp}
    except (sqlite3.Error, OSError, ValueError, TypeError):
        raise denied from None
