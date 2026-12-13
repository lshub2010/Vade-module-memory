"""`turn_review`: side-channel reflection over skeletons, staging only.

Runs every `nudge_interval` turns on the same `session.turn` stream (M4b §六·五
— no new event topic). The input is the per-session ring buffer of *skeletons*,
never the transcript: one turn contributes a state, tool names, and the first
and last sentence clipped to 80 characters. That is enough to see "third retry
succeeded" or "switched from plan A to B" without keeping raw text around.

Every output goes to `staging`, never `session` and never `global`: a review is
a model inference, and inferences must pass consolidate's promotion gate. The
call runs in a 30 s `wait_for`; timeout, provider error or two parse failures
log `evolve_degraded` and return — `turn_end` is never blocked.
"""

from __future__ import annotations

import json
import logging
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from ..errors import MemoryFailure
from ..store import ULID_RE, MemoryBackend, content_hash
from ..tools import estimate_tokens
from .config import DEFAULT_NAMESPACE, LESSON_NAMESPACE, EvolveSettings
from .lessons import Observation, corrected, failed, lesson_row, observations
from .llm import DailyBudget, EvolveLLM, LlmCallable

__all__ = [
    "Skeleton",
    "ReviewOutcome",
    "TurnReviewer",
    "build_skeleton",
    "MAX_CANDIDATES",
    "MAX_PROMPT_TOKENS",
]

MAX_CANDIDATES = 3
MAX_PROMPT_TOKENS = 1500
MAX_SKELETON_TOKENS = 120
# EvolveLLM appends a 200-character parse error and a fixed retry instruction.
_RETRY_RESERVE = 80
MAX_TOOL_NAMES = 6
MAX_SKELETON_SENTENCE = 80
MAX_CANDIDATE_CHARS = 500
#: A single review is one session's observation; it is not verified evidence.
#: Consolidate still requires two distinct sessions for fact/preference.
REVIEW_CONFIDENCE = 0.55

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")
_log = logging.getLogger("memory_module.evolve")

_REVIEW_PROMPT = """你是记忆系统的旁路复盘器。输入只有最近若干轮的结构化骨架（没有原文）。
任务：从状态变化里识别值得长期记住的事实/偏好，以及至多一条可复用教训。

硬规则：
- 只输出一个 JSON 对象，不要 markdown 代码块，不要解释。
- 多数情况下应当什么都不产出；宁少勿滥，产出率高说明阈值太低。
- candidates 最多 3 条；lesson 最多 1 条，且 evidence.turn_id 必须来自输入骨架，否则 lesson 为 null。
- 不要复述过程，只写可复用的结论。
- summary_delta 只写这几轮新增的结论或转折，不重复已有摘要。

JSON 形状：
{"candidates":[{"text":"...","kind":"fact|preference","importance":4}],
 "lesson":{"when":"...","do":"...","pitfall":"...","verify":"...",
           "evidence":{"turn_id":"...","tool":"...","claim":"..."}},
 "summary_delta":"..."}

轮次骨架：
"""


@dataclass(frozen=True)
class Skeleton:
    """One turn's structural residue (M4b §六·五)."""

    turn_id: str
    state: str
    tool_names: tuple[str, ...] = ()
    first_sentence: str = ""
    last_sentence: str = ""
    error_flag: bool = False
    # Local join keys only, never part of the six-field LLM projection.
    observed: tuple[Observation, ...] = field(default=(), repr=False)
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "state": self.state,
            "tool_names": list(self.tool_names),
            "first_sentence": self.first_sentence,
            "last_sentence": self.last_sentence,
            "error_flag": self.error_flag,
        }


@dataclass
class ReviewOutcome:
    status: str
    turns: int = 0
    candidates: int = 0
    lessons: int = 0
    deduped: int = 0
    dropped: int = 0
    retried: bool = False
    error: str | None = None
    summary_chars: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "turns": self.turns,
            "candidates": self.candidates,
            "lessons": self.lessons,
            "deduped": self.deduped,
            "dropped": self.dropped,
            "retried": self.retried,
            "error": self.error,
            "summary_chars": self.summary_chars,
        }


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: max(0, limit - 1)].rstrip() + "…"


def _sentence_edges(text: str) -> tuple[str, str]:
    if not text or not text.strip():
        return "", ""
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text)]
    parts = [part for part in parts if part]
    if not parts:
        return "", ""
    return _clip(parts[0], MAX_SKELETON_SENTENCE), _clip(parts[-1], MAX_SKELETON_SENTENCE)


def build_skeleton(payload: Mapping[str, Any]) -> Skeleton:
    """Turn a `session.turn` payload into the only shape review may see."""
    user_text = payload.get("user_text")
    first, last = _sentence_edges(user_text if isinstance(user_text, str) else "")

    tool_names: list[str] = []
    error_flag = False
    calls = payload.get("tool_calls")
    if isinstance(calls, list):
        for call in calls[:16]:
            if not isinstance(call, Mapping):
                continue
            name = call.get("tool") or call.get("name")
            if (isinstance(name, str) and 0 < len(name) <= 128
                    and name not in tool_names and len(tool_names) < MAX_TOOL_NAMES):
                tool_names.append(name)
            if call.get("ok") is False:
                error_flag = True

    state = payload.get("state")
    state = state if isinstance(state, str) and 0 < len(state) <= 32 else "unknown"
    error_flag = error_flag or state in ("failed", "interrupted") or bool(payload.get("error_flag"))
    turn_id = payload.get("turn_id")
    frame = Skeleton(
        turn_id=turn_id if isinstance(turn_id, str) and len(turn_id) <= 128 else "",
        state=state,
        tool_names=tuple(tool_names),
        error_flag=error_flag,
        failed=failed(payload) or corrected(payload),
    )

    def fits(item: Skeleton) -> bool:
        return estimate_tokens(json.dumps(item.to_dict(), ensure_ascii=False)) <= MAX_SKELETON_TOKENS

    # Measure the actual escaped representation. Never truncate an identifier
    # into a different valid identifier. If necessary drop optional names first.
    while frame.tool_names and not fits(frame):
        frame = replace(frame, tool_names=frame.tool_names[:-1])
    if not fits(frame):
        frame = replace(frame, turn_id="", state="unknown")
    frame = replace(frame, observed=observations(payload, frame.to_dict()))
    full = replace(frame, first_sentence=first, last_sentence=last)
    if fits(full):
        return full
    low, high = 0, max(len(first), len(last))
    while low < high:
        n = (low + high + 1) // 2
        if fits(replace(frame, first_sentence=first[:n], last_sentence=last[:n])):
            low = n
        else:
            high = n - 1
    return replace(frame, first_sentence=first[:low], last_sentence=last[:low])


def _validate_review(payload: Mapping[str, Any]) -> None:
    candidates = payload.get("candidates", [])
    if candidates is None:
        candidates = []
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")
    lesson = payload.get("lesson")
    if lesson is not None and not isinstance(lesson, Mapping):
        raise ValueError("lesson must be an object or null")
    delta = payload.get("summary_delta", "")
    if delta is not None and not isinstance(delta, str):
        raise ValueError("summary_delta must be a string")


class TurnReviewer:
    """Per-session skeleton ring buffer + the review call."""

    def __init__(
        self,
        backend: MemoryBackend,
        settings: EvolveSettings,
        *,
        llm: LlmCallable | None,
        embedder: Any = None,
        clock: Any = None,
        namespace: str = DEFAULT_NAMESPACE,
        logger: logging.Logger | None = None,
        timeout_s: float = 30.0,
        token_budget: DailyBudget | None = None,
    ) -> None:
        self.backend = backend
        self.settings = settings
        self.embedder = embedder
        self.namespace = namespace
        self._log = logger or _log
        self._llm = EvolveLLM(
            llm, settings, clock=clock, timeout_s=timeout_s, logger=self._log, budget=token_budget
        )
        self._buffers: dict[str, deque[Skeleton]] = {}
        self._counts: dict[str, int] = {}
        self._summaries: dict[str, str] = {}

    # -------------------------------------------------------------- inspect
    def turns_seen(self, session_id: str) -> int:
        return int(self._counts.get(session_id, 0))

    def buffered(self, session_id: str) -> list[Skeleton]:
        return list(self._buffers.get(session_id, ()))

    def rolling_summary(self, session_id: str) -> str:
        return self._summaries.get(session_id, "")

    def reconfigure(self, settings: EvolveSettings) -> None:
        """Resize existing rings without resetting counters or budget state."""
        self.settings = settings
        for sid, buffer in self._buffers.items():
            self._buffers[sid] = deque(buffer, maxlen=settings.nudge_interval)

    def mark_negative(self, session_id: str, turn_id: str) -> None:
        for index, item in enumerate(self._buffers.get(session_id, ())):
            if item.turn_id == turn_id:
                self._buffers[session_id][index] = replace(item, failed=True, error_flag=True)

    def forget_all(self) -> None:
        self._buffers.clear()
        self._counts.clear()
        self._summaries.clear()

    def forget(self, session_id: str) -> None:
        self._buffers.pop(session_id, None)
        self._counts.pop(session_id, None)
        self._summaries.pop(session_id, None)

    def set_llm(self, llm: LlmCallable | None) -> None:
        """Rebind the model callable after a hot config change (RFC-0018)."""
        self._llm.set_call(llm)

    # ----------------------------------------------------------------- entry
    async def on_turn(self, payload: Mapping[str, Any] | None) -> ReviewOutcome:
        try:
            return await self._on_turn(payload)
        except Exception as exc:  # noqa: BLE001 - the evolver never breaks a session
            self._log.warning(
                "evolve_degraded trigger=turn_review reason=%s", type(exc).__name__
            )
            return ReviewOutcome(status="degraded", error="internal")

    async def _on_turn(self, payload: Mapping[str, Any] | None) -> ReviewOutcome:
        if not self.settings.enabled:
            self._log.info("evolve disabled: turn_review skipped")
            return ReviewOutcome(status="disabled")
        data = payload if isinstance(payload, Mapping) else {}
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not ULID_RE.match(session_id):
            self._log.warning("evolve_degraded trigger=turn_review reason=invalid_session_id")
            return ReviewOutcome(status="ignored")

        buffer = self._buffers.get(session_id)
        if buffer is None:
            buffer = deque(maxlen=self.settings.nudge_interval)
            self._buffers[session_id] = buffer
        skeleton = build_skeleton(data)
        hidden = set(self.settings.redact)
        if "user_text" in hidden:
            skeleton = replace(skeleton, first_sentence="", last_sentence="")
        if hidden.intersection({"tool_calls", "tool_names", "tool"}):
            skeleton = replace(skeleton, tool_names=(), observed=())
        if "turn_id" in hidden:
            skeleton = replace(skeleton, turn_id="", observed=())
        if "result_digest" in hidden:
            skeleton = replace(skeleton, observed=())
        buffer.append(skeleton)
        count = self._counts.get(session_id, 0) + 1
        self._counts[session_id] = count
        if count % self.settings.nudge_interval != 0:
            return ReviewOutcome(status="buffered", turns=len(buffer))
        return await self._review(session_id, list(buffer))

    # ------------------------------------------------------------------ call
    async def _review(self, session_id: str, skeletons: Sequence[Skeleton]) -> ReviewOutcome:
        # The hard budget is 1.5k prompt tokens (M4b §六·五). At the default
        # interval ten skeletons fit; a raised interval trims the oldest
        # skeletons rather than blowing the budget (the doc's "don't cut turns"
        # rule assumes the default).
        kept = list(skeletons)
        prompt = self._build_prompt(kept)
        while len(kept) > 1 and estimate_tokens(prompt) > MAX_PROMPT_TOKENS - _RETRY_RESERVE:
            kept = kept[1:]
            prompt = self._build_prompt(kept)
        result = await self._llm.json_call(prompt, validate=_validate_review, label="turn_review")
        if not result.ok:
            return ReviewOutcome(
                status="degraded",
                turns=len(kept),
                retried=result.retried,
                error=result.error,
            )

        payload = result.payload or {}
        existing = {
            (row.kind, row.namespace, row.content_hash) for row in self.backend.staging_list()
        }
        written = 0
        deduped = 0
        dropped = 0

        impaired = any(item.failed for item in skeletons)
        raw_candidates = [] if impaired else payload.get("candidates") or []
        for item in list(raw_candidates)[:MAX_CANDIDATES]:
            if not isinstance(item, Mapping):
                dropped += 1
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                dropped += 1
                continue
            text = _clip(text, MAX_CANDIDATE_CHARS)
            digest = content_hash("staging", "", self.namespace, text)
            if (("fact", self.namespace, digest)) in existing or (
                ("preference", self.namespace, digest)
            ) in existing:
                deduped += 1
                continue
            kind_value = item.get("kind")
            kind = (
                kind_value
                if isinstance(kind_value, str) and kind_value in ("fact", "preference")
                else "fact"
            )
            vector = self._embed(text)
            try:
                self.backend.staging_put(
                    text,
                    self.namespace,
                    session_id,
                    vector,
                    REVIEW_CONFIDENCE,
                    kind=kind,
                )
            except MemoryFailure:
                dropped += 1
                continue
            existing.add((kind, self.namespace, digest))
            written += 1

        lessons = 0
        lesson = payload.get("lesson")
        if isinstance(lesson, Mapping) and (not impaired or self.settings.failure_learning):
            observed = [
                obs for item in kept if not impaired or item.failed for obs in item.observed
            ]
            row = lesson_row(lesson, observed)
            if row is None:
                dropped += 1
            else:
                text, evidence = row
                try:
                    staged = self.backend.stage_lesson_once(
                        text,
                        LESSON_NAMESPACE,
                        session_id,
                        self._embed(text),
                        min(REVIEW_CONFIDENCE, self.settings.lesson_confidence_floor),
                        evidence=evidence,
                    )
                except MemoryFailure:
                    dropped += 1
                else:
                    if staged:
                        lessons = 1
                    else:
                        deduped += 1

        delta = payload.get("summary_delta")
        if isinstance(delta, str):
            self._append_summary(session_id, delta)

        return ReviewOutcome(
            status="reviewed",
            turns=len(kept),
            candidates=written,
            lessons=lessons,
            deduped=deduped,
            dropped=dropped,
            retried=result.retried,
            summary_chars=len(self._summaries.get(session_id, "")),
        )

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _build_prompt(skeletons: Sequence[Skeleton]) -> str:
        return _REVIEW_PROMPT + json.dumps(
            [item.to_dict() for item in skeletons], ensure_ascii=False
        )

    def _embed(self, text: str) -> list[float] | None:
        if self.embedder is None:
            return None
        try:
            return [float(value) for value in self.embedder.embed(text)]
        except Exception:  # noqa: BLE001 - staging allows a NULL embedding
            return None

    def _append_summary(self, session_id: str, delta: str) -> None:
        clean = " ".join(delta.split())
        if not clean:
            return
        current = self._summaries.get(session_id, "")
        merged = f"{current}\n{clean}".strip() if current else clean
        budget = self.settings.summary_char_budget()
        # Over budget: drop the oldest process detail, keep the latest
        # conclusions (M4b §六·五). Never truncate from the tail.
        while len(merged) > budget and "\n" in merged:
            merged = merged.split("\n", 1)[1].lstrip()
        if len(merged) > budget:
            merged = merged[-budget:]
        self._summaries[session_id] = merged
