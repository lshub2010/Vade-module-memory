"""Join a proposed lesson to an observed result, never to model-authored proof.

Only the current projection's locators are eligible. The model neither sees
nor supplies the trusted digest. Today's C-06 sends args_digest only, so lack
of result evidence must safely produce no lesson, even on a failed turn.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

Observation = tuple[str, str, str]
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def failed(turn: Mapping[str, Any]) -> bool:
    return turn.get("state") == "failed" or bool(turn.get("negative"))


def corrected(turn: Mapping[str, Any]) -> bool:
    return bool(turn.get("self_corrected") or turn.get("self_correction"))


def observations(
    turn: Mapping[str, Any], visible: Mapping[str, Any]
) -> tuple[Observation, ...]:
    """Accept unambiguous, bounded locators; never retain call arguments or bodies."""
    turn_id = visible.get("turn_id")
    names = visible.get("tool_names") or ()
    calls = turn.get("tool_calls")
    if not isinstance(turn_id, str) or not 1 <= len(turn_id) <= 128:
        return ()
    if turn_id != turn.get("turn_id") or not turn_id.strip():
        return ()
    if not isinstance(calls, list) or len(calls) > 16:
        return ()
    seen: set[str] = set()
    valid: dict[str, str] = {}
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = call.get("tool")
        if not isinstance(name, str) or not name.strip() or len(name) > 128 or name not in names:
            continue
        if name in seen:
            # The model cannot disambiguate two calls with one turn/tool pair.
            valid.pop(name, None)
            continue
        seen.add(name)
        digest = call.get("result_digest")
        if isinstance(call.get("ok"), bool) and isinstance(digest, str) and _DIGEST.fullmatch(digest):
            valid[name] = digest
    return tuple((turn_id, name, digest) for name, digest in valid.items())


def lesson_row(
    item: Mapping[str, Any], observed: Sequence[Observation]
) -> tuple[str, dict[str, str]] | None:
    """The four prose sections belong in text, not C-12 Evidence."""
    raw = item.get("evidence")
    if not isinstance(raw, Mapping):
        return None
    turn_id, tool, claim = (raw.get(key) for key in ("turn_id", "tool", "claim"))
    if not isinstance(turn_id, str) or not isinstance(tool, str):
        return None
    if not isinstance(claim, str) or not claim.strip() or len(claim) > 1024:
        return None
    matches = [digest for tid, name, digest in observed if (tid, name) == (turn_id, tool)]
    if len(matches) != 1 or raw.get("result_digest", matches[0]) != matches[0]:
        return None
    parts = []
    for key in ("when", "do", "pitfall", "verify"):
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        parts.append(" ".join(value.split()))
    when, action, pitfall, verify = parts
    head = when if when.endswith("时") else f"当{when}时"
    text = f"{head}，{action}；注意：{pitfall}；验证：{verify}"
    if len(text) > 500:
        return None  # clipping could drop the verification step
    return text, {
        "turn_id": turn_id, "tool": tool, "result_digest": matches[0], "claim": claim.strip(),
    }
