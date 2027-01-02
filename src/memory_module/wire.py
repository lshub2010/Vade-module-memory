"""Shared C-01/C-05 reply budget, independent of the network SDK."""

from __future__ import annotations

import json
from typing import Any

# A v1 frame carries at most 65,519 plaintext bytes. Keep headroom for both
# tool and JSON-RPC envelopes; JSON escaping matters as much as UTF-8 length.
MAX_RESULT_BYTES = 60 * 1024


def wire_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
