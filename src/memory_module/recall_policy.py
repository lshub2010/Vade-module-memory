"""Optional per-connection read ceilings; no access to sessions or transcripts."""
from __future__ import annotations

import weakref
from dataclasses import replace
from typing import Any, Mapping


FIELDS = {
    "recall_k_max": {"type": "integer", "minimum": 1, "maximum": 20},
    # RFC-0018 reserves credential-like field names. This is an integer count.
    "recall_unit_limit": {"type": "integer", "minimum": 200, "maximum": 2000},
}


class RecallPolicy:
    """Apply only complete, authenticated snapshots supplied by the adapter."""

    def __init__(self, service: Any) -> None:
        self._service = service
        self._link: Any = None
        self._revision = 0

    def ready(self, link: Any) -> bool:
        return link is not None and self._link is not None and self._link() is link

    def receive(self, link: Any, revision: int, values: Mapping[str, Any]) -> bool:
        if (link is None or type(revision) is not int or revision <= 0
                or (self.ready(link) and revision <= self._revision)
                or values.keys() != FIELDS.keys()
                or any(type(values[key]) is not int
                       or not spec["minimum"] <= values[key] <= spec["maximum"]
                       for key, spec in FIELDS.items())):
            return False
        ref = weakref.ref(link)
        service = self._service
        current = service.settings
        updated = replace(
            current,
            recall_k_max=min(current.recall_k_max, values["recall_k_max"]),
            recall_token_limit=min(current.recall_token_limit, values["recall_unit_limit"]),
        )
        # No new client, database, event subscription, or write. Do not share
        # revision state with the unrelated evolve configuration channels.
        service.settings = service.rpc.settings = service.tools.settings = updated
        self._link, self._revision = ref, revision
        return updated != current
