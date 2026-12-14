"""Protocol adapter: ModuleApp + ToolSpec + the private-RPC surface.

`tools.py` and `store.py` never import the SDK. This file is the only place
that knows `vade_sdk` exists:

1. it turns `MemoryTools`' three methods into `ToolSpec`s (metadata here, JSON
   Schema from the method signature by the SDK);
2. it translates `MemoryFailure` into `vade_sdk.ToolError` with the same C-04
   code;
3. it owns the manifest extras M4b needs: `role=evolve`, `injects=[session_id]`
   and `subscriptions=[session.turn, session.closed]` (M4a §三).

The private RPCs (`memory/read_session`, `memory/admin_*`) are registered via
`ModuleApp.on_rpc`. Session context is read from the SDK, never from tool
arguments. Schema-only apps do not register private handlers.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import os
import sys
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

from . import tools as tools_module
from .embed import EmbeddingClient, LocalHashEmbedding, OpenAIEmbeddingClient
from .errors import MemoryFailure
from .evolve.config import EvolveSettings
from .evolve.openai_compat import OpenAICompatLLM
from .evolve.pipeline import EvolvePipeline
from .evolve.revision_sync import KEY as REVISION_KEY, CloseRevisions
from .evolve.session_policy import BUDGET_LIMITS, LIMITS as SESSION_LIMITS, SessionPolicy, declared_limits
from .evolve.skillgen import SkillGenerator
from .evolve.worker import EvolveWorker
from . import lesson_checks
from .recall_policy import FIELDS as RECALL_FIELDS, RecallPolicy
from .rpc import MEMORY_RPC_METHODS, RpcDispatcher, handle_event as dispatch_event
from .settings import MemorySettings
from .store import MemoryBackend, SqliteBackend, storage_session_id, wire_session_id

__all__ = [
    "MODULE_ID",
    "MODULE_VERSION",
    "MemoryService",
    "build_service",
    "build_embedder",
    "build_evolve_llm",
    "build_app",
    "handle_rpc",
    "handle_event",
    "handle_tools_call",
    "main",
]

MODULE_ID = "com.example.memory"
MODULE_VERSION = "1.0.0"
SUBSCRIPTIONS = ("session.turn", "session.closed")

_log = logging.getLogger("memory_module")

TOOL_METADATA: dict[str, dict[str, Any]] = {
    "remember": {
        "description": "记住一条事实、偏好或结论；同一内容自动去重，不覆盖旧结论",
        "risk": "low",
        "timeout_ms": 15_000,
        "idempotent": True,
    },
    "recall": {
        "description": "按语义检索长期记忆；可选叠加当前会话层",
        "risk": "low",
        "timeout_ms": 15_000,
        "idempotent": True,
    },
    "forget": {
        "description": "软删除一条记忆并写入归档；不可恢复（危险操作）",
        "risk": "high",
        "timeout_ms": 10_000,
        "idempotent": False,
    },
}


def build_embedder(settings: MemorySettings) -> EmbeddingClient:
    if settings.embedding_base_url:
        return OpenAIEmbeddingClient(
            base_url=settings.embedding_base_url,
            model=settings.effective_model,
            dim=settings.embedding_dim,
            api_key_env=settings.api_key_env,
            timeout_s=settings.embedding_timeout_s,
        )
    return LocalHashEmbedding(dim=settings.embedding_dim, model=settings.effective_model)


def build_evolve_llm(
    settings: MemorySettings,
    evolve: EvolveSettings | None = None,
    *,
    logger: Any = None,
) -> Any:
    """The real model callable, or `None` when no upstream is configured.

    Mirrors `build_embedder`: configured ⇒ real client, not configured ⇒ the
    offline path. `None` here is not an error — `EvolveLLM` already handles it
    by logging `evolve_degraded reason=no_llm` and running pure rules, which is
    exactly today's behaviour for every deployment that has not opted in.

    When evolve is *enabled* but has no upstream, that is almost always a
    half-finished setup rather than a choice, so it gets one explicit warning
    instead of degrading silently.
    """
    log = logger or _log
    enabled = bool(evolve is not None and evolve.enabled)
    base_url = (settings.evolve_llm_base_url or "").strip()
    if not enabled:
        # `enabled=false` must stay byte-for-byte silent about model config:
        # no client, no warning, no log noise for the M4a-only deployment.
        return None
    if not base_url:
        log.warning(
            "evolve enabled but MEMORY_EVOLVE_LLM_BASE_URL is unset: "
            "turn_review/session_close/consolidate/skill_evolve will run pure rules"
        )
        return None
    label = str(getattr(evolve, "model", "") or "cheap")
    try:
        client = OpenAICompatLLM(
            base_url=base_url,
            model=settings.effective_evolve_model(label),
            api_key_env=settings.evolve_llm_api_key_env,
            timeout_s=settings.evolve_llm_timeout_s,
            logger=log,
        )
    except ValueError as exc:
        # A bad base_url must not stop the module from starting: the rule layer
        # is still useful and a typo should not take the session path down.
        log.warning("evolve llm disabled: %s", exc)
        return None
    log.info(
        "evolve llm configured endpoint=%s/chat/completions model=%s key_env=%s",
        client.base_url,
        client.model,
        client.api_key_env,
    )
    if not (settings.evolve_llm_model or "").strip():
        # `evolve.model` is a cost label, not a provider id. Falling back to it
        # sends `model: "cheap"` upstream, which most providers answer with 400
        # — and that surfaces as `evolve_degraded` on every trigger instead of
        # a startup error, so it is easy to miss. One warning here beats
        # debugging silent degradation later.
        log.warning(
            "MEMORY_EVOLVE_LLM_MODEL is unset: requests will carry the cost label "
            "%r as the model id, which most providers reject (HTTP 400). "
            "Set MEMORY_EVOLVE_LLM_MODEL to a real model id.",
            client.model,
        )
    return client


class MemoryService:
    """The composition root: backend + embedder + tool bodies + RPC dispatcher."""

    def __init__(
        self,
        settings: MemorySettings | None = None,
        *,
        backend: MemoryBackend | None = None,
        embedder: EmbeddingClient | None = None,
        clock: Any = None,
        evolve: EvolveSettings | None = None,
        llm: Any = None,
        propose: Any = None,
        skill_catalog: Any = None,
    ) -> None:
        self.settings = settings or MemorySettings.from_env()
        self.backend = backend or SqliteBackend(self.settings, clock=clock)
        self.embedder = embedder or build_embedder(self.settings)
        self.tools = tools_module.MemoryTools(self.backend, self.embedder, self.settings, clock=clock)
        #: M4b is optional and off by default (C-18 `[evolve].enabled=false`).
        #: RFC-0017: the dispatcher sees both so `admin_stats` can report the
        #: connection state without re-reading the environment.
        #: Without it, `handle_event` stays exactly M4a's TTL behaviour.
        self.evolve = evolve
        if isinstance(self.backend, SqliteBackend) and evolve is not None:
            self.backend.configure_lessons(evolve.lesson_confidence_floor)
        self._core_evolve_enabled = True  # can only narrow the local opt-in
        self.llm = llm
        #: RFC-0018: last `module/config` revision applied. 0 = none yet.
        self.config_revision = 0
        #: RFC-0018: the values that revision carried. Revisions alone are not a
        #: safe identity: core keeps `_config_pushes` in memory only, so after a
        #: core restart the first push is revision=1 again while this process may
        #: still hold revision=N. Dropping everything with `revision <=
        #: config_revision` then starved the module until core happened to bump
        #: past N. Pairing the revision with the payload makes a resend idempotent
        #: and a restarted core's low revision still land.
        self.config_values: dict[str, Any] = {}
        self.rpc = RpcDispatcher(self.backend, self.settings, evolve=evolve, llm=llm)
        self.worker: EvolveWorker | None = None
        if evolve is not None and evolve.enabled:
            pipeline = EvolvePipeline(
                self.backend,
                evolve,
                llm=llm,
                embedder=self.embedder,
                memory_settings=self.settings,
                clock=clock,
            )
            self.worker = EvolveWorker(
                pipeline,
                evolve,
                skillgen=SkillGenerator(
                    evolve, llm=llm, clock=clock, model=str(evolve.model or ""),
                    token_budget=pipeline.token_budget,
                ),
                propose=propose,
                catalog=skill_catalog,
            )

    def apply_config(self, revision: int, values: Mapping[str, Any]) -> bool:
        """Apply one `module/config` revision (RFC-0018).

        Idempotent by (revision, values): core resends the same revision after a
        reconnect, and re-applying it must not rebuild a working client. Only the
        keys the manifest declared arrive here — core filtered everything else.

        A *newer* revision is not the only thing that may be applied: core's
        revision counter lives in memory, so a restarted core restarts at 1 while
        this process still sits at N. The payload decides in that case — the same
        revision with the same values is a resend, a different payload is a real
        change and must not be dropped.

        Returns `False` when nothing changed, which is not an error.
        """
        resend = dict(values) == self.config_values
        if revision <= self.config_revision and resend:
            return False
        changed = False
        gate = values.get("evolve_enabled", self._core_evolve_enabled)
        if not isinstance(gate, bool):
            raise ValueError("evolve_enabled must be boolean")
        interval = values.get("nudge_interval")
        updated_evolve = self.evolve
        if "nudge_interval" in values and updated_evolve is not None:
            # EvolveSettings rejects booleans and values outside 5..50.
            updated_evolve = replace(updated_evolve, nudge_interval=interval)
        settings = self.settings
        base_url = values.get("evolve_llm_base_url")
        model = values.get("evolve_llm_model")
        updates: dict[str, Any] = {}
        if isinstance(base_url, str) and base_url.strip() != (settings.evolve_llm_base_url or ""):
            updates["evolve_llm_base_url"] = base_url.strip()
        if isinstance(model, str) and model.strip() != (settings.evolve_llm_model or ""):
            updates["evolve_llm_model"] = model.strip()
        if updates:
            # `MemorySettings` is frozen (one immutable snapshot per config), so
            # a revision replaces it rather than mutating it in place.
            settings = replace(settings, **updates)
            self.settings = settings
            changed = True
        if changed:
            # Rebuild the client against the new endpoint. `None` is legal: with
            # no base_url the four triggers fall back to pure rules, which is the
            # documented behaviour and better than keeping a dead client.
            self.llm = build_evolve_llm(settings, self.evolve)
            self.rpc.llm = self.llm
            # RFC-0018: the dispatcher was built with a settings *snapshot*
            # (`RpcDispatcher(self.backend, self.settings, ...)`), so a rebuilt
            # `self.settings` must be pushed into it too. Without this,
            # `memory/admin_stats` keeps reporting the startup endpoint and
            # `evolve.configured` stays false after a config push.
            self.rpc.settings = settings
            # RFC-0018: the worker's consumers (`TurnReviewer`, `SessionSummarizer`,
            # `SkillGenerator`) each built an `EvolveLLM` from the STARTUP callable
            # and never looked at `self.llm` again. Rebuilding only the service
            # client made `admin_stats` say "configured" while every trigger still
            # degraded with `reason=no_llm` — a config that is seen but not applied.
            if self.worker is not None:
                self.worker.set_llm(self.llm)
            _log.info(
                "config applied revision=%s changed=%s configured=%s",
                revision, changed, bool(self.llm),
            )
        elif revision <= self.config_revision:
            # A restarted core re-sends revision=1 with a payload this process has
            # not seen. Recording it without a settings change is still progress:
            # the next resend must be recognised as an idempotent repeat.
            _log.info(
                "config accepted revision=%s after a lower revision=%s (re-run, no change)",
                revision, self.config_revision,
            )
        if self.evolve != updated_evolve:
            self.evolve = updated_evolve
            if self.worker is not None:
                self.worker.update_review_interval(updated_evolve)
            changed = True
        if gate != self._core_evolve_enabled:
            self._core_evolve_enabled = gate
            changed = True
        self.rpc.evolve = self.evolve if gate else None
        self.config_revision = revision
        self.config_values = dict(values)
        return changed

    def call_tool(
        self, name: str, args: Mapping[str, Any] | None = None, *, session_id: str | None = None
    ) -> Any:
        """Invoke one tool with the core-injected session id in scope."""
        function = {
            "remember": self.tools.remember,
            "recall": self.tools.recall,
            "forget": self.tools.forget,
        }.get(name)
        if function is None:
            raise MemoryFailure("NOT_FOUND", f"unknown tool {name!r}")
        payload = dict(args or {})
        required = {
            "remember": ["text"],
            "recall": ["query"],
            "forget": ["id"],
        }[name]
        missing = [key for key in required if key not in payload]
        if missing:
            raise MemoryFailure(
                "INVALID_ARGUMENT",
                f"missing required argument(s) {missing} for tool {name!r}",
            )
        allowed = {
            "remember": {"text", "tags", "scope", "namespace"},
            "recall": {"query", "k", "namespace", "include_session", "include_superseded"},
            "forget": {"id"},
        }[name]
        extra = sorted(set(payload) - allowed)
        if extra:
            # The SDK rejects this from the manifest's additionalProperties=false;
            # direct callers get the same code instead of a TypeError.
            raise MemoryFailure(
                "INVALID_ARGUMENT",
                f"unknown argument(s) {extra}; session_id is injected by core and is not a tool argument",
            )
        key = storage_session_id(session_id) if session_id is not None else None
        with self.tools.session_scope(key):
            return function(**payload)

    def handle_rpc(self, method: str, params: Any = None) -> dict[str, Any]:
        if method == "memory/read_session" and isinstance(params, Mapping):
            params = {**params, "session_id": storage_session_id(params.get("session_id"))}
        return self.rpc.dispatch(method, params)

    def handle_event(self, topic: str, payload: Any = None) -> dict[str, Any]:
        """M4a's event slice only (TTL re-base). Kept sync for existing callers."""
        return self._dispatch_storage_event(topic, self._event_for_storage(topic, payload))

    @staticmethod
    def _event_for_storage(topic: str, payload: Any) -> Any:
        if topic not in SUBSCRIPTIONS or not isinstance(payload, Mapping):
            return payload
        session_id = payload.get("session_id")
        if session_id is None and isinstance(payload.get("session"), Mapping):
            session_id = payload["session"].get("id")
        # C-06 binds an entire close to the envelope. Do not consume a
        # conflicting nested identity, even if its turn_id happens to match.
        if topic == "session.closed":
            for field in ("turns", "tail"):
                rows = payload.get(field)
                if isinstance(rows, list) and any(
                    isinstance(row, Mapping) and row.get("session_id", session_id) != session_id
                    for row in rows
                ):
                    raise MemoryFailure("INVALID_ARGUMENT", "conflicting close event session")
        return {**payload, "session_id": storage_session_id(session_id)}

    def _dispatch_storage_event(self, topic: str, payload: Any) -> dict[str, Any]:
        reply = dispatch_event(self.backend, topic, payload)
        if "session_id" in reply:
            reply["session_id"] = wire_session_id(reply["session_id"])
        return reply

    async def handle_event_async(self, topic: str, payload: Any = None) -> dict[str, Any]:
        """M4a's TTL handling **and** the M4b worker, in that order.

        The TTL re-base must happen even when evolve is enabled: it is storage
        bookkeeping, not an evolution trigger. Evolve runs after it so a closed
        session's summary sees the same row state the TTL path just wrote.
        """
        payload = self._event_for_storage(topic, payload)
        result = self._dispatch_storage_event(topic, payload)
        worker = self.worker
        if worker is None or not worker.enabled or not self._core_evolve_enabled:
            return result
        evolved = await worker.on_event(topic, payload)
        return {**result, "evolve": evolved}

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if callable(close):
            close()


def build_service(settings: MemorySettings | None = None, **kwargs: Any) -> MemoryService:
    """Construct the service; `evolve=`/`llm=`/`propose=` are forwarded to M4b."""
    return MemoryService(settings, **kwargs)


def _adapt(
    fn: Callable[..., Any],
    *,
    service: MemoryService | None = None,
    name: str = "",
    ready: Callable[[], bool] | None = None,
) -> Callable[..., Any]:
    """Translate `MemoryFailure` into the SDK's `ToolError` (same code).

    When a service is present, route through `MemoryService.call_tool` so the
    core-injected `ctx.session_id` is applied; the raw function path remains
    for the schema-only app (manifest generation must not open SQLite).
    """
    from vade_sdk import ToolError

    def invoke(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if ready is not None and not ready():
            raise ToolError("UNAVAILABLE", "waiting for the authenticated recall policy")
        if service is not None and name:
            try:
                bound = inspect.signature(fn).bind(*args, **kwargs)
                bound.apply_defaults()
            except TypeError as exc:
                raise ToolError("INVALID_ARGUMENT", str(exc)) from None
            from vade_sdk import current_call_context

            ctx = current_call_context()
            session_id = ctx.get("session_id") if isinstance(ctx, Mapping) else None
            try:
                return service.call_tool(
                    name,
                    dict(bound.arguments),
                    session_id=session_id if isinstance(session_id, str) else None,
                )
            except MemoryFailure as exc:
                raise ToolError(exc.code, exc.message) from None
        try:
            return fn(*args, **kwargs)
        except MemoryFailure as exc:
            raise ToolError(exc.code, exc.message) from None

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_call(*args: Any, **kwargs: Any) -> Any:
            return invoke(args, kwargs)

        return async_call

    @functools.wraps(fn)
    def sync_call(*args: Any, **kwargs: Any) -> Any:
        return invoke(args, kwargs)

    return sync_call


def _supports_evolution() -> bool:
    from vade_sdk import ModuleApp

    # The 0.2 SDK range includes builds with on_event but no authorization
    # lifecycle. Never substitute a bare event handler on those builds.
    return all(callable(getattr(ModuleApp, name, None)) for name in (
        "on_event", "on_config", "subscribe_events", "set_event_delivery_enabled", "propose_skill",
        "_start_event_delivery", "_stop_event_delivery",
    ))


def _without_evolution(settings: EvolveSettings) -> EvolveSettings:
    _log.warning("evolve disabled: SDK lacks authorized event delivery; memory tools remain available")
    return replace(settings, enabled=False)


def _build_module_app(service: Any) -> Any:
    from vade_sdk import ModuleApp, ToolSpec

    supports_evolution = _supports_evolution()
    if not supports_evolution and getattr(service, "worker", None) is not None:
        service.worker = None
        service.evolve = _without_evolution(service.evolve)
        service._core_evolve_enabled = False
        service.rpc.evolve = None
        service.llm = service.rpc.llm = None

    recall = None
    authenticated_config = None
    if os.getenv("MEMORY_RECALL_POLICY") == "1":
        from vade_sdk import transport

        recall = RecallPolicy(service)
        authenticated_config = getattr(transport, "in_authenticated_config", None)
        if not callable(authenticated_config) or not callable(getattr(ModuleApp, "on_config", None)):
            authenticated_config = None
            _log.warning("managed recall unavailable: SDK lacks authenticated config notifications")

    policy = None
    policy_fields = {}
    if supports_evolution and os.getenv("MEMORY_EVOLVE_SESSION_POLICY") == "1":
        from vade_sdk import transport

        live_config = getattr(transport, "in_live_config_grant", None)
        if callable(live_config):
            budgets = os.getenv("MEMORY_EVOLVE_BUDGET_POLICY") == "1"
            if isinstance(service, _SchemaOnlyService) and EvolveSettings.from_env().enabled:
                policy_fields = declared_limits(budgets=budgets)
            elif getattr(service, "worker", None) is not None and isinstance(service.backend, SqliteBackend):
                policy = SessionPolicy(service.worker, budgets=budgets)
                policy_fields = policy.fields

    revisions = None
    if supports_evolution and os.getenv("MEMORY_EVOLVE_ACTIVE_REVISIONS") == "1":
        active = service.worker is not None if hasattr(service, "worker") else EvolveSettings.from_env().enabled
        if active:
            revisions = CloseRevisions()

    # The result selector is a declaration of support, never a grant. Both functions
    # must bind this exact authenticated payload, topic and current SDK task.
    result_evidence = False
    witnesses = None
    if supports_evolution and os.getenv("MEMORY_EVOLVE_RESULT_EVIDENCE") == "1":
        from vade_sdk import transport

        live_event = getattr(transport, "in_live_event_grant", None)
        event_peer = getattr(transport, "live_event_core_fingerprint", None)
        settings = service.evolve if hasattr(service, "evolve") else EvolveSettings.from_env()
        if (settings is not None and settings.enabled and callable(live_event)
                and callable(event_peer) and not lesson_checks.REDACTED.intersection(settings.redact)):
            if isinstance(service, _SchemaOnlyService):
                result_evidence = True
            elif service.worker is not None and isinstance(service.backend, SqliteBackend):
                witnesses = service.backend.configure_lessons(settings.lesson_confidence_floor, collect=True)
                result_evidence = True

    class _App(ModuleApp):
        async def dispatch_event(self, topic: str, payload: Any = None) -> Any:
            if revisions is not None and topic == "session.closed":
                # Capture before SDK serialization: another close may arrive
                # while this handler waits for the preceding turn to finish.
                with revisions.bind_close():
                    return await super().dispatch_event(topic, payload)
            return await super().dispatch_event(topic, payload)

        async def _stop_event_delivery(self) -> None:
            if witnesses is not None:
                witnesses.revoke()
            if policy is not None:
                policy.revoke(disconnected=self._transport is None)
            if revisions is not None:
                revisions.clear(disconnected=self._transport is None)
            stop = getattr(super(), "_stop_event_delivery", None)
            if callable(stop):
                await stop()

        def _manifest_with(self, tools: Mapping[str, Any]) -> dict[str, Any]:
            payload = super()._manifest_with(tools)
            # C-03 optional fields; core reads them but the 0.1 SDK constructor
            # has no parameters for them. They are part of the frozen contract
            # the evolver depends on (M4a §三).
            payload["subscriptions"] = list(SUBSCRIPTIONS)
            payload["injects"] = ["session_id"]
            # RFC-0018: declare the keys core may push at runtime. Without this
            # declaration core sends nothing and the module keeps reading its
            # environment — which is what every pre-RFC-0018 deployment does.
            payload["capabilities"]["config"] = {
                "properties": {
                    "evolve_llm_base_url": {"type": "string", "maxLength": 512},
                    "evolve_llm_model": {"type": "string", "maxLength": 128},
                    "evolve_enabled": {"type": "boolean"},
                    "nudge_interval": {"type": "integer", "minimum": 5, "maximum": 50},
                }
            }
            if policy_fields:
                payload["capabilities"]["config"]["properties"].update(
                    {name: dict(spec) for name, spec in policy_fields.items()}
                )
            if recall is not None and authenticated_config is not None:
                payload["capabilities"]["config"]["properties"].update(
                    {name: dict(spec) for name, spec in RECALL_FIELDS.items()}
                )
            if revisions is not None:
                payload["capabilities"]["config"]["properties"][REVISION_KEY] = {
                    "type": "string", "maxLength": 4096,
                }
            if result_evidence:
                payload["capabilities"]["config"]["properties"][lesson_checks.KEY] = {"type": "boolean"}
            return payload

    app = _App(
        module_id=MODULE_ID,
        version=MODULE_VERSION,
        concurrency="exclusive",
        display_name="记忆模块",
        priority=0,
        capabilities=["tools"],
        role="evolve",
        max_concurrency=1,
        max_payload=65519,
    )
    for name, method in (
        ("remember", service.tools.remember),
        ("recall", service.tools.recall),
        ("forget", service.tools.forget),
    ):
        meta = TOOL_METADATA[name]
        app.add_tool(
            ToolSpec(
                name=name,
                fn=_adapt(method, service=service, name=name,
                          ready=(lambda: recall.ready(getattr(app, "_transport", None)))
                          if name == "recall" and recall is not None else None),
                description=meta["description"],
                risk=meta["risk"],
                timeout_ms=meta["timeout_ms"],
                idempotent=meta["idempotent"],
            )
        )
    if hasattr(service, "handle_rpc"):
        for method in MEMORY_RPC_METHODS:
            app.on_rpc(
                method,
                lambda params, _method=method: service.handle_rpc(_method, params),
            )
        # The manifest declares what we can consume, not permission to do
        # so. Only an explicitly enabled worker requests a subscription.
        worker = service.worker
        if worker is not None and worker.enabled:
            async def managed_event(topic: str, payload: Any) -> Any:
                if policy is not None and not policy.ready:
                    # No fresh authenticated policy on this grant. M4a's
                    # existing close bookkeeping must not depend on M4b.
                    return service.handle_event(topic, payload)
                if (witnesses is not None and service._core_evolve_enabled and worker.enabled
                        and topic in SUBSCRIPTIONS and isinstance(payload, Mapping)
                        and app._granted_topics == frozenset(SUBSCRIPTIONS)
                        and live_event(app, topic, payload)):
                    peer = event_peer(app, topic, payload)
                    if peer:
                        data = service._event_for_storage(topic, payload)
                        def still_granted() -> bool:
                            return (service._core_evolve_enabled
                                    and event_peer(app, topic, payload) == peer)

                        with witnesses.delivery(peer, topic, data, still_granted=still_granted):
                            return await service.handle_event_async(topic, payload)
                return await service.handle_event_async(topic, lesson_checks.strip_digests(topic, payload))

            app.on_event(managed_event)
            app.subscribe_events(
                worker.topics(),
                redact=worker.settings.redact,
                while_subscribed=worker.while_subscribed,
            )
            worker.bind_proposal_sink(app.propose_skill)
            if revisions is not None:
                worker.bind_revision_catalog(revisions.catalog)
        # RFC-0018: only modules that declared `capabilities.config` get here.
        if hasattr(app, "on_config"):
            config_lock = asyncio.Lock()

            async def configure(revision: int, values: Mapping[str, Any]) -> bool:
                async with config_lock:
                    if RECALL_FIELDS.keys() & values.keys():
                        if values.keys() == RECALL_FIELDS.keys():
                            if (recall is not None and authenticated_config is not None
                                    and authenticated_config(app, revision, values)):
                                return recall.receive(app._transport, revision, values)
                            return False
                        # Mixed snapshots never authorize any of their fields.
                        # Still honor an ordinary revocation, even in bad input.
                        if values.get("evolve_enabled") is not False:
                            return False
                        values = {"evolve_enabled": False}
                    if not supports_evolution:
                        # All declared config keys affect the optional worker.
                        # Do not acknowledge, cache or activate unsupported config.
                        return False
                    reserved_limits = SESSION_LIMITS.keys() | BUDGET_LIMITS.keys()
                    if reserved_limits & values.keys():
                        if policy is not None and values.keys() == policy.fields.keys():
                            if (live_config(app) and service._core_evolve_enabled
                                    and app._granted_topics == frozenset(SUBSCRIPTIONS)):
                                return policy.receive(revision, values)
                            return False
                        # Partial or mixed updates cannot set limits; never
                        # swallow the ordinary channel's revocation signal.
                        if REVISION_KEY in values and revisions is not None:
                            revisions.clear()
                        values = {k: v for k, v in values.items()
                                  if k not in reserved_limits and k != REVISION_KEY}
                        if not values:
                            return False
                    if REVISION_KEY in values:
                        # Never persist revision hints in ordinary config or
                        # accept them before a live, explicitly granted close.
                        if (len(values) == 1 and revisions is not None and app._transport is not None
                                and "session.closed" in app._granted_topics and not app.draining):
                            return revisions.receive(revision, values[REVISION_KEY])
                        if revisions is not None:
                            revisions.clear()
                        values = {k: v for k, v in values.items() if k != REVISION_KEY}
                        if not values:
                            return False
                    if lesson_checks.KEY in values:
                        # Core applies its own selector per subscription. Never
                        # cache its value or let a hot config create authority.
                        if witnesses is not None and values[lesson_checks.KEY] is not True:
                            witnesses.revoke()
                        values = {k: v for k, v in values.items() if k != lesson_checks.KEY}
                        if not values:
                            return False
                    switch = values.get("evolve_enabled")
                    toggled = False
                    if worker is not None and "evolve_enabled" in values and switch is not True:
                        # Revocation wins even if another field is malformed.
                        toggled = await app.set_event_delivery_enabled(False)
                        worker.forget_sessions()
                    changed = service.apply_config(revision, values)
                    if worker is not None and switch is True:
                        # A positive control signal only asks for reauthorization.
                        toggled = await app.set_event_delivery_enabled(True)
                    return changed or toggled

            app.on_config(configure)
    return app


class _SchemaOnlyService:
    """A service-shaped object for `--print-manifest` / `--check`.

    Manifest generation must not open SQLite: a dimension mismatch or a
    read-only data directory must not stop the module from describing itself,
    and `--check` is run in CI before any database exists.
    """

    def __init__(self, settings: MemorySettings) -> None:
        self.settings = settings
        self.tools = tools_module.MemoryTools(None, LocalHashEmbedding(settings.embedding_dim), settings)

    def close(self) -> None:
        return None


def _runtime_service() -> MemoryService:
    # The local opt-in is mandatory even when Core enables evolution.
    settings = MemorySettings.from_env()
    evolve = EvolveSettings.from_env()
    if evolve.enabled and not _supports_evolution():
        # Avoid even constructing a model client or worker on old SDKs.
        evolve = _without_evolution(evolve)
    return build_service(settings, evolve=evolve, llm=build_evolve_llm(settings, evolve))


def build_app(service: MemoryService | _SchemaOnlyService | None = None) -> Any:
    """Build the ModuleApp. The SDK is imported here, not at module import."""
    return _build_module_app(_runtime_service() if service is None else service)


def handle_rpc(service: MemoryService, method: str, params: Any = None) -> dict[str, Any]:
    return service.handle_rpc(method, params)


def handle_event(service: MemoryService, topic: str, payload: Any = None) -> dict[str, Any]:
    return service.handle_event(topic, payload)


def handle_tools_call(
    service: MemoryService,
    params: Mapping[str, Any],
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """The `tools/call` shape core sends, including its out-of-band `ctx`.

    Core puts the injected session id in `params["ctx"]`, not in `args`
    (`router/dispatch.py`). SDK 0.1's transport drops `ctx`; this adapter reads
    it, so a patched transport or a test can exercise the real contract.
    """
    ctx = params.get("ctx") if isinstance(params.get("ctx"), Mapping) else {}
    injected = ctx.get("session_id", session_id)
    name = str(params.get("tool") or "")
    args = params.get("args") or {}
    if not isinstance(args, Mapping):
        return {"ok": False, "error": {"code": "INVALID_ARGUMENT", "message": "args must be an object", "retriable": False}}
    try:
        result = service.call_tool(name, args, session_id=injected if isinstance(injected, str) else None)
    except MemoryFailure as exc:
        return {
            "ok": False,
            "error": {"code": exc.code, "message": exc.message[:300], "retriable": exc.code == "MEMORY_FULL" or exc.code == "UNAVAILABLE" or exc.code == "OVERLOADED"},
        }
    return {"ok": True, "result": result, "truncated": False}


def _run_rpc_cli(argv: Sequence[str]) -> int:
    method_index = list(argv).index("--rpc")
    if method_index + 1 >= len(argv):
        sys.stderr.write("INVALID_ARGUMENT: --rpc needs a method name\n")
        return 2
    method = argv[method_index + 1]
    args_json = "{}"
    if "--args" in argv:
        args_json = argv[list(argv).index("--args") + 1]
    try:
        params = json.loads(args_json)
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"INVALID_ARGUMENT: --args is not valid JSON: {exc}\n")
        return 2
    service = build_service()
    try:
        result = service.handle_rpc(method, params)
    except MemoryFailure as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": {"code": exc.code, "message": exc.message}}, ensure_ascii=False) + "\n")
        return 1
    finally:
        service.close()
    sys.stdout.write(json.dumps({"ok": True, "result": result}, ensure_ascii=False) + "\n")
    return 0


def _run_event_cli(argv: Sequence[str]) -> int:
    index = list(argv).index("--event")
    if index + 1 >= len(argv):
        sys.stderr.write("INVALID_ARGUMENT: --event needs a topic\n")
        return 2
    topic = argv[index + 1]
    payload = {}
    if "--args" in argv:
        try:
            payload = json.loads(argv[list(argv).index("--args") + 1])
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"INVALID_ARGUMENT: --args is not valid JSON: {exc}\n")
            return 2
    service = build_service()
    try:
        result = service.handle_event(topic, payload)
    except MemoryFailure as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": {"code": exc.code, "message": exc.message}}, ensure_ascii=False) + "\n")
        return 1
    finally:
        service.close()
    sys.stdout.write(json.dumps({"ok": True, "result": result}, ensure_ascii=False) + "\n")
    return 0


def _run_standalone_cli(argv: Sequence[str]) -> int:
    """`--standalone TOOL --args JSON` without the SDK.

    The SDK's own standalone runner needs `vade_sdk`; this path builds the
    service directly, which is what makes the image's "no SDK mounted" mode
    (and the design's "tools.py works before the SDK exists" gate) real.
    """
    index = list(argv).index("--standalone")
    if index + 1 >= len(argv):
        sys.stderr.write("INVALID_ARGUMENT: --standalone needs a tool name\n")
        return 2
    name = argv[index + 1]
    args_json = "{}"
    if "--args" in argv:
        at = list(argv).index("--args")
        if at + 1 >= len(argv):
            sys.stderr.write("INVALID_ARGUMENT: --args needs a JSON object\n")
            return 2
        args_json = argv[at + 1]
    try:
        payload = json.loads(args_json or "{}")
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"INVALID_ARGUMENT: --args is not valid JSON: {exc}\n")
        return 2
    if not isinstance(payload, dict):
        sys.stderr.write("INVALID_ARGUMENT: --args must be a JSON object\n")
        return 2
    service = build_service()
    try:
        result = service.call_tool(name, payload)
    except MemoryFailure as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "error": {
                        "code": exc.code,
                        "message": exc.message[:300],
                        "retriable": exc.code in ("MEMORY_FULL", "UNAVAILABLE", "OVERLOADED", "TIMEOUT"),
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        return 1
    finally:
        service.close()
    sys.stdout.write(json.dumps({"ok": True, "result": result}, ensure_ascii=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    from .errors import StartupError

    try:
        if "--self-test" in args:
            from .selftest import run_self_test

            return run_self_test()
        if "--rpc" in args:
            return _run_rpc_cli(args)
        if "--event" in args:
            return _run_event_cli(args)
        if any(flag in args for flag in ("--print-manifest", "--check", "--health", "--help", "-h", "--version")):
            return build_app(_SchemaOnlyService(MemorySettings.from_env())).run(args)
        if "--standalone" in args and "--core" not in args:
            return _run_standalone_cli(args)
        service = _runtime_service()
        try:
            return build_app(service).run(args)
        finally:
            service.close()
    except StartupError as exc:
        # A dimension/model mismatch must be one readable line, not a traceback
        # (M4a §六 test 6). Exit 2 is the module's "cannot start" code.
        sys.stderr.write(f"UNAVAILABLE: {exc}\n")
        return 2
    except ValueError as exc:
        sys.stderr.write(f"UNAVAILABLE: invalid configuration: {exc}\n")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
