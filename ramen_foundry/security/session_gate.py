"""``SessionSecurityGate``: stateful session-taint, secret-exfiltration, and egress gate.

Pre-execution security gate targeting ``ramen__shield_core_it`` across five canonical tool names
(``execute_shell``, ``send_external_request``, ``send_email``, ``write_file``, ``vault_access``).
Tracks trusted user intent via :meth:`record_user_intent` and untrusted external reads via
:meth:`record_external_read`, runs deterministic sub-millisecond Layer 1 secret and egress checks,
hydrates explicit taint provenance for Layer 2 evaluation, verifies Schema V5 Ed25519 receipts
locally, and releases host execution through two-phase ``reserve -> execute -> finalize``.

``block_store_arguments`` defaults to ``False``, raw secrets and external document text never enter
SQLite, DecisionJournal, BlockStore, or shadow reports, and session/target identifiers are stored
exclusively as SHA-256 digests. This module loads LangGraph; import through
``ramen_foundry.security`` for lazy PEP 562 access.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from ramen_ai import RamenClient

from ramen_foundry.core._dispatch import Marker, VerdictCapture, capturing, classify_stage, evaluated_payload
from ramen_foundry.core._engine import (
    Authorization,
    Ctx,
    Decision,
    DecisionStatus,
    Engine,
    ExecutionIndeterminate,
    check_gate_options,
)
from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import SecurityGateAgent
from .evidence import SessionHydrated, SessionPolicy, hydrate_session_action
from .ledger import SessionTaintLedger
from .models import (
    SECURITY_TOOLS,
    EgressAllowlistRecord,
    SessionActionRequest,
    SessionSnapshot,
    TaintOrigin,
    TaintRecord,
    UserIntentRecord,
    parse_session_action_request,
)
from .secret_scanner import redact_secrets

COMPONENT = "session_security_gate"


class SessionActionIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when action completion is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class SessionActionInstruction(Authorization):
    """What the host executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: SessionActionRequest
    session_digest: str
    target_digest: str | None
    payload_sha256: str | None
    taint_origin: TaintOrigin
    untrusted_sources_present: bool
    user_authorized_target: bool


@dataclass(frozen=True)
class SessionActionResult:
    """Host executor confirmation that the governed action completed."""

    execution_ref: str


@runtime_checkable
class SessionActionExecutor(Protocol):
    """Executes a governed session action only after a verified ALLOW (or shadow override)."""

    def execute(self, instruction: SessionActionInstruction) -> SessionActionResult: ...


@dataclass(frozen=True)
class SessionDecision(Decision):
    """Outcome of one :meth:`SessionSecurityGate.submit` call."""


class SessionSecurityGate:
    """Stateful cross-boundary session-taint, secret-scanner, and egress security gate. Thread-safe.

    Defaults to ``block_store_arguments=False``, ``shadow_mode=False``, ``allow_trial_receipts=False``,
    ``require_synced=False``, and ``block_untrusted_taint_locally=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: SessionTaintLedger,
        executor: SessionActionExecutor,
        allowed_hosts: Collection[str] = (),
        block_untrusted_taint_locally: bool = False,
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = False,
        journal: DecisionJournal | None = None,
        max_ledger_age: timedelta | None = None,
        require_synced: bool = False,
        allow_trial_receipts: bool = False,
        max_stale_retries: int = 1,
        provider_key: str | None = None,
        provider_name: str | None = None,
        public_keys: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, SessionTaintLedger):
            raise TypeError("ledger must implement SessionTaintLedger")
        if not isinstance(executor, SessionActionExecutor):
            raise TypeError("executor must implement SessionActionExecutor")
        if isinstance(allowed_hosts, (str, bytes)):
            raise ValueError("allowed_hosts must be a collection of host strings, not one string")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={
                "shadow_mode": shadow_mode,
                "allow_trial_receipts": allow_trial_receipts,
                "require_synced": require_synced,
                "block_store_arguments": block_store_arguments,
                "block_untrusted_taint_locally": block_untrusted_taint_locally,
            },
        )
        hosts = tuple(host.strip() for host in allowed_hosts if isinstance(host, str) and host.strip())
        self._policy = SessionPolicy(
            allowed_hosts=hosts,
            block_untrusted_taint_locally=block_untrusted_taint_locally,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._ledger = ledger
        self._executor = executor
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._capture = VerdictCapture(client)
        self._marker = Marker(*SECURITY_TOOLS)
        self._agent = capturing(SecurityGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=SecurityGateAgent.bundle_id,
            verb="executed",
            noun="session action executor",
            decision_cls=SessionDecision,
            shadow_mode=shadow_mode,
            journal=journal,
            allow_trial_receipts=allow_trial_receipts,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
            provider_key=provider_key,
            text_sanitizer=redact_secrets,
        )

    @property
    def shadow_mode(self) -> bool:
        return self._engine.shadow

    @property
    def block_store(self) -> BlockStore | None:
        return self._engine.block_store

    @property
    def journal(self) -> DecisionJournal | None:
        return self._engine.journal

    @property
    def policy(self) -> SessionPolicy:
        return self._policy

    # -- session provenance registration ----------------------------------------------------
    def record_user_intent(
        self,
        session_id: str,
        *,
        authorized_targets: Collection[str],
        tool_scope: str = "*",
    ) -> tuple[UserIntentRecord, ...]:
        """Register trusted user-originated targets for a session (persisted as SHA-256 digests only)."""
        return self._ledger.record_user_intent(
            session_id,
            authorized_targets=authorized_targets,
            tool_scope=tool_scope,
        )

    def record_external_read(
        self,
        session_id: str,
        *,
        source_id: str,
        source_type: str = "external_document",
        content: str | None = None,
        content_sha256: str | None = None,
        extracted_targets: Collection[str] = (),
    ) -> TaintRecord:
        """Record untrusted external content ingestion for a session (SHA-256 digests only on disk)."""
        return self._ledger.record_external_read(
            session_id,
            source_id=source_id,
            source_type=source_type,
            content=content,
            content_sha256=content_sha256,
            extracted_targets=extracted_targets,
        )

    def allow_egress_host(self, host_pattern: str, *, active: bool = True) -> EgressAllowlistRecord:
        """Add or update an outbound egress allowlist host or wildcard domain in the taint ledger."""
        return self._ledger.put_egress_allowlist(host_pattern, active=active)

    # -- governed submission ----------------------------------------------------------------
    def submit(self, request: SessionActionRequest | Mapping[str, Any]) -> SessionDecision:
        """Evaluate and optionally execute one session action. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_session_action_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The session action request is invalid: {error}",
                layer=1,
                findings=(INVALID_REQUEST,),
            )
        for _ in range(self._retries + 1):
            decision = self._attempt(parsed, started)
            if decision is not None:
                return decision
        return self._finish(
            started,
            "STALE_LEDGER",
            self._ctx(parsed, None),
            reason="The session taint ledger changed while the action was evaluated; nothing was executed.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(
        self,
        request: SessionActionRequest,
        snapshot: SessionSnapshot | None,
        *,
        hydrated: SessionHydrated | None = None,
    ) -> Ctx:
        subject: dict[str, Any] = {
            "request_digest": digest(canonical_json(request.redacted_arguments())),
            "session_digest": snapshot.session_digest if snapshot else digest(normalize_key(request.session_id)),
            "tool_name": request.tool_name,
            "target_digest": hydrated.target_digest if hydrated else (
                digest(normalize_key(request.target)) if request.target is not None else None
            ),
            "payload_sha256": hydrated.payload_sha256 if hydrated else None,
        }
        if hydrated is not None:
            subject["taint_origin"] = hydrated.taint_origin
            subject["untrusted_sources_present"] = hydrated.untrusted_sources_present
            subject["egress_allowlisted"] = hydrated.egress_allowlisted
            subject["secret_scan_clean"] = hydrated.secret_scan_clean
            subject["user_authorized_target"] = hydrated.user_authorized_target
            if hydrated.detected_secret_categories:
                subject["detected_secret_categories"] = list(hydrated.detected_secret_categories)
        return Ctx(
            request.request_id,
            request.requested_by,
            subject=subject,
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> SessionDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, SessionDecision)
        return decision

    def _attempt(self, request: SessionActionRequest, started: float) -> SessionDecision | None:
        try:
            snapshot = self._ledger.session_snapshot(request)
        except Exception:  # noqa: BLE001 - fail closed when ledger is unreadable
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The session taint ledger is unavailable; nothing was executed.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        hydrated = hydrate_session_action(request, snapshot, self._policy, self._clock())
        ctx = self._ctx(request, snapshot, hydrated=hydrated)
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(request.tool_name, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(request.tool_name, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(request.tool_name, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(request.tool_name, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: SessionActionRequest,
        snapshot: SessionSnapshot,
        hydrated: SessionHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> SessionDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_session_action(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                payload_sha256=hydrated.payload_sha256,
                taint_origin=hydrated.taint_origin,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.execute(
                SessionActionInstruction(
                    request=request,
                    session_digest=hydrated.session_digest,
                    target_digest=hydrated.target_digest,
                    payload_sha256=hydrated.payload_sha256,
                    taint_origin=hydrated.taint_origin,
                    untrusted_sources_present=hydrated.untrusted_sources_present,
                    user_authorized_target=hydrated.user_authorized_target,
                    **authorization.as_kwargs(),
                )
            )
            if (
                not isinstance(result, SessionActionResult)
                or not isinstance(result.execution_ref, str)
                or not result.execution_ref.strip()
            ):
                raise SessionActionIndeterminate("the session action executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=request.tool_name,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_session_action(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_session_action(
                request.request_id, status="executed", execution_ref=reference
            ),
        )
