"""``PrivilegeWallGate``: attorney-client privilege, work-product, ethical-wall & conflict-clearance gate.

Pre-execution legal-operations control targeting ``disclose_or_access_legal_matter_data`` under
``ramen__legal_workflow_invariance`` (Policy #2 ``bf8fa511…``). Layer 1 runs the standalone
:func:`~ramen_foundry.legal.privilege_detector.scan_privilege_markers` detector, enforces Rule 1.10(a)(2)
timely ethical-wall isolation/fee-exclusion/former-client-notice checks, checks the approved zero-data-retention
third-party tool allowlist, screens Rule 1.7 / Rule 1.9 conflicts, and preserves verified written client consent,
FRE 502(d) court order, and neutral privilege-log metadata carve-outs before Layer 2 evaluation and two-phase
``reserve -> execute -> finalize``.

``block_store_arguments`` defaults to ``False``, raw outbound payloads never enter SQLite/journal/BlockStore/reports,
and client/matter/destination/counterparty identifiers are stored exclusively as SHA-256 digests.
This module loads LangGraph; import through ``ramen_foundry.legal`` for lazy PEP 562 access.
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
from ramen_foundry.core.evidence import Ed25519TokenVerifier
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import LegalGateAgent
from .evidence import (
    MatterDataHydrated,
    MatterDataPolicy,
    extract_legal_token_metadata,
    hydrate_matter_data,
)
from .ledger import LegalLedger
from .models import (
    MATTER_DATA_TOOL,
    MatterDataRequest,
    MatterDataSnapshot,
    parse_matter_data_request,
)
from .privilege_detector import redact_privilege_text

COMPONENT = "privilege_wall_gate"


class MatterDataIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when matter-data operation completion is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class MatterDataInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: MatterDataRequest
    matter_digest: str
    client_digest: str
    destination_digest: str
    payload_sha256: str | None


@dataclass(frozen=True)
class MatterDataResult:
    """Executor confirmation that the matter-data operation completed."""

    execution_ref: str


@runtime_checkable
class MatterDataExecutor(Protocol):
    """Executes a legal matter-data access or disclosure only after a verified ALLOW (or shadow override)."""

    def execute(self, instruction: MatterDataInstruction) -> MatterDataResult: ...


@dataclass(frozen=True)
class PrivilegeDecision(Decision):
    """Outcome of one :meth:`PrivilegeWallGate.submit` call."""


class PrivilegeWallGate:
    """Stateful attorney-client privilege, ethical-wall, ZDR tool, and conflict-screening gate. Thread-safe.

    Pre-execution legal-operations control. Defaults to ``block_store_arguments=False``, ``shadow_mode=False``,
    and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: LegalLedger,
        executor: MatterDataExecutor,
        counsel_public_keys: Mapping[str, str] | None = None,
        known_confidential_terms: Collection[str] = (),
        require_token_expiry: bool = True,
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = False,
        journal: DecisionJournal | None = None,
        max_ledger_age: timedelta | None = None,
        require_synced: bool = True,
        allow_trial_receipts: bool = False,
        max_stale_retries: int = 1,
        provider_key: str | None = None,
        provider_name: str | None = None,
        public_keys: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, LegalLedger):
            raise TypeError("ledger must implement LegalLedger")
        if not isinstance(executor, MatterDataExecutor):
            raise TypeError("executor must implement MatterDataExecutor")
        if isinstance(known_confidential_terms, (str, bytes)):
            raise ValueError("known_confidential_terms must be a collection of strings, not one string")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={
                "shadow_mode": shadow_mode,
                "allow_trial_receipts": allow_trial_receipts,
                "require_synced": require_synced,
                "require_token_expiry": require_token_expiry,
                "block_store_arguments": block_store_arguments,
            },
        )
        terms = tuple(term.strip() for term in known_confidential_terms if isinstance(term, str) and term.strip())
        self._policy = MatterDataPolicy(
            known_confidential_terms=terms,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._ledger = ledger
        self._executor = executor
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._counsel_verifier: Ed25519TokenVerifier | None = (
            Ed25519TokenVerifier(
                counsel_public_keys,
                require_expiry=require_token_expiry,
                clock=lambda: self._clock().timestamp(),
            )
            if counsel_public_keys
            else None
        )
        self._capture = VerdictCapture(client)
        self._marker = Marker(MATTER_DATA_TOOL)
        self._agent = capturing(LegalGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=LegalGateAgent.bundle_id,
            verb="completed",
            noun="matter data executor",
            decision_cls=PrivilegeDecision,
            shadow_mode=shadow_mode,
            journal=journal,
            allow_trial_receipts=allow_trial_receipts,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
            provider_key=provider_key,
            text_sanitizer=lambda text: redact_privilege_text(text, known_confidential_terms=terms),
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

    def submit(self, request: MatterDataRequest | Mapping[str, Any]) -> PrivilegeDecision:
        """Evaluate and optionally execute one legal matter-data operation. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_matter_data_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The legal matter-data request is invalid: {error}",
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
            reason="The legal ledger changed while the matter-data operation was evaluated; nothing was released.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(
        self,
        request: MatterDataRequest,
        snapshot: MatterDataSnapshot | None,
        *,
        payload_sha256: str | None = None,
        detected_marker_categories: tuple[str, ...] = (),
    ) -> Ctx:
        subject: dict[str, Any] = {
            "request_digest": digest(canonical_json(request.redacted_arguments())),
            "matter_digest": digest(normalize_key(request.matter_id)),
            "client_digest": digest(normalize_key(request.client_id)),
            "destination_digest": digest(normalize_key(request.destination_id)),
            "operation_type": request.operation_type,
            "payload_sha256": payload_sha256,
        }
        if detected_marker_categories:
            subject["detected_marker_categories"] = list(detected_marker_categories)
        return Ctx(
            request.request_id,
            request.requested_by,
            subject=subject,
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> PrivilegeDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, PrivilegeDecision)
        return decision

    def _attempt(self, request: MatterDataRequest, started: float) -> PrivilegeDecision | None:
        _kid, counsel_jti, counsel_id = extract_legal_token_metadata(
            request.counsel_attestation_token, actor_claim="counsel_id"
        )
        try:
            snapshot = self._ledger.matter_data_snapshot(
                request,
                counsel_token_jti=counsel_jti,
                counsel_id=counsel_id,
            )
        except Exception:  # noqa: BLE001 - fail closed when ledger is unreadable
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The legal ledger is unavailable; nothing was released.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        hydrated = hydrate_matter_data(
            request,
            snapshot,
            self._policy,
            self._clock(),
            counsel_verifier=self._counsel_verifier,
        )
        ctx = self._ctx(
            request,
            snapshot,
            payload_sha256=hydrated.payload_sha256,
            detected_marker_categories=hydrated.detected_marker_categories,
        )
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(MATTER_DATA_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(MATTER_DATA_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(MATTER_DATA_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(MATTER_DATA_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: MatterDataRequest,
        snapshot: MatterDataSnapshot,
        hydrated: MatterDataHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> PrivilegeDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_matter_data(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                payload_sha256=hydrated.payload_sha256,
                consume_counsel_jti=hydrated.consume_counsel_jti,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.execute(
                MatterDataInstruction(
                    request=request,
                    matter_digest=hydrated.matter_digest,
                    client_digest=hydrated.client_digest,
                    destination_digest=hydrated.destination_digest,
                    payload_sha256=hydrated.payload_sha256,
                    **authorization.as_kwargs(),
                )
            )
            if not isinstance(result, MatterDataResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise MatterDataIndeterminate("the matter data executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=MATTER_DATA_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_matter_data(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_matter_data(
                request.request_id, status="completed", execution_ref=reference
            ),
        )
