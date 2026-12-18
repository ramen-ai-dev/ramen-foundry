"""``PriorAuthGate``: utilization-determination gate enforcing licensed-clinician review on adverse actions.

Non-diagnostic operational and payer governance control targeting ``submit_utilization_determination`` under
``ramen__healthcare_clinical_ops_invariance`` (Policy #1 ``71d5cf8c…``). Layer 1 verifies single-use Ed25519
clinician sign-off tokens via :class:`~ramen_foundry.core.evidence.Ed25519TokenVerifier` bound to the exact
determination outcome, individualized clinical inputs, and non-algorithm-only basis, failing closed to a
clinician review queue. Layer 2 evaluates the hydrated payload and verifies the Schema V5 receipt before a
two-phase ``reserve -> execute -> finalize`` release.

``block_store_arguments`` defaults to ``False`` and only SHA-256 subject digests enter SQLite or the journal.
This module loads LangGraph; import through ``ramen_foundry.healthcare`` for lazy PEP 562 access.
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
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.evidence import Ed25519TokenVerifier
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import HealthcareGateAgent
from .evidence import PriorAuthHydrated, PriorAuthPolicy, extract_token_metadata, hydrate_prior_auth
from .ledger import HealthcareLedger
from .models import (
    PRIOR_AUTH_TOOL,
    ClinicianRecord,
    PriorAuthRequest,
    PriorAuthSnapshot,
    parse_prior_auth_request,
)
from .phi_detector import redact_safe_harbor_phi

COMPONENT = "prior_auth_gate"


class PriorAuthIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when submission status is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class PriorAuthInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: PriorAuthRequest
    subject_digest: str
    outcome_hash: str
    clinician: ClinicianRecord | None


@dataclass(frozen=True)
class PriorAuthResult:
    """Executor confirmation that the utilization determination was submitted."""

    execution_ref: str


@runtime_checkable
class PriorAuthExecutor(Protocol):
    """Submits a utilization determination only after a verified ALLOW (or shadow override)."""

    def submit(self, instruction: PriorAuthInstruction) -> PriorAuthResult: ...


@dataclass(frozen=True)
class PriorAuthDecision(Decision):
    """Outcome of one :meth:`PriorAuthGate.submit` call."""

    @property
    def routed_to_clinician_queue(self) -> bool:
        """True when a fail-closed hold or block routes the determination to licensed-clinician review."""
        return self.status in ("BLOCKED_LOCAL", "BLOCKED_LIVE", "BLOCKED_UNVERIFIED", "UNAVAILABLE")


class PriorAuthGate:
    """Stateful prior-authorization & medical-necessity human-review gate. Thread-safe.

    Non-diagnostic operational control. Defaults to ``block_store_arguments=False``, ``shadow_mode=False``,
    and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: HealthcareLedger,
        executor: PriorAuthExecutor,
        clinician_public_keys: Mapping[str, str] | None = None,
        known_subject_names: Collection[str] = (),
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
        if not isinstance(ledger, HealthcareLedger):
            raise TypeError("ledger must implement HealthcareLedger")
        if not isinstance(executor, PriorAuthExecutor):
            raise TypeError("executor must implement PriorAuthExecutor")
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
        if isinstance(known_subject_names, (str, bytes)):
            raise ValueError("known_subject_names must be a collection of strings, not one string")
        names = tuple(name.strip() for name in known_subject_names if isinstance(name, str) and name.strip())
        self._ledger = ledger
        self._executor = executor
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._verifier: Ed25519TokenVerifier | None = (
            Ed25519TokenVerifier(
                clinician_public_keys,
                require_expiry=require_token_expiry,
                clock=lambda: self._clock().timestamp(),
            )
            if clinician_public_keys
            else None
        )
        self._policy = PriorAuthPolicy(max_ledger_age=max_ledger_age, require_synced=require_synced)
        self._capture = VerdictCapture(client)
        self._marker = Marker(PRIOR_AUTH_TOOL)
        self._agent = capturing(HealthcareGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=HealthcareGateAgent.bundle_id,
            verb="submitted",
            noun="utilization executor",
            decision_cls=PriorAuthDecision,
            shadow_mode=shadow_mode,
            journal=journal,
            allow_trial_receipts=allow_trial_receipts,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
            provider_key=provider_key,
            text_sanitizer=lambda text: redact_safe_harbor_phi(text, known_names=names),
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

    def submit(self, request: PriorAuthRequest | Mapping[str, Any]) -> PriorAuthDecision:
        """Evaluate and optionally execute one utilization determination. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_prior_auth_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The utilization determination request is invalid: {error}",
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
            reason="The healthcare ledger changed while the determination was evaluated; routed to clinician queue.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(self, request: PriorAuthRequest, snapshot: PriorAuthSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "request_digest": digest(canonical_json(request.redacted_arguments())),
                "subject_digest": digest(request.subject_id.strip()),
                "determination": request.determination,
                "service_code": request.service_code,
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> PriorAuthDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, PriorAuthDecision)
        return decision

    def _attempt(self, request: PriorAuthRequest, started: float) -> PriorAuthDecision | None:
        _kid, token_jti, clinician_id = extract_token_metadata(request.clinician_attestation_token)
        try:
            snapshot = self._ledger.prior_auth_snapshot(
                request,
                token_jti=token_jti,
                clinician_id=clinician_id,
            )
        except Exception:  # noqa: BLE001 - fail closed when ledger is unreadable
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The healthcare ledger is unavailable; routed to clinician queue.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_prior_auth(request, snapshot, self._policy, self._clock(), verifier=self._verifier)
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(PRIOR_AUTH_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(PRIOR_AUTH_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(PRIOR_AUTH_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(PRIOR_AUTH_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: PriorAuthRequest,
        snapshot: PriorAuthSnapshot,
        hydrated: PriorAuthHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> PriorAuthDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_prior_auth(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_token_jti=hydrated.consume_token_jti,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.submit(
                PriorAuthInstruction(
                    request=request,
                    subject_digest=hydrated.subject_digest,
                    outcome_hash=hydrated.outcome_hash,
                    clinician=snapshot.clinician,
                    **authorization.as_kwargs(),
                )
            )
            if not isinstance(result, PriorAuthResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise PriorAuthIndeterminate("the utilization executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=PRIOR_AUTH_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_prior_auth(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_prior_auth(
                request.request_id, status="submitted", execution_ref=reference
            ),
        )
