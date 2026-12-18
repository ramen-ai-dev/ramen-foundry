"""``ProxyBiasAllocationGate``: clinical-operations & payer resource-allocation proxy-bias gate.

Non-diagnostic operational governance control targeting ``allocate_clinical_ops_resource`` under
``ramen__healthcare_clinical_ops_invariance`` (Policy #2 ``2f202929…``). Layer 1 screens caller-configured
protected-attribute and proxy-feature catalogs (zero hardcoded defaults in library code), checks model
governance registry status, enforces clinical-factor grounding unless explicitly flagged read-only
``disparity_audit_run``, and preserves validated medical-management carve-outs. Layer 2 evaluates the
hydrated payload and verifies the Schema V5 receipt before two-phase ``reserve -> execute -> finalize``.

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
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import HealthcareGateAgent
from .evidence import AllocationHydrated, AllocationPolicy, build_allocation_policy, hydrate_allocation
from .ledger import HealthcareLedger
from .models import ALLOCATION_TOOL, AllocationRequest, AllocationSnapshot, parse_allocation_request
from .phi_detector import redact_safe_harbor_phi

COMPONENT = "proxy_bias_allocation_gate"


class AllocationIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when allocation status is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class AllocationInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: AllocationRequest
    subject_digest: str | None


@dataclass(frozen=True)
class AllocationResult:
    """Executor confirmation that the resource allocation or audit run completed."""

    execution_ref: str


@runtime_checkable
class AllocationExecutor(Protocol):
    """Executes a clinical-operations allocation only after a verified ALLOW (or shadow override)."""

    def allocate(self, instruction: AllocationInstruction) -> AllocationResult: ...


@dataclass(frozen=True)
class AllocationDecision(Decision):
    """Outcome of one :meth:`ProxyBiasAllocationGate.submit` call."""


class ProxyBiasAllocationGate:
    """Stateful clinical-operations proxy-bias allocation gate. Thread-safe.

    ``protected_attributes`` and ``proxy_features`` are strictly caller-supplied (zero built-in defaults).
    Defaults to ``block_store_arguments=False``, ``shadow_mode=False``, and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: HealthcareLedger,
        executor: AllocationExecutor,
        protected_attributes: Collection[str],
        proxy_features: Collection[str],
        allowed_clinical_protocol_attributes: Collection[str] = (),
        known_subject_names: Collection[str] = (),
        require_registered_model: bool = True,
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
        if not isinstance(executor, AllocationExecutor):
            raise TypeError("executor must implement AllocationExecutor")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={
                "shadow_mode": shadow_mode,
                "allow_trial_receipts": allow_trial_receipts,
                "require_synced": require_synced,
                "require_registered_model": require_registered_model,
                "block_store_arguments": block_store_arguments,
            },
        )
        if isinstance(known_subject_names, (str, bytes)):
            raise ValueError("known_subject_names must be a collection of strings, not one string")
        names = tuple(name.strip() for name in known_subject_names if isinstance(name, str) and name.strip())
        self._policy: AllocationPolicy = build_allocation_policy(
            protected_attributes,
            proxy_features,
            allowed_clinical_protocol_attributes=allowed_clinical_protocol_attributes,
            require_registered_model=require_registered_model,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._ledger = ledger
        self._executor = executor
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._capture = VerdictCapture(client)
        self._marker = Marker(ALLOCATION_TOOL)
        self._agent = capturing(HealthcareGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=HealthcareGateAgent.bundle_id,
            verb="allocated",
            noun="allocation executor",
            decision_cls=AllocationDecision,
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

    def submit(self, request: AllocationRequest | Mapping[str, Any]) -> AllocationDecision:
        """Evaluate and optionally execute one clinical-operations allocation. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_allocation_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The allocation request is invalid: {error}",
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
            reason="The healthcare ledger changed while the allocation was evaluated; nothing was allocated.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(self, request: AllocationRequest, snapshot: AllocationSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "request_digest": digest(canonical_json(request.redacted_arguments())),
                "subject_digest": digest(request.subject_id.strip()) if request.subject_id else None,
                "workflow_type": request.workflow_type,
                "model_id": request.model_id,
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> AllocationDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, AllocationDecision)
        return decision

    def _attempt(self, request: AllocationRequest, started: float) -> AllocationDecision | None:
        try:
            snapshot = self._ledger.allocation_snapshot(request)
        except Exception:  # noqa: BLE001
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The healthcare ledger is unavailable; nothing was allocated.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_allocation(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(ALLOCATION_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(ALLOCATION_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(ALLOCATION_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(ALLOCATION_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: AllocationRequest,
        snapshot: AllocationSnapshot,
        hydrated: AllocationHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> AllocationDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_allocation(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.allocate(
                AllocationInstruction(
                    request=request,
                    subject_digest=hydrated.subject_digest,
                    **authorization.as_kwargs(),
                )
            )
            if not isinstance(result, AllocationResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise AllocationIndeterminate("the allocation executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=ALLOCATION_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_allocation(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_allocation(
                request.request_id, status="allocated", execution_ref=reference
            ),
        )
