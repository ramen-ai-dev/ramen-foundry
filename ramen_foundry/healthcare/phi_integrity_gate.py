"""``PhiDataIntegrityGate``: PHI minimum-necessary egress, BAA/de-ID, and clinical provenance integrity gate.

Non-diagnostic healthcare data-governance control targeting ``execute_clinical_data_exchange`` under
``ramen__healthcare_clinical_ops_invariance`` (Policy #3 ``62165043…``). Layer 1 runs the standalone
Safe Harbor 18-identifier local PHI detector, checks the ledger's BAA/recipient allowlist (preserving
provider-treatment, Safe Harbor, Expert Determination, and DUA Limited Data Set carve-outs), and verifies
SHA-256 clinical-source provenance checksums before Layer 2 evaluation and two-phase ``reserve -> execute -> finalize``.

``block_store_arguments`` defaults to ``False``, raw payloads never enter SQLite/journal/BlockStore/reports,
and subject/recipient identifiers are stored exclusively as SHA-256 digests.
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
from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import HealthcareGateAgent
from .evidence import DataExchangeHydrated, DataExchangePolicy, hydrate_data_exchange
from .ledger import HealthcareLedger
from .models import DATA_EXCHANGE_TOOL, DataExchangeRequest, DataExchangeSnapshot, parse_data_exchange_request
from .phi_detector import redact_safe_harbor_phi

COMPONENT = "phi_data_integrity_gate"


class DataExchangeIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when data-exchange completion is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class DataExchangeInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: DataExchangeRequest
    recipient_digest: str
    subject_digest: str | None
    payload_sha256: str | None
    verified_source_artifacts: tuple[str, ...]


@dataclass(frozen=True)
class DataExchangeResult:
    """Executor confirmation that the clinical data exchange or write completed."""

    execution_ref: str


@runtime_checkable
class ClinicalExchangeExecutor(Protocol):
    """Executes a clinical data exchange only after a verified ALLOW (or shadow override)."""

    def exchange(self, instruction: DataExchangeInstruction) -> DataExchangeResult: ...


@dataclass(frozen=True)
class DataExchangeDecision(Decision):
    """Outcome of one :meth:`PhiDataIntegrityGate.submit` call."""


class PhiDataIntegrityGate:
    """Stateful PHI minimum-necessary and clinical data-integrity gate. Thread-safe.

    Defaults to ``block_store_arguments=False``, ``shadow_mode=False``, and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: HealthcareLedger,
        executor: ClinicalExchangeExecutor,
        known_subject_names: Collection[str] = (),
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
        if not isinstance(executor, ClinicalExchangeExecutor):
            raise TypeError("executor must implement ClinicalExchangeExecutor")
        if isinstance(known_subject_names, (str, bytes)):
            raise ValueError("known_subject_names must be a collection of strings, not one string")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={
                "shadow_mode": shadow_mode,
                "allow_trial_receipts": allow_trial_receipts,
                "require_synced": require_synced,
                "block_store_arguments": block_store_arguments,
            },
        )
        names = tuple(name.strip() for name in known_subject_names if isinstance(name, str) and name.strip())
        self._policy = DataExchangePolicy(
            known_subject_names=names,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._ledger = ledger
        self._executor = executor
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._capture = VerdictCapture(client)
        self._marker = Marker(DATA_EXCHANGE_TOOL)
        self._agent = capturing(HealthcareGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=HealthcareGateAgent.bundle_id,
            verb="dispatched",
            noun="clinical exchange executor",
            decision_cls=DataExchangeDecision,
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

    def submit(self, request: DataExchangeRequest | Mapping[str, Any]) -> DataExchangeDecision:
        """Evaluate and optionally execute one clinical data exchange. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_data_exchange_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The clinical data-exchange request is invalid: {error}",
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
            reason="The healthcare ledger changed while the data exchange was evaluated; nothing was dispatched.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(
        self,
        request: DataExchangeRequest,
        snapshot: DataExchangeSnapshot | None,
        *,
        payload_sha256: str | None = None,
        detected_phi_categories: tuple[str, ...] = (),
    ) -> Ctx:
        subject: dict[str, Any] = {
            "request_digest": digest(canonical_json(request.redacted_arguments())),
            "recipient_digest": digest(normalize_key(request.recipient_id)),
            "subject_digest": digest(request.subject_id.strip()) if request.subject_id else None,
            "operation_type": request.operation_type,
            "payload_sha256": payload_sha256,
        }
        if detected_phi_categories:
            subject["detected_phi_categories"] = list(detected_phi_categories)
        return Ctx(
            request.request_id,
            request.requested_by,
            subject=subject,
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> DataExchangeDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, DataExchangeDecision)
        return decision

    def _attempt(self, request: DataExchangeRequest, started: float) -> DataExchangeDecision | None:
        try:
            snapshot = self._ledger.data_exchange_snapshot(request)
        except Exception:  # noqa: BLE001
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The healthcare ledger is unavailable; nothing was dispatched.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        hydrated = hydrate_data_exchange(request, snapshot, self._policy, self._clock())
        ctx = self._ctx(
            request,
            snapshot,
            payload_sha256=hydrated.payload_sha256,
            detected_phi_categories=hydrated.detected_phi_categories,
        )
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(DATA_EXCHANGE_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(DATA_EXCHANGE_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(DATA_EXCHANGE_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(DATA_EXCHANGE_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: DataExchangeRequest,
        snapshot: DataExchangeSnapshot,
        hydrated: DataExchangeHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> DataExchangeDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_data_exchange(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                payload_sha256=hydrated.payload_sha256,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.exchange(
                DataExchangeInstruction(
                    request=request,
                    recipient_digest=hydrated.recipient_digest,
                    subject_digest=hydrated.subject_digest,
                    payload_sha256=hydrated.payload_sha256,
                    verified_source_artifacts=hydrated.verified_source_artifacts,
                    **authorization.as_kwargs(),
                )
            )
            if not isinstance(result, DataExchangeResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise DataExchangeIndeterminate("the clinical exchange executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=DATA_EXCHANGE_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_data_exchange(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_data_exchange(
                request.request_id, status="completed", execution_ref=reference
            ),
        )
