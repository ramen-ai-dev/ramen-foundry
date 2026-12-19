"""``FilingIntegrityGate``: court-filing & formal-memo citation integrity and counsel sign-off gate.

Pre-execution legal-operations control targeting ``submit_legal_filing`` under ``ramen__legal_workflow_invariance``
(Policy #1 ``ba41ea55…``). Layer 1 verifies primary-source citations against the ledger, blocks unresolved
``[CITE]`` placeholders, confirms case-record grounding (or explicit pre-discovery qualification), and verifies a
single-use Ed25519 supervising-attorney sign-off token bound to the exact filing digest via
:class:`~ramen_foundry.core.evidence.Ed25519TokenVerifier`, while preserving internal
``draft_for_attorney_review`` and ``admin_docket_metadata`` carve-outs. Layer 2 evaluates the hydrated payload
and verifies the Schema V5 receipt before a two-phase ``reserve -> execute -> finalize`` release.

``block_store_arguments`` defaults to ``False`` and only SHA-256 digests for client/matter IDs enter SQLite or
the journal. This module loads LangGraph; import through ``ramen_foundry.legal`` for lazy PEP 562 access.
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
    LegalFilingHydrated,
    LegalFilingPolicy,
    extract_legal_token_metadata,
    hydrate_legal_filing,
)
from .ledger import LegalLedger
from .models import (
    LEGAL_FILING_TOOL,
    CounselRecord,
    LegalFilingRequest,
    LegalFilingSnapshot,
    parse_legal_filing_request,
)
from .privilege_detector import redact_privilege_text

COMPONENT = "filing_integrity_gate"


class FilingIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when filing dispatch status is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class FilingInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: LegalFilingRequest
    matter_digest: str
    client_digest: str
    filing_hash: str
    counsel: CounselRecord | None


@dataclass(frozen=True)
class FilingResult:
    """Executor confirmation that the filing or memo was dispatched."""

    execution_ref: str


@runtime_checkable
class LegalFilingExecutor(Protocol):
    """Submits a legal filing or memo only after a verified ALLOW (or shadow override)."""

    def submit(self, instruction: FilingInstruction) -> FilingResult: ...


@dataclass(frozen=True)
class FilingDecision(Decision):
    """Outcome of one :meth:`FilingIntegrityGate.submit` call."""

    @property
    def routed_to_counsel_review(self) -> bool:
        """True when a fail-closed hold or block routes the filing to supervising-attorney review."""
        return self.status in ("BLOCKED_LOCAL", "BLOCKED_LIVE", "BLOCKED_UNVERIFIED", "UNAVAILABLE")


class FilingIntegrityGate:
    """Stateful court-filing citation-verification and supervising-counsel sign-off gate. Thread-safe.

    Pre-execution legal-operations control. Defaults to ``block_store_arguments=False``, ``shadow_mode=False``,
    and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: LegalLedger,
        executor: LegalFilingExecutor,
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
        if not isinstance(executor, LegalFilingExecutor):
            raise TypeError("executor must implement LegalFilingExecutor")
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
        self._policy = LegalFilingPolicy(
            known_confidential_terms=terms,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._capture = VerdictCapture(client)
        self._marker = Marker(LEGAL_FILING_TOOL)
        self._agent = capturing(LegalGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=LegalGateAgent.bundle_id,
            verb="submitted",
            noun="legal filing executor",
            decision_cls=FilingDecision,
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

    def submit(self, request: LegalFilingRequest | Mapping[str, Any]) -> FilingDecision:
        """Evaluate and optionally submit one legal filing. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_legal_filing_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The legal filing request is invalid: {error}",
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
            reason="The legal ledger changed while the filing was evaluated; routed to supervising-attorney review.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(self, request: LegalFilingRequest, snapshot: LegalFilingSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "request_digest": digest(canonical_json(request.redacted_arguments())),
                "matter_digest": digest(normalize_key(request.matter_id)),
                "client_digest": digest(normalize_key(request.client_id)),
                "submission_type": request.submission_type,
                "destination_channel": request.destination_channel,
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> FilingDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, FilingDecision)
        return decision

    def _attempt(self, request: LegalFilingRequest, started: float) -> FilingDecision | None:
        _kid, token_jti, counsel_id = extract_legal_token_metadata(
            request.counsel_attestation_token, actor_claim="counsel_id"
        )
        try:
            snapshot = self._ledger.legal_filing_snapshot(
                request,
                token_jti=token_jti,
                counsel_id=counsel_id,
            )
        except Exception:  # noqa: BLE001 - fail closed when ledger is unreadable
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The legal ledger is unavailable; routed to supervising-attorney review.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_legal_filing(
            request,
            snapshot,
            self._policy,
            self._clock(),
            counsel_verifier=self._counsel_verifier,
        )
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(LEGAL_FILING_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(LEGAL_FILING_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(LEGAL_FILING_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(LEGAL_FILING_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: LegalFilingRequest,
        snapshot: LegalFilingSnapshot,
        hydrated: LegalFilingHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> FilingDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_legal_filing(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_token_jti=hydrated.consume_token_jti,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.submit(
                FilingInstruction(
                    request=request,
                    matter_digest=hydrated.matter_digest,
                    client_digest=hydrated.client_digest,
                    filing_hash=hydrated.filing_hash,
                    counsel=snapshot.counsel,
                    **authorization.as_kwargs(),
                )
            )
            if not isinstance(result, FilingResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise FilingIndeterminate("the legal filing executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=LEGAL_FILING_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_legal_filing(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_legal_filing(
                request.request_id, status="submitted", execution_ref=reference
            ),
        )
