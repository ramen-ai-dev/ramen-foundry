"""``LedgerSpendGate``: a payment gate that reads its facts from a spend ledger and signs only on a verified ALLOW.

The requesting agent supplies a compact :class:`~.models.PaymentRequest`. The gate hydrates every
balance, limit, exposure, invoice total and approval from the :class:`~.ledger.SpendLedger`, runs the
unmodified 0.3.0 :class:`~ramen_foundry.templates.AuthorizationGateAgent` (Stage 1 exact local checks, then
Stage 2 the ``ramen__financial_authorization_invariance`` bundle with a Schema V5 receipt), re-verifies the
signed receipt itself, and only then reserves the payment, calls your :class:`PaymentSigner` and finalizes.
No lock is held while the signer runs.

``shadow_mode`` follows ``RamenToolNode``: a verified BLOCK or a Layer 1 hold is logged, recorded and
journaled, and the signer still runs (flagged ``shadow_override``). Holds about the ledger itself (a
missing clearance, limit or vendor record, a duplicate request, an unloaded or stale ledger), an
unavailable evaluation, an unverifiable receipt and a journal failure stay blocks. ``RAMEN_SHADOW_MODE`` is
ignored: shadow mode is an explicit argument.

The shared release flow lives in :mod:`ramen_foundry.fintech._engine`. This module loads LangGraph. Import
it through ``ramen_foundry.fintech`` for lazy access.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from ramen_ai import RamenClient

from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.evidence import EvidenceVerifier
from ramen_foundry.templates.authorization import AUTHORIZATION_GATE_BUNDLE_ID, AuthorizationGateAgent

from ._dispatch import Marker, VerdictCapture, capturing, classify_stage, evaluated_payload
from ._engine import Authorization, Ctx, Decision, DecisionStatus, Engine, ExecutionIndeterminate
from ._money import decimal_text
from .evidence import HydrationPolicy, Hydrated, hydrate
from .holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from .journal import DecisionJournal, canonical_json, digest
from .ledger import SpendLedger
from .models import LedgerSnapshot, PaymentRequest, parse_payment_request

COMPONENT = "ledger_spend_gate"
TOOL_NAME = "release_payment"
GateStatus = DecisionStatus


class SignerIndeterminate(ExecutionIndeterminate):
    """Raise from a signer when it cannot say whether money moved. The payment then stays ``pending``."""


@dataclass(frozen=True)
class SignRequest(Authorization):
    """What the signer receives: the payment request and the verified authorization (see :class:`Authorization`)."""

    request: PaymentRequest


@dataclass(frozen=True)
class SignerResult:
    """A signer's report that it executed the payment. ``execution_ref`` is the signer's own reference."""

    execution_ref: str


@runtime_checkable
class PaymentSigner(Protocol):
    """Executes a payment. Called only after a verified ALLOW, or in a shadow-mode override.

    Raise to say nothing was executed (the reservation is released). Raise :class:`SignerIndeterminate`
    when it is unknown whether money moved (the payment stays ``pending`` and keeps counting).
    """

    def sign(self, instruction: SignRequest) -> SignerResult: ...


@dataclass(frozen=True)
class GateDecision(Decision):
    """The outcome of one :meth:`LedgerSpendGate.submit`."""


class LedgerSpendGate:
    """Gate one payment request at a time against a spend ledger. Thread-safe.

    ``shadow_mode`` must be given explicitly. ``block_store`` keeps each verified BLOCK (layer 2) and each
    local hold (layer 1) as a deduplicated candidate; ``journal`` records every decision in a hash chain.
    A journal that cannot be written stops the payment before the signer runs. ``allow_trial_receipts``
    (default ``False``) refuses a keyless-trial ALLOW as signing authority.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: SpendLedger,
        signer: PaymentSigner,
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = True,
        journal: DecisionJournal | None = None,
        budget_verifier: EvidenceVerifier | None = None,
        approval_verifier: EvidenceVerifier | None = None,
        dual_control_threshold_usd: float | None = None,
        required_approvers: int | None = None,
        same_payee_window_hours: float | None = None,
        vendor_active_statuses: frozenset[str] = frozenset({"active"}),
        max_ledger_age: timedelta | None = None,
        require_synced: bool = True,
        ledger_label: str = "spend ledger",
        allow_trial_receipts: bool = False,
        max_stale_retries: int = 1,
        provider_key: str | None = None,
        provider_name: str | None = None,
        public_keys: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, SpendLedger):
            raise TypeError("ledger must implement SpendLedger")
        if not isinstance(signer, PaymentSigner):
            raise TypeError("signer must implement PaymentSigner")
        if journal is not None and not isinstance(journal, DecisionJournal):
            raise TypeError("journal must implement DecisionJournal")
        for name, flag in (
            ("shadow_mode", shadow_mode),
            ("allow_trial_receipts", allow_trial_receipts),
            ("require_synced", require_synced),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be True or False")
        if isinstance(max_stale_retries, bool) or not isinstance(max_stale_retries, int) or max_stale_retries < 0:
            raise ValueError("max_stale_retries must be a non-negative integer")
        if same_payee_window_hours is not None and (
            isinstance(same_payee_window_hours, bool)
            or not isinstance(same_payee_window_hours, (int, float))
            or same_payee_window_hours <= 0
        ):
            raise ValueError("same_payee_window_hours must be None or a positive number of hours")
        self._ledger = ledger
        self._signer = signer
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._policy = HydrationPolicy(
            vendor_active_statuses=frozenset(vendor_active_statuses),
            same_payee_window_hours=float(same_payee_window_hours) if same_payee_window_hours is not None else None,
            ledger_label=ledger_label,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._capture = VerdictCapture(client)
        self._marker = Marker(TOOL_NAME)
        # The agent gets no block store: the engine records every hold and block, once.
        self._agent = capturing(AuthorizationGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            budget_verifier=budget_verifier,
            approval_verifier=approval_verifier,
            dual_control_threshold_usd=dual_control_threshold_usd,
            required_approvers=required_approvers,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=AUTHORIZATION_GATE_BUNDLE_ID,
            verb="signed",
            noun="signer",
            decision_cls=GateDecision,
            shadow_mode=shadow_mode,
            journal=journal,
            allow_trial_receipts=allow_trial_receipts,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
            provider_key=provider_key,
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

    # -- public ------------------------------------------------------------------------------
    def submit(self, request: PaymentRequest | Mapping[str, Any]) -> GateDecision:
        """Decide one payment. Never raises for a policy outcome; every outcome is a :class:`GateDecision`."""
        started = time.perf_counter()
        try:
            parsed = parse_payment_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The payment request is invalid: {error}",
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
            reason="The spend ledger kept changing while the payment was evaluated; nothing was signed.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    # -- one attempt -------------------------------------------------------------------------
    def _ctx(self, request: PaymentRequest, snapshot: LedgerSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "digest": digest(canonical_json(request.arguments())),
                "amount_usd": decimal_text(request.amount_usd),
                "invoice_id": request.invoice_id,
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> GateDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, GateDecision)
        return decision

    def _attempt(self, request: PaymentRequest, started: float) -> GateDecision | None:
        """One snapshot-to-signature pass. ``None`` means the ledger moved and the caller should retry."""
        try:
            snapshot = self._ledger.snapshot(request, window_hours=self._policy.same_payee_window_hours)
        except Exception:  # noqa: BLE001 - an unreadable ledger must stop the payment
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The spend ledger is unavailable; nothing was signed.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(TOOL_NAME, request.arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(TOOL_NAME, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(TOOL_NAME, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(TOOL_NAME, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: PaymentRequest,
        snapshot: LedgerSnapshot,
        hydrated: Hydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> GateDecision | None:
        """Reserve, journal, sign, finalize through the shared engine."""
        consume = tuple(item.approval_token for item in snapshot.approvals if item.consumed_by is None)

        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve(
                request,
                snapshot,
                clearance_id=hydrated.clearance_id,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_tokens=consume,
                shadow_override=shadow_override,
            )

        def sign(authorization: Authorization) -> str:
            result = self._signer.sign(SignRequest(request=request, **authorization.as_kwargs()))
            if not isinstance(result, SignerResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise SignerIndeterminate("the signer returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=TOOL_NAME,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=sign,
            reserve=reserve,
            void=lambda: self._ledger.finalize(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize(request.request_id, status="paid", execution_ref=reference),
        )
