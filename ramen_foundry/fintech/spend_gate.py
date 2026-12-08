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

This module loads LangGraph. Import it through ``ramen_foundry.fintech`` for lazy access.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from ramen_ai import RamenClient

from ramen_foundry.core.block_capture import BlockRecorder
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.evidence import EvidenceVerifier
from ramen_foundry.core.langgraph_nodes import SHADOW_LOG_HEADER, shadow_logger
from ramen_foundry.templates.authorization import AUTHORIZATION_GATE_BUNDLE_ID

from . import evidence as _evidence
from ._dispatch import (
    CapturingAuthorizationAgent,
    Marker,
    StageOutcome,
    VerdictCapture,
    classify_stage,
    evaluated_payload,
    journal_fields,
)
from .evidence import Hold, HydrationPolicy, Hydrated, hydrate
from .journal import DecisionJournal, JournalError, canonical_json, digest
from .ledger import ApprovalUnavailable, DuplicateRequest, SpendLedger, StaleSnapshot
from ._money import decimal_text
from .models import LedgerSnapshot, PaymentRequest, parse_payment_request

logger = logging.getLogger(__name__)

COMPONENT = "ledger_spend_gate"
TOOL_NAME = "release_payment"
LEDGER_UNAVAILABLE = "LEDGER_UNAVAILABLE"
JOURNAL_UNAVAILABLE = "JOURNAL_UNAVAILABLE"
TRIAL_RECEIPT = "TRIAL_RECEIPT"

GateStatus = Literal[
    "EXECUTED",
    "SHADOW_EXECUTED",
    "BLOCKED_LOCAL",
    "BLOCKED_LIVE",
    "BLOCKED_UNVERIFIED",
    "UNAVAILABLE",
    "STALE_LEDGER",
    "EXECUTION_FAILED",
    "EXECUTION_INDETERMINATE",
]

_STATUS_FOR_STAGE: dict[str, GateStatus] = {
    "LOCAL": "BLOCKED_LOCAL",
    "BLOCK": "BLOCKED_LIVE",
    "UNVERIFIED": "BLOCKED_UNVERIFIED",
    "UNAVAILABLE": "UNAVAILABLE",
}


class SignerIndeterminate(Exception):
    """Raise from a signer when it cannot say whether money moved. The payment then stays ``pending``."""


@dataclass(frozen=True)
class SignRequest:
    """What the signer receives. ``receipt_verdict`` is ``"ALLOW"`` for an enforced release.

    Under ``shadow_override`` the receipt (when there is one) is the verified BLOCK receipt, or there is
    none because a Layer 1 hold stopped the call before any evaluation.
    """

    request: PaymentRequest
    receipt_id: str | None
    payload_hash: str | None
    receipt: Mapping[str, str]
    receipt_class: Literal["production", "trial"] | None
    receipt_verdict: Literal["ALLOW", "BLOCK"] | None
    shadow_override: bool
    overridden_findings: tuple[str, ...]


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
class GateDecision:
    """The outcome of one :meth:`LedgerSpendGate.submit`. ``reason`` is fixed policy text, never a value."""

    status: GateStatus
    executed: bool
    layer: Literal[1, 2] | None
    reason: str | None
    steering: str | None
    findings: tuple[str, ...]
    receipt_id: str | None
    payload_hash: str | None
    receipt_verified: bool
    shadow_overridden: bool
    journal_seq: int | None
    latency_ms: float
    execution_ref: str | None = None
    request_id: str | None = None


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
        self._shadow = shadow_mode
        self._journal = journal
        self._allow_trial = allow_trial_receipts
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
        self._agent = CapturingAuthorizationAgent(
            client=self._capture,
            tools={TOOL_NAME: self._marker.tool},
            budget_verifier=budget_verifier,
            approval_verifier=approval_verifier,
            dual_control_threshold_usd=dual_control_threshold_usd,
            required_approvers=required_approvers,
            provider_key=provider_key,
            provider_name=provider_name,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
        )
        self._recorder: BlockRecorder | None = None
        if block_store is not None:
            secrets = (provider_key, os.environ.get("RAMEN_API_KEY"), os.environ.get("OPENAI_API_KEY"))
            self._recorder = BlockRecorder(
                block_store, AUTHORIZATION_GATE_BUNDLE_ID, secrets, record_arguments=bool(block_store_arguments)
            )

    @property
    def shadow_mode(self) -> bool:
        return self._shadow

    @property
    def block_store(self) -> BlockStore | None:
        return self._agent.block_store

    @property
    def journal(self) -> DecisionJournal | None:
        return self._journal

    # -- public ------------------------------------------------------------------------------
    def submit(self, request: PaymentRequest | Mapping[str, Any]) -> GateDecision:
        """Decide one payment. Never raises for a policy outcome; every outcome is a :class:`GateDecision`."""
        started = time.perf_counter()
        try:
            parsed = parse_payment_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                None,
                started,
                "BLOCKED_LOCAL",
                reason=f"The payment request is invalid: {error}",
                layer=1,
                findings=(_evidence.INVALID_REQUEST,),
                request_id=raw_id if isinstance(raw_id, str) else None,
            )
        for _ in range(self._retries + 1):
            decision = self._attempt(parsed, started)
            if decision is not None:
                return decision
        return self._finish(
            parsed,
            started,
            "STALE_LEDGER",
            reason="The spend ledger kept changing while the payment was evaluated; nothing was signed.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    # -- one attempt -------------------------------------------------------------------------
    def _attempt(self, request: PaymentRequest, started: float) -> GateDecision | None:
        """One snapshot-to-signature pass. ``None`` means the ledger moved and the caller should retry."""
        try:
            snapshot = self._ledger.snapshot(request, window_hours=self._policy.same_payee_window_hours)
        except Exception:  # noqa: BLE001 - an unreadable ledger must stop the payment
            return self._finish(
                request,
                started,
                "UNAVAILABLE",
                reason="The spend ledger is unavailable; nothing was signed.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        hydrated = hydrate(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._record_hold(request, hold)
            if self._shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, None, started, (hold.code,), hold.detail)
            return self._finish(
                request, started, "BLOCKED_LOCAL", reason=hold.detail, layer=1, findings=(hold.code,), snapshot=snapshot
            )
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
        if stage.kind == "ALLOW":
            if stage.receipt_class == "trial" and not self._allow_trial:
                return self._finish(
                    request,
                    started,
                    "BLOCKED_UNVERIFIED",
                    reason="A trial receipt is not signing authority; nothing was signed.",
                    layer=None,
                    findings=(TRIAL_RECEIPT,),
                    stage=stage,
                    snapshot=snapshot,
                )
            return self._release(request, snapshot, hydrated, stage, started, (), None)
        if stage.kind in ("LOCAL", "BLOCK") and self._shadow:
            return self._release(request, snapshot, hydrated, stage, started, stage.findings, stage.reason)
        status = _STATUS_FOR_STAGE[stage.kind]
        return self._finish(
            request,
            started,
            status,
            reason=stage.reason,
            layer=1 if stage.kind == "LOCAL" else 2 if stage.kind == "BLOCK" else None,
            findings=stage.findings,
            stage=stage,
            snapshot=snapshot,
        )

    def _release(
        self,
        request: PaymentRequest,
        snapshot: LedgerSnapshot,
        hydrated: Hydrated,
        stage: StageOutcome | None,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> GateDecision | None:
        """Reserve, journal, sign, finalize. ``overridden`` is non-empty only for a shadow-mode release."""
        shadow_override = bool(overridden)
        if shadow_override:
            self._log_shadow(request, stage, overridden, override_reason)
        try:
            self._ledger.reserve(
                request,
                snapshot,
                clearance_id=hydrated.clearance_id,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_tokens=tuple(item.approval_token for item in snapshot.approvals if item.consumed_by is None),
                shadow_override=shadow_override,
            )
        except StaleSnapshot:
            return None
        except (DuplicateRequest, ApprovalUnavailable):
            code = _evidence.DUPLICATE_REQUEST
            return self._finish(
                request,
                started,
                "BLOCKED_LOCAL",
                reason="The request or one of its approvals was already used; nothing was signed.",
                layer=1,
                findings=(code,),
                snapshot=snapshot,
            )
        except Exception:  # noqa: BLE001
            return self._finish(
                request,
                started,
                "UNAVAILABLE",
                reason="The spend ledger is unavailable; nothing was signed.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
                snapshot=snapshot,
            )
        layer: Literal[1, 2] | None = None
        if shadow_override:
            layer = 1 if stage is None or stage.kind == "LOCAL" else 2
        try:
            entry = self._write(
                request,
                "authorized",
                "SHADOW_OBSERVED" if shadow_override else "ALLOWED",
                stage=stage,
                layer=layer,
                findings=overridden,
                snapshot=snapshot,
                enforced=not shadow_override,
            )
        except JournalError:
            self._void(request.request_id)
            return self._finish(
                request,
                started,
                "UNAVAILABLE",
                reason="The decision journal could not be written; nothing was signed.",
                layer=None,
                findings=(JOURNAL_UNAVAILABLE,),
                stage=stage,
                snapshot=snapshot,
                journal=False,
            )
        receipt = stage.receipt if stage and stage.receipt else None
        instruction = SignRequest(
            request=request,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt={key: receipt[key] for key in ("kid", "signature", "canonical_payload") if isinstance(receipt.get(key), str)}
            if receipt
            else {},
            receipt_class="trial" if stage and stage.receipt_class == "trial" else "production" if stage and stage.receipt_class else None,
            receipt_verdict=None if stage is None or stage.kind == "LOCAL" else "ALLOW" if stage.kind == "ALLOW" else "BLOCK",
            shadow_override=shadow_override,
            overridden_findings=overridden,
        )
        seq = entry["seq"] if entry else None
        try:
            result = self._signer.sign(instruction)
            if not isinstance(result, SignerResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise SignerIndeterminate("the signer returned no execution reference")
        except SignerIndeterminate:
            return self._after_signer(request, started, "EXECUTION_INDETERMINATE", stage, snapshot, overridden, seq, released=False)
        except Exception:  # noqa: BLE001 - the signer says nothing was executed
            self._void(request.request_id)
            return self._after_signer(request, started, "EXECUTION_FAILED", stage, snapshot, overridden, seq, released=True)
        try:
            self._ledger.finalize(request.request_id, status="paid", execution_ref=result.execution_ref)
        except Exception:  # noqa: BLE001 - the payment ran; the operator reconciles a pending row
            logger.warning("the spend ledger could not mark an executed payment as paid; it stays pending")
        return self._after_signer(
            request,
            started,
            "SHADOW_EXECUTED" if shadow_override else "EXECUTED",
            stage,
            snapshot,
            overridden,
            seq,
            released=False,
            execution_ref=result.execution_ref,
        )

    def _after_signer(
        self,
        request: PaymentRequest,
        started: float,
        status: GateStatus,
        stage: StageOutcome | None,
        snapshot: LedgerSnapshot,
        overridden: tuple[str, ...],
        authorized_seq: int | None,
        *,
        released: bool,
        execution_ref: str | None = None,
    ) -> GateDecision:
        outcome = {
            "EXECUTED": "EXECUTED",
            "SHADOW_EXECUTED": "EXECUTED",
            "EXECUTION_FAILED": "EXECUTION_FAILED",
            "EXECUTION_INDETERMINATE": "EXECUTION_INDETERMINATE",
        }[status]
        seq = authorized_seq
        try:
            entry = self._write(
                request,
                "execution",
                outcome,
                stage=stage,
                layer=None,
                findings=overridden,
                snapshot=snapshot,
                enforced=not overridden,
                extra={"released": released, "execution_ref_digest": digest(execution_ref) if execution_ref else None},
            )
            seq = entry["seq"] if entry else seq
        except JournalError:
            logger.warning("the decision journal could not record an execution result")
        return GateDecision(
            status=status,
            executed=status in ("EXECUTED", "SHADOW_EXECUTED"),
            layer=None,
            reason=None if status in ("EXECUTED", "SHADOW_EXECUTED") else "The signer did not confirm execution.",
            steering=None,
            findings=overridden,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt_verified=bool(stage and stage.receipt_verified),
            shadow_overridden=bool(overridden),
            journal_seq=seq,
            latency_ms=(time.perf_counter() - started) * 1000,
            execution_ref=execution_ref,
            request_id=request.request_id,
        )

    # -- helpers -----------------------------------------------------------------------------
    def _finish(
        self,
        request: PaymentRequest | None,
        started: float,
        status: GateStatus,
        *,
        reason: str | None,
        layer: Literal[1, 2] | None,
        findings: tuple[str, ...],
        stage: StageOutcome | None = None,
        snapshot: LedgerSnapshot | None = None,
        request_id: str | None = None,
        journal: bool = True,
    ) -> GateDecision:
        """A decision that ends without the signer running. The journal write is best effort here."""
        seq = None
        outcome = {
            "BLOCKED_LOCAL": "BLOCKED_L1",
            "BLOCKED_LIVE": "BLOCKED_L2",
            "BLOCKED_UNVERIFIED": "UNVERIFIED",
            "UNAVAILABLE": "UNAVAILABLE",
            "STALE_LEDGER": "STALE_LEDGER",
        }.get(status, status)
        if journal:
            try:
                entry = self._write(
                    request,
                    "decision",
                    outcome,
                    stage=stage,
                    layer=layer,
                    findings=findings,
                    snapshot=snapshot,
                    enforced=True,
                    request_id=request_id,
                    reason=reason,
                )
                seq = entry["seq"] if entry else None
            except JournalError:
                logger.warning("the decision journal could not record a blocked decision")
        return GateDecision(
            status=status,
            executed=False,
            layer=layer,
            reason=reason,
            steering=stage.steering if stage else None,
            findings=findings,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt_verified=bool(stage and stage.receipt_verified),
            shadow_overridden=False,
            journal_seq=seq,
            latency_ms=(time.perf_counter() - started) * 1000,
            request_id=request.request_id if request else request_id,
        )

    def _write(
        self,
        request: PaymentRequest | None,
        event: str,
        outcome: str,
        *,
        stage: StageOutcome | None,
        layer: int | None,
        findings: tuple[str, ...],
        snapshot: LedgerSnapshot | None,
        enforced: bool,
        request_id: str | None = None,
        reason: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if self._journal is None:
            return None
        subject: dict[str, Any] = {}
        if request is not None:
            subject = {
                "digest": digest(canonical_json(request.arguments())),
                "amount_usd": decimal_text(request.amount_usd),
                "invoice_id": request.invoice_id,
            }
        body = {
            "ledger_id": getattr(self._ledger, "ledger_id", None),
            "ledger_revision": snapshot.revision if snapshot else None,
            "reason": reason,
            **(extra or {}),
        }
        return self._journal.append(
            journal_fields(
                component=COMPONENT,
                event=event,
                outcome=outcome,
                shadow_mode=self._shadow,
                enforced=enforced,
                request_id=request.request_id if request else request_id,
                requested_by=request.requested_by if request else None,
                layer=layer,
                stage=stage,
                findings=findings,
                subject=subject,
                extra=body,
            )
        )

    def _record_hold(self, request: PaymentRequest, hold: Hold) -> None:
        if self._recorder is not None:
            self._recorder.record_local(
                tool_name=TOOL_NAME,
                arguments=request.arguments(),
                code=hold.code,
                detail=hold.detail,
                steering=hold.detail,
            )

    def _void(self, request_id: str) -> None:
        try:
            self._ledger.finalize(request_id, status="void")
        except Exception:  # noqa: BLE001
            logger.warning("the spend ledger could not release a reservation")

    def _log_shadow(
        self, request: PaymentRequest, stage: StageOutcome | None, findings: tuple[str, ...], reason: str | None
    ) -> None:
        shadow_logger.warning(
            "\n".join(
                (
                    SHADOW_LOG_HEADER,
                    "Receipt ID: %s",
                    "Findings: %s",
                    "Reason: %s",
                    "Tool: %s  request_id=%s",
                    "Action: signer called anyway (shadow_mode=True)",
                )
            ),
            (stage.receipt_id if stage else None) or "<none>",
            ",".join(findings) or "<none>",
            reason or "<none>",
            TOOL_NAME,
            request.request_id,
        )

