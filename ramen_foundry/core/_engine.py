"""Shared decision engine for ledger-backed gates: recording, journaling, shadow mode and the release flow.

Ledger-backed gates differ in what they read and what they run. They do not differ in how a verified decision
becomes an action, so that part lives here once:

1. an optional ``reserve`` against a ledger, which reports a changed ledger as ``None`` so the caller can
   re-read it;
2. a journal entry written *before* the executor runs, failing closed when it cannot be written;
3. the executor, whose failure releases the reservation and whose uncertainty leaves it pending;
4. ``finalize`` and a closing journal entry.

The engine is also the single place that records blocks. The gates build their governed agents without a block
store, so every Layer 1 hold and every verified Layer 2 BLOCK is recorded here, once, through the public
``BlockRecorder``. Stage 1 messages are recorded in their masked form (see
:func:`~ramen_foundry.core._dispatch.static_steering`).

This module loads LangGraph and is imported only when a gate is.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ramen_foundry.core._dispatch import StageOutcome, journal_fields, static_steering
from ramen_foundry.core._sqlite import ApprovalUnavailable, DuplicateRequest, StaleSnapshot
from ramen_foundry.core.block_capture import LOCAL_PREFLIGHT_CODE, BlockRecorder
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.holds import (
    DUPLICATE_REQUEST,
    JOURNAL_UNAVAILABLE,
    LEDGER_UNAVAILABLE,
    TRIAL_RECEIPT,
    UNSPECIFIED_RULE,
)
from ramen_foundry.core.journal import DecisionJournal, JournalError, digest
from ramen_foundry.core.langgraph_nodes import SHADOW_LOG_HEADER, shadow_logger

logger = logging.getLogger(__name__)

DecisionStatus = Literal[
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
_BLOCKED: dict[str, tuple[DecisionStatus, Literal[1, 2] | None]] = {
    "LOCAL": ("BLOCKED_LOCAL", 1),
    "BLOCK": ("BLOCKED_LIVE", 2),
    "UNVERIFIED": ("BLOCKED_UNVERIFIED", None),
    "UNAVAILABLE": ("UNAVAILABLE", None),
}


def check_gate_options(
    *,
    journal: DecisionJournal | None,
    max_stale_retries: int,
    flags: Mapping[str, object],
) -> None:
    """Common constructor checks for ledger-backed gates: journal protocol, boolean flags and retry count."""
    if journal is not None and not isinstance(journal, DecisionJournal):
        raise TypeError("journal must implement DecisionJournal")
    for name, flag in flags.items():
        if not isinstance(flag, bool):
            raise ValueError(f"{name} must be True or False")
    if isinstance(max_stale_retries, bool) or not isinstance(max_stale_retries, int) or max_stale_retries < 0:
        raise ValueError("max_stale_retries must be a non-negative integer")


class ExecutionIndeterminate(Exception):
    """Raise from an executor when it cannot say whether the action happened. The reservation then stays pending."""


@dataclass(frozen=True)
class Authorization:
    """What an executor receives alongside its request.

    ``receipt_verdict`` is ``"ALLOW"`` for an enforced release. Under ``shadow_override`` the receipt (when
    there is one) is the verified BLOCK receipt, or there is none because a Layer 1 hold stopped the call
    before any evaluation.
    """

    receipt_id: str | None
    payload_hash: str | None
    receipt: Mapping[str, str]
    receipt_class: Literal["production", "trial"] | None
    receipt_verdict: Literal["ALLOW", "BLOCK"] | None
    shadow_override: bool
    overridden_findings: tuple[str, ...]

    def as_kwargs(self) -> dict[str, Any]:
        """The fields as keyword arguments, to build a gate's own subclass around them."""
        return {item.name: getattr(self, item.name) for item in dataclasses.fields(self)}


@dataclass(frozen=True)
class Decision:
    """The outcome of one request. ``reason`` is fixed policy text, never a request value."""

    status: DecisionStatus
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


@dataclass(frozen=True)
class Ctx:
    """Who and what a decision is about, as the journal records it. ``subject`` holds digests, never values."""

    request_id: str | None
    requested_by: str | None
    subject: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


class Engine:
    """One gate's shared state: the journal, the recorder and the shadow and trial policies."""

    def __init__(
        self,
        *,
        component: str,
        bundle_id: str,
        verb: str,
        noun: str,
        decision_cls: type[Decision],
        shadow_mode: bool,
        journal: DecisionJournal | None,
        allow_trial_receipts: bool,
        block_store: BlockStore | None,
        block_store_arguments: bool,
        provider_key: str | None = None,
        keep_result: bool = False,
        text_sanitizer: Callable[[str], str] | None = None,
    ) -> None:
        self.component = component
        self.shadow = shadow_mode
        self.journal = journal
        self.allow_trial = allow_trial_receipts
        self._verb, self._noun = verb, noun
        self._decision_cls = decision_cls
        self._keep_result = keep_result
        self._text_sanitizer = text_sanitizer
        self._recorder: BlockRecorder | None = None
        if block_store is not None:
            secrets = (provider_key, os.environ.get("RAMEN_API_KEY"), os.environ.get("OPENAI_API_KEY"))
            self._recorder = BlockRecorder(block_store, bundle_id, secrets, record_arguments=bool(block_store_arguments))

    @property
    def block_store(self) -> BlockStore | None:
        return self._recorder.store if self._recorder is not None else None

    def _sanitize(self, value: str | None) -> str | None:
        if value is None or self._text_sanitizer is None:
            return value
        return self._text_sanitizer(value)

    # -- recording ---------------------------------------------------------------------------
    def record_hold(self, tool_name: str, arguments: Mapping[str, Any], code: str, detail: str) -> None:
        """Keep a Layer 1 hold. The detail is stored in its masked form, as both finding detail and steering."""
        if self._recorder is not None:
            masked = self._sanitize(static_steering(detail)) or ""
            self._recorder.record_local(tool_name=tool_name, arguments=arguments, code=code, detail=masked, steering=masked)

    def record_stage(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        payload: str,
        stage: StageOutcome,
        verdict: Mapping[str, Any] | None,
    ) -> None:
        """Keep what a stage blocked: its Stage 1 hold, or a BLOCK whose signed receipt was verified."""
        if self._recorder is None:
            return
        if stage.kind == "LOCAL" and stage.reason:
            self.record_hold(tool_name, arguments, LOCAL_PREFLIGHT_CODE, stage.reason)
        elif stage.kind == "BLOCK" and verdict is not None:
            steering = stage.steering if stage.steering and stage.steering.strip() else None
            self._recorder.record_live(
                tool_name=tool_name,
                input_text=payload,
                verdict=verdict,
                steering=self._sanitize(steering),
                receipt=stage.receipt,
            )

    # -- journal -----------------------------------------------------------------------------
    def write(
        self,
        ctx: Ctx,
        event: str,
        outcome: str,
        *,
        stage: StageOutcome | None,
        layer: int | None,
        findings: tuple[str, ...],
        enforced: bool,
        reason: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append one entry. Raises :class:`JournalError`; ``None`` means there is no journal."""
        if self.journal is None:
            return None
        return self.journal.append(
            journal_fields(
                component=self.component,
                event=event,
                outcome=outcome,
                shadow_mode=self.shadow,
                enforced=enforced,
                request_id=ctx.request_id,
                requested_by=ctx.requested_by,
                layer=layer,
                stage=stage,
                findings=findings,
                subject=ctx.subject,
                extra={**ctx.extra, "reason": reason, **(extra or {})},
                text_sanitizer=self._text_sanitizer,
            )
        )

    # -- decisions ---------------------------------------------------------------------------
    def decision(
        self,
        started: float,
        status: DecisionStatus,
        ctx: Ctx,
        *,
        stage: StageOutcome | None,
        reason: str | None,
        layer: Literal[1, 2] | None,
        findings: tuple[str, ...],
        seq: int | None,
        shadow_overridden: bool = False,
        execution_ref: str | None = None,
        result: Any = None,
    ) -> Decision:
        fields: dict[str, Any] = {
            "status": status,
            "executed": status in ("EXECUTED", "SHADOW_EXECUTED"),
            "layer": layer,
            "reason": self._sanitize(reason),
            "steering": self._sanitize(stage.steering) if stage and status.startswith("BLOCKED") else None,
            "findings": findings,
            "receipt_id": stage.receipt_id if stage else None,
            "payload_hash": stage.payload_hash if stage else None,
            "receipt_verified": bool(stage and stage.receipt_verified),
            "shadow_overridden": shadow_overridden,
            "journal_seq": seq,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "execution_ref": execution_ref,
            "request_id": ctx.request_id,
        }
        if self._keep_result:
            fields["result"] = result
        return self._decision_cls(**fields)

    def finish(
        self,
        started: float,
        status: DecisionStatus,
        ctx: Ctx,
        *,
        reason: str | None,
        layer: Literal[1, 2] | None,
        findings: tuple[str, ...],
        stage: StageOutcome | None = None,
        journal: bool = True,
    ) -> Decision:
        """A decision that ends without the executor running. The journal write is best effort here."""
        seq = None
        if journal:
            outcome = {
                "BLOCKED_LOCAL": "BLOCKED_L1",
                "BLOCKED_LIVE": "BLOCKED_L2",
                "BLOCKED_UNVERIFIED": "UNVERIFIED",
            }.get(status, status)
            try:
                entry = self.write(ctx, "decision", outcome, stage=stage, layer=layer, findings=findings, enforced=True, reason=reason)
                seq = entry["seq"] if entry else None
            except JournalError:
                logger.warning("the decision journal could not record a blocked decision")
        return self.decision(started, status, ctx, stage=stage, reason=reason, layer=layer, findings=findings, seq=seq)

    def route(
        self,
        stage: StageOutcome,
        ctx: Ctx,
        started: float,
        *,
        release: Callable[[tuple[str, ...], str | None], Decision | None],
    ) -> Decision | None:
        """Turn a classified stage into a release, a shadow-mode release or a block."""
        if stage.kind == "ALLOW":
            if stage.receipt_class == "trial" and not self.allow_trial:
                return self.finish(
                    started,
                    "BLOCKED_UNVERIFIED",
                    ctx,
                    reason=f"A trial receipt is not authority to proceed; nothing was {self._verb}.",
                    layer=None,
                    findings=(TRIAL_RECEIPT,),
                    stage=stage,
                )
            return release((), None)
        if stage.kind in ("LOCAL", "BLOCK") and self.shadow:
            return release(stage.findings or (UNSPECIFIED_RULE,), stage.reason)
        status, layer = _BLOCKED[stage.kind]
        return self.finish(started, status, ctx, reason=stage.reason, layer=layer, findings=stage.findings, stage=stage)

    # -- the release flow --------------------------------------------------------------------
    def release(
        self,
        started: float,
        ctx: Ctx,
        *,
        tool_name: str,
        stage: StageOutcome | None,
        overridden: tuple[str, ...],
        override_reason: str | None,
        execute: Callable[[Authorization], Any],
        reserve: Callable[[bool], Any] | None = None,
        void: Callable[[], Any] | None = None,
        finalize: Callable[[str | None], Any] | None = None,
    ) -> Decision | None:
        """Reserve, journal, execute, finalize. ``None`` means the ledger moved: re-read and try again.

        ``overridden`` is empty for an enforced release and holds the findings a shadow-mode run let
        through otherwise. ``execute`` returns the executor's reference string (ledger-backed gates) or
        its result (the vault guard); it raises :class:`ExecutionIndeterminate` when unsure.
        """
        shadow_override = bool(overridden)
        if shadow_override:
            self._log_shadow(tool_name, ctx.request_id, stage, overridden, self._sanitize(override_reason))
        if reserve is not None:
            try:
                reserve(shadow_override)
            except StaleSnapshot:
                return None
            except (DuplicateRequest, ApprovalUnavailable):
                return self.finish(
                    started,
                    "BLOCKED_LOCAL",
                    ctx,
                    reason=f"The request or one of its approvals was already used; nothing was {self._verb}.",
                    layer=1,
                    findings=(DUPLICATE_REQUEST,),
                )
            except Exception:  # noqa: BLE001 - an unusable ledger must stop the action
                return self.finish(
                    started,
                    "UNAVAILABLE",
                    ctx,
                    reason=f"The ledger is unavailable; nothing was {self._verb}.",
                    layer=None,
                    findings=(LEDGER_UNAVAILABLE,),
                )
        layer: Literal[1, 2] | None = None
        if shadow_override:
            layer = 1 if stage is None or stage.kind == "LOCAL" else 2
        try:
            entry = self.write(
                ctx,
                "authorized",
                "SHADOW_OBSERVED" if shadow_override else "ALLOWED",
                stage=stage,
                layer=layer,
                findings=overridden,
                enforced=not shadow_override,
            )
        except JournalError:
            self._void(void)
            return self.finish(
                started,
                "UNAVAILABLE",
                ctx,
                reason=f"The decision journal could not be written; nothing was {self._verb}.",
                layer=None,
                findings=(JOURNAL_UNAVAILABLE,),
                stage=stage,
                journal=False,
            )
        seq = entry["seq"] if entry else None
        try:
            result = execute(self.authorization(stage, overridden))
        except ExecutionIndeterminate:
            seq = self._after(ctx, "EXECUTION_INDETERMINATE", stage, overridden, seq, released=False)
            return self.decision(
                started,
                "EXECUTION_INDETERMINATE",
                ctx,
                stage=stage,
                reason=f"The {self._noun} did not confirm execution.",
                layer=None,
                findings=overridden,
                seq=seq,
                shadow_overridden=shadow_override,
            )
        except Exception:  # noqa: BLE001 - the executor says nothing happened
            self._void(void)
            seq = self._after(ctx, "EXECUTION_FAILED", stage, overridden, seq, released=True)
            return self.decision(
                started,
                "EXECUTION_FAILED",
                ctx,
                stage=stage,
                reason=f"The {self._noun} failed; nothing was {self._verb}.",
                layer=None,
                findings=overridden,
                seq=seq,
                shadow_overridden=shadow_override,
            )
        # A vault's result belongs to the caller and is never kept; a ledger gate's result is its reference string.
        reference = None if self._keep_result else result if isinstance(result, str) else None
        if finalize is not None:
            try:
                finalize(reference)
            except Exception:  # noqa: BLE001 - the action ran; the operator reconciles a pending row
                logger.warning("the ledger could not finalize an executed request; it stays pending")
        seq = self._after(ctx, "EXECUTED", stage, overridden, seq, released=False, reference=reference)
        return self.decision(
            started,
            "SHADOW_EXECUTED" if shadow_override else "EXECUTED",
            ctx,
            stage=stage,
            reason=None,
            layer=None,
            findings=overridden,
            seq=seq,
            shadow_overridden=shadow_override,
            execution_ref=reference,
            result=result,
        )

    def authorization(self, stage: StageOutcome | None, overridden: tuple[str, ...]) -> Authorization:
        receipt = stage.receipt if stage and stage.receipt else None
        picked = {key: receipt[key] for key in ("kid", "signature", "canonical_payload") if isinstance(receipt.get(key), str)} if receipt else {}
        return Authorization(
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt=picked,
            receipt_class="trial" if stage and stage.receipt_class == "trial" else "production" if stage and stage.receipt_class else None,
            receipt_verdict=None if stage is None or stage.kind == "LOCAL" else "ALLOW" if stage.kind == "ALLOW" else "BLOCK",
            shadow_override=bool(overridden),
            overridden_findings=overridden,
        )

    # -- internals ---------------------------------------------------------------------------
    def _after(
        self,
        ctx: Ctx,
        outcome: str,
        stage: StageOutcome | None,
        overridden: tuple[str, ...],
        seq: int | None,
        *,
        released: bool,
        reference: str | None = None,
    ) -> int | None:
        try:
            entry = self.write(
                ctx,
                "execution",
                outcome,
                stage=stage,
                layer=None,
                findings=overridden,
                enforced=not overridden,
                extra={"released": released, "execution_ref_digest": digest(reference) if reference else None},
            )
            return entry["seq"] if entry else seq
        except JournalError:
            logger.warning("the decision journal could not record an execution result")
            return seq

    @staticmethod
    def _void(void: Callable[[], Any] | None) -> None:
        if void is None:
            return
        try:
            void()
        except Exception:  # noqa: BLE001
            logger.warning("the ledger could not release a reservation")

    @staticmethod
    def _log_shadow(
        tool_name: str, request_id: str | None, stage: StageOutcome | None, findings: tuple[str, ...], reason: str | None
    ) -> None:
        shadow_logger.warning(
            "\n".join(
                (
                    SHADOW_LOG_HEADER,
                    "Receipt ID: %s",
                    "Findings: %s",
                    "Reason: %s",
                    "Tool: %s  request_id=%s",
                    "Action: executor called anyway (shadow_mode=True)",
                )
            ),
            (stage.receipt_id if stage else None) or "<none>",
            ",".join(findings) or "<none>",
            static_steering(reason) if reason else "<none>",
            tool_name,
            request_id or "<none>",
        )
