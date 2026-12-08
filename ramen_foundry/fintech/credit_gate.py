"""``CreditAdverseActionGate``: an adverse-action gate that issues a notice only on a verified ALLOW.

The requesting agent supplies a compact :class:`~.banking_models.NoticeRequest`: the application, the decision, the
stated principal reasons, the model hash and the model's attribution summary. Layer 1 checks the structure of an
adverse-action notice against the :class:`~.banking_ledger.BankingLedger` and your configuration, before any
evaluation request:

* the model or scorecard is registered in the ledger;
* the notice states between one and ``max_reasons`` principal reasons (default 4), each in your ``reason_catalog``
  (an empty, vague or unlisted reason is a hold) and none twice;
* no reason and no model attribute matches your ``prohibited_attributes`` (a prohibited basis or a proxy for one).

Only a notice that clears Layer 1 reaches Layer 2, the ``ramen__fintech_banking_invariance`` bundle, whose Schema V5
receipt the gate verifies itself. Then it reserves the notice, calls your :class:`AdverseActionSink` and finalizes.
The catalog, the prohibited list and the limit are yours: this library carries none of them, and a Layer 1 pass does
not replace your fair-lending review.

``shadow_mode`` follows ``RamenToolNode`` (see :class:`~.wire_gate.WireExecutionGate`). The journal holds digests of
the application, never an attribution value or a reason.

The shared release flow lives in :mod:`ramen_foundry.fintech._engine`. This module loads LangGraph. Import it
through ``ramen_foundry.fintech`` for lazy access.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from ramen_ai import RamenClient

from ramen_foundry.core.block_store import BlockStore

from ._banking_agent import BankingGateAgent, check_gate_options
from ._dispatch import Marker, VerdictCapture, capturing, classify_stage, evaluated_payload
from ._engine import Authorization, Ctx, Decision, DecisionStatus, Engine, ExecutionIndeterminate
from .banking_evidence import DEFAULT_MAX_REASONS, NoticePolicy, build_notice_policy, hydrate_notice
from .banking_ledger import BankingLedger
from .banking_models import NOTICE_TOOL, NoticeRequest, NoticeSnapshot, parse_notice_request
from .holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from .journal import DecisionJournal, canonical_json, digest

COMPONENT = "credit_adverse_action_gate"


class NoticeIndeterminate(ExecutionIndeterminate):
    """Raise from a sink when it cannot say whether the notice was issued. The notice then stays ``pending``."""


@dataclass(frozen=True)
class NoticeInstruction(Authorization):
    """What the sink receives: the notice request and the verified authorization (see :class:`Authorization`)."""

    request: NoticeRequest


@dataclass(frozen=True)
class NoticeResult:
    """A sink's report that it issued the notice. ``notice_ref`` is the sink's own reference."""

    notice_ref: str


@runtime_checkable
class AdverseActionSink(Protocol):
    """Issues an adverse-action notice. Called only after a verified ALLOW, or in a shadow-mode override.

    Raise to say nothing was issued (the reservation is released). Raise :class:`NoticeIndeterminate` when it is
    unknown whether the notice went out (the notice stays ``pending``).
    """

    def issue(self, instruction: NoticeInstruction) -> NoticeResult: ...


@dataclass(frozen=True)
class AdverseActionDecision(Decision):
    """The outcome of one :meth:`CreditAdverseActionGate.submit`."""


class CreditAdverseActionGate:
    """Gate one adverse-action notice at a time against a banking ledger. Thread-safe.

    ``reason_catalog`` (your principal-reason codes, at least one) and ``prohibited_attributes`` (your prohibited-basis
    and proxy names, possibly none) are required: there are no built-in defaults. ``max_reasons`` (default 4) is the
    most reasons one notice may state. ``shadow_mode`` must be given explicitly. ``block_store_arguments`` defaults to
    ``False`` because a notice carries applicant identifiers, so only argument names are kept.
    ``allow_trial_receipts`` (default ``False``) refuses a keyless-trial ALLOW as authority to issue.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: BankingLedger,
        sink: AdverseActionSink,
        reason_catalog: Collection[str],
        prohibited_attributes: Collection[str],
        max_reasons: int = DEFAULT_MAX_REASONS,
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
        if not isinstance(ledger, BankingLedger):
            raise TypeError("ledger must implement BankingLedger")
        if not isinstance(sink, AdverseActionSink):
            raise TypeError("sink must implement AdverseActionSink")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={"shadow_mode": shadow_mode, "allow_trial_receipts": allow_trial_receipts, "require_synced": require_synced},
        )
        self._policy: NoticePolicy = build_notice_policy(
            reason_catalog,
            prohibited_attributes,
            max_reasons=max_reasons,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._ledger = ledger
        self._sink = sink
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._capture = VerdictCapture(client)
        self._marker = Marker(NOTICE_TOOL)
        # The agent gets no block store: the engine records every hold and block, once.
        self._agent = capturing(BankingGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=BankingGateAgent.bundle_id,
            verb="issued",
            noun="notice sink",
            decision_cls=AdverseActionDecision,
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
    def submit(self, request: NoticeRequest | Mapping[str, Any]) -> AdverseActionDecision:
        """Decide one notice. Never raises for a policy outcome; every outcome is an :class:`AdverseActionDecision`."""
        started = time.perf_counter()
        try:
            parsed = parse_notice_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The notice request is invalid: {error}",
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
            reason="The banking ledger kept changing while the notice was evaluated; nothing was issued.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    # -- one attempt -------------------------------------------------------------------------
    def _ctx(self, request: NoticeRequest, snapshot: NoticeSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "digest": digest(canonical_json(request.arguments())),
                "application_digest": digest(request.application_id),
                "reason_count": len(request.reg_b_reason_codes),
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> AdverseActionDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, AdverseActionDecision)
        return decision

    def _attempt(self, request: NoticeRequest, started: float) -> AdverseActionDecision | None:
        """One snapshot-to-issue pass. ``None`` means the ledger moved and the caller should retry."""
        try:
            snapshot = self._ledger.notice_snapshot(request)
        except Exception:  # noqa: BLE001 - an unreadable ledger must stop the notice
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The banking ledger is unavailable; nothing was issued.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_notice(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(NOTICE_TOOL, request.arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(NOTICE_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(NOTICE_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(NOTICE_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: NoticeRequest,
        snapshot: NoticeSnapshot,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> AdverseActionDecision | None:
        """Reserve, journal, issue, finalize through the shared engine."""

        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_notice(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                shadow_override=shadow_override,
            )

        def issue(authorization: Authorization) -> str:
            result = self._sink.issue(NoticeInstruction(request=request, **authorization.as_kwargs()))
            if not isinstance(result, NoticeResult) or not isinstance(result.notice_ref, str) or not result.notice_ref.strip():
                raise NoticeIndeterminate("the sink returned no notice reference")
            return result.notice_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=NOTICE_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=issue,
            reserve=reserve,
            void=lambda: self._ledger.finalize_notice(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_notice(request.request_id, status="issued", notice_ref=reference),
        )
