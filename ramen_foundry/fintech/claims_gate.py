"""``ClaimsAdjudicationGate``: a claims gate that reads its facts from a claims ledger and settles only on a verified ALLOW.

The requesting agent supplies a compact :class:`~.claims_models.ClaimAdjudicationRequest`. The gate hydrates
the policy record, the unit-block schedule, the exact ``drawn_usd`` and ``remaining_aggregate_usd``, the
inspection and any endorsement from the :class:`~.claims_ledger.ClaimsLedger`, runs the unmodified 0.3.0
:class:`~ramen_foundry.templates.EligibilityGateAgent` with your :class:`~ramen_foundry.templates.ExclusionRuleSet`
(Stage 1 exact local checks, then Stage 2 the ``ramen__contractual_eligibility_invariance`` bundle with a
Schema V5 receipt), re-verifies the signed receipt itself, and only then reserves the claim, calls your
:class:`ClaimSettlementSink` and finalizes. No lock is held while the sink runs.

It fails closed when the policy, the unit-block schedule, the inspection or the inspection's findings are
missing from the ledger. ``shadow_mode`` follows ``RamenToolNode``: a verified BLOCK or an overridable Layer 1
hold is logged, recorded and journaled, and the sink still runs (flagged ``shadow_override``). Holds about the
ledger itself, an unavailable evaluation, an unverifiable receipt and a journal failure stay blocks.
``RAMEN_SHADOW_MODE`` is ignored: shadow mode is an explicit argument.

The shared release flow lives in :mod:`ramen_foundry.fintech._engine`. This module loads LangGraph. Import it
through ``ramen_foundry.fintech`` for lazy access.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from ramen_ai import RamenClient

from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.templates.eligibility import ELIGIBILITY_GATE_BUNDLE_ID, EligibilityGateAgent, ExclusionRuleSet

from ._dispatch import Marker, VerdictCapture, capturing, classify_stage, evaluated_payload
from ._engine import Authorization, Ctx, Decision, DecisionStatus, Engine, ExecutionIndeterminate
from ._money import decimal_text
from .claims_evidence import DEFAULT_FACTS_KEY, ClaimsHydrationPolicy, hydrate_claim
from .claims_ledger import ClaimsLedger
from .claims_models import CLAIM_TOOLS, ClaimAdjudicationRequest, ClaimsSnapshot, parse_claim_request
from .holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from .journal import DecisionJournal, canonical_json, digest

COMPONENT = "claims_adjudication_gate"


class SettlementIndeterminate(ExecutionIndeterminate):
    """Raise from a sink when it cannot say whether the claim was settled. The claim then stays ``pending``."""


@dataclass(frozen=True)
class SettleRequest(Authorization):
    """What the sink receives: the claim request and the verified authorization (see :class:`Authorization`)."""

    request: ClaimAdjudicationRequest


@dataclass(frozen=True)
class SettlementResult:
    """A sink's report that it settled the claim. ``settlement_ref`` is the sink's own reference."""

    settlement_ref: str


@runtime_checkable
class ClaimSettlementSink(Protocol):
    """Settles a claim. Called only after a verified ALLOW, or in a shadow-mode override.

    Raise to say nothing was settled (the draw and the inspection token are released). Raise
    :class:`SettlementIndeterminate` when it is unknown whether the claim was settled (the claim stays
    ``pending`` and keeps counting against the unit block).
    """

    def settle(self, instruction: SettleRequest) -> SettlementResult: ...


@dataclass(frozen=True)
class ClaimDecision(Decision):
    """The outcome of one :meth:`ClaimsAdjudicationGate.submit`."""


class ClaimsAdjudicationGate:
    """Gate one claim request at a time against a claims ledger. Thread-safe.

    ``exclusion_rules`` is your :class:`~ramen_foundry.templates.ExclusionRuleSet`; its rules read the policy
    ``attributes`` on record and the request's ``exclusion_facts``. ``shadow_mode`` must be given explicitly.
    ``block_store`` keeps each verified BLOCK (layer 2) and each local hold (layer 1) as a deduplicated
    candidate, and scrubbed arguments include the subject id unless ``block_store_arguments=False``.
    ``journal`` records every decision in a hash chain; one that cannot be written stops the claim before the
    sink runs. ``allow_trial_receipts`` (default ``False``) refuses a keyless-trial ALLOW as settlement
    authority.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: ClaimsLedger,
        sink: ClaimSettlementSink,
        exclusion_rules: ExclusionRuleSet,
        facts_key: str = DEFAULT_FACTS_KEY,
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = True,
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
        if not isinstance(ledger, ClaimsLedger):
            raise TypeError("ledger must implement ClaimsLedger")
        if not isinstance(sink, ClaimSettlementSink):
            raise TypeError("sink must implement ClaimSettlementSink")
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
        self._ledger = ledger
        self._sink = sink
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._policy = ClaimsHydrationPolicy(facts_key=facts_key, max_ledger_age=max_ledger_age, require_synced=require_synced)
        self._capture = VerdictCapture(client)
        self._marker = Marker(*CLAIM_TOOLS)
        # The agent gets no block store: the engine records every hold and block, once.
        self._agent = capturing(EligibilityGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            exclusion_rules=exclusion_rules,
            facts_key=facts_key,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=ELIGIBILITY_GATE_BUNDLE_ID,
            verb="settled",
            noun="settlement sink",
            decision_cls=ClaimDecision,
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
    def submit(self, request: ClaimAdjudicationRequest | Mapping[str, Any]) -> ClaimDecision:
        """Decide one claim. Never raises for a policy outcome; every outcome is a :class:`ClaimDecision`."""
        started = time.perf_counter()
        try:
            parsed = parse_claim_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The claim request is invalid: {error}",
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
            reason="The claims ledger kept changing while the claim was evaluated; nothing was settled.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    # -- one attempt -------------------------------------------------------------------------
    def _ctx(self, request: ClaimAdjudicationRequest, snapshot: ClaimsSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            None,
            subject={
                "digest": digest(canonical_json(request.arguments())),
                "tool": request.tool,
                "approved_amount_usd": decimal_text(request.approved_amount_usd),
                "policy_id": request.policy_id,
                "unit_block_id": request.unit_block_id,
                "subject_digest": digest(request.subject_id),
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> ClaimDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, ClaimDecision)
        return decision

    def _attempt(self, request: ClaimAdjudicationRequest, started: float) -> ClaimDecision | None:
        """One snapshot-to-settlement pass. ``None`` means the ledger moved and the caller should retry."""
        try:
            snapshot = self._ledger.snapshot(request)
        except Exception:  # noqa: BLE001 - an unreadable ledger must stop the claim
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The claims ledger is unavailable; nothing was settled.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_claim(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(request.tool, request.arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        arguments = hydrated.arguments
        assert arguments is not None
        payload = evaluated_payload(request.tool, arguments)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(request.tool, arguments, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(request.tool, arguments, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: ClaimAdjudicationRequest,
        snapshot: ClaimsSnapshot,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> ClaimDecision | None:
        """Reserve, journal, settle, finalize through the shared engine."""
        inspection = snapshot.inspection
        token = inspection.token if inspection is not None and inspection.consumed_by is None else None

        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_token=token,
                shadow_override=shadow_override,
            )

        def settle(authorization: Authorization) -> str:
            result = self._sink.settle(SettleRequest(request=request, **authorization.as_kwargs()))
            if not isinstance(result, SettlementResult) or not isinstance(result.settlement_ref, str) or not result.settlement_ref.strip():
                raise SettlementIndeterminate("the sink returned no settlement reference")
            return result.settlement_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=request.tool,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=settle,
            reserve=reserve,
            void=lambda: self._ledger.finalize(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize(request.request_id, status="paid", settlement_ref=reference),
        )
