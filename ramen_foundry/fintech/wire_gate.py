"""``WireExecutionGate``: a wire gate that reads its facts from a banking ledger and executes only on a verified ALLOW.

The requesting agent supplies a compact :class:`~.banking_models.WireRequest`. The gate hydrates the beneficiary
master record (name, routing number, account number, cooling-off), the corridor limits, the rolling wire history
and the callback record from the :class:`~.banking_ledger.BankingLedger`. Layer 1 compares exact decimals and
ledger facts: an unknown beneficiary or corridor, an account that does not match the master record, an active
cooling-off period, a wire over the per-wire limit or the rolling daily limit, and a missing, unknown, replayed,
expired, unverified or mismatched dual-control callback. Only a request that clears Layer 1 reaches Layer 2, the
``ramen__fintech_banking_invariance`` bundle, whose Schema V5 receipt the gate verifies itself. Then it reserves
the wire, calls your :class:`WireExecutor` and finalizes. No lock is held while the executor runs.

``shadow_mode`` follows ``RamenToolNode``: a verified BLOCK or an overridable Layer 1 hold is logged, recorded and
journaled, and the executor still runs (flagged ``shadow_override``). Holds about the ledger itself, an unavailable
evaluation, an unverifiable receipt and a journal failure stay blocks. ``RAMEN_SHADOW_MODE`` is ignored: shadow
mode is an explicit argument.

The journal holds digests of the beneficiary and the account, never a credential or a signature. A callback
token, a sanction token and a co-signer signature are redacted by name from the block store.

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
from ramen_foundry.core.scrub import REDACTED

from ._banking_agent import BankingGateAgent, check_gate_options
from ._dispatch import Marker, VerdictCapture, capturing, classify_stage, evaluated_payload
from ._engine import Authorization, Ctx, Decision, DecisionStatus, Engine, ExecutionIndeterminate
from ._money import decimal_text
from .banking_evidence import WireHydrated, WireHydrationPolicy, hydrate_wire, normalize_co_signer_public_keys
from .banking_ledger import BankingLedger
from .banking_models import WIRE_TOOL, BeneficiaryRecord, WireRequest, WireSnapshot, parse_wire_request
from .holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from .journal import DecisionJournal, canonical_json, digest

COMPONENT = "wire_execution_gate"


def _redact_co_signer_key(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with any non-null ``co_signer_public_key`` replaced by ``REDACTED``."""
    copy = dict(arguments)
    if copy.get("co_signer_public_key") is not None:
        copy["co_signer_public_key"] = REDACTED
    return copy


class WireIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when it cannot say whether the wire was sent. The wire then stays ``pending``."""


@dataclass(frozen=True)
class WireInstruction(Authorization):
    """What the executor receives: the request, the beneficiary master record and the verified authorization."""

    request: WireRequest
    beneficiary: BeneficiaryRecord


@dataclass(frozen=True)
class WireResult:
    """An executor's report that it sent the wire. ``execution_ref`` is the executor's own reference."""

    execution_ref: str


@runtime_checkable
class WireExecutor(Protocol):
    """Sends a wire. Called only after a verified ALLOW, or in a shadow-mode override.

    Raise to say nothing was sent (the reservation and the callback token are released). Raise
    :class:`WireIndeterminate` when it is unknown whether money moved (the wire stays ``pending`` and keeps
    counting against the corridor).
    """

    def execute(self, instruction: WireInstruction) -> WireResult: ...


@dataclass(frozen=True)
class WireDecision(Decision):
    """The outcome of one :meth:`WireExecutionGate.submit`."""


class WireExecutionGate:
    """Gate one wire request at a time against a banking ledger. Thread-safe.

    ``shadow_mode`` must be given explicitly. ``velocity_window_hours`` (default 24) is the rolling window of the
    corridor's daily limit. ``block_store`` keeps each verified BLOCK (layer 2) and each local hold (layer 1) as a
    deduplicated candidate; ``block_store_arguments`` defaults to ``False`` here because a wire carries account and
    beneficiary identifiers, so only argument names are kept. ``journal`` records every decision in a hash chain; one
    that cannot be written stops the wire before the executor runs. ``allow_trial_receipts`` (default ``False``)
    refuses a keyless-trial ALLOW as authority to send.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: BankingLedger,
        executor: WireExecutor,
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = False,
        journal: DecisionJournal | None = None,
        velocity_window_hours: float = 24.0,
        max_ledger_age: timedelta | None = None,
        require_synced: bool = True,
        co_signer_public_keys: Collection[str] | None = None,
        require_co_signer_at_dual_control: bool = False,
        allow_trial_receipts: bool = False,
        max_stale_retries: int = 1,
        provider_key: str | None = None,
        provider_name: str | None = None,
        public_keys: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, BankingLedger):
            raise TypeError("ledger must implement BankingLedger")
        if not isinstance(executor, WireExecutor):
            raise TypeError("executor must implement WireExecutor")
        check_gate_options(
            journal=journal,
            max_stale_retries=max_stale_retries,
            flags={
                "shadow_mode": shadow_mode,
                "allow_trial_receipts": allow_trial_receipts,
                "require_synced": require_synced,
                "require_co_signer_at_dual_control": require_co_signer_at_dual_control,
            },
        )
        allowed_co_signers = normalize_co_signer_public_keys(co_signer_public_keys)
        if isinstance(velocity_window_hours, bool) or not isinstance(velocity_window_hours, (int, float)) or velocity_window_hours <= 0:
            raise ValueError("velocity_window_hours must be a positive number of hours")
        self._ledger = ledger
        self._executor = executor
        self._window = float(velocity_window_hours)
        self._retries = max_stale_retries
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._policy = WireHydrationPolicy(
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
            co_signer_public_keys=allowed_co_signers,
            require_co_signer_at_dual_control=require_co_signer_at_dual_control,
        )
        self._capture = VerdictCapture(client)
        self._marker = Marker(WIRE_TOOL)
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
            verb="sent",
            noun="wire executor",
            decision_cls=WireDecision,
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
    def submit(self, request: WireRequest | Mapping[str, Any]) -> WireDecision:
        """Decide one wire. Never raises for a policy outcome; every outcome is a :class:`WireDecision`."""
        started = time.perf_counter()
        try:
            parsed = parse_wire_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The wire request is invalid: {error}",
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
            reason="The banking ledger kept changing while the wire was evaluated; nothing was sent.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    # -- one attempt -------------------------------------------------------------------------
    def _ctx(self, request: WireRequest, snapshot: WireSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "digest": digest(canonical_json(request.journal_view())),
                "amount_usd": decimal_text(request.amount_usd),
                "beneficiary_digest": digest(request.beneficiary_id),
                "account_digest": digest(request.account_id),
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> WireDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, WireDecision)
        return decision

    def _attempt(self, request: WireRequest, started: float) -> WireDecision | None:
        """One snapshot-to-execution pass. ``None`` means the ledger moved and the caller should retry."""
        try:
            snapshot = self._ledger.wire_snapshot(request, window_hours=self._window)
        except Exception:  # noqa: BLE001 - an unreadable ledger must stop the wire
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The banking ledger is unavailable; nothing was sent.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_wire(request, snapshot, self._policy, self._clock())
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(WIRE_TOOL, _redact_co_signer_key(request.arguments()), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(WIRE_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(WIRE_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        scrubbed_evidence = _redact_co_signer_key(evidence)
        self._engine.record_stage(WIRE_TOOL, scrubbed_evidence, evaluated_payload(WIRE_TOOL, scrubbed_evidence), stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: WireRequest,
        snapshot: WireSnapshot,
        hydrated: WireHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> WireDecision | None:
        """Reserve, journal, send, finalize through the shared engine."""
        beneficiary = snapshot.beneficiary
        assert beneficiary is not None  # an unknown beneficiary is a final hold and is never released

        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_wire(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_token=hydrated.consume_token,
                shadow_override=shadow_override,
            )

        def send(authorization: Authorization) -> str:
            result = self._executor.execute(WireInstruction(request=request, beneficiary=beneficiary, **authorization.as_kwargs()))
            if not isinstance(result, WireResult) or not isinstance(result.execution_ref, str) or not result.execution_ref.strip():
                raise WireIndeterminate("the executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=WIRE_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=send,
            reserve=reserve,
            void=lambda: self._ledger.finalize_wire(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_wire(request.request_id, status="paid", execution_ref=reference),
        )
