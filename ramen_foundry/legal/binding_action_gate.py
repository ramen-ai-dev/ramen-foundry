"""``BindingLegalActionGate``: client authority, admitted-counsel supervision, delegation matrix & E-SIGN gate.

Pre-execution legal-operations control targeting ``execute_binding_legal_action`` under
``ramen__legal_workflow_invariance`` (Policy #3 ``c347921d…``). Layer 1 verifies separate single-use Ed25519
``counsel_public_keys`` and ``client_public_keys`` keyrings bound to exact commitment terms (so a client key
can never satisfy a supervising-counsel attestation and vice versa), checks exact ``Decimal`` GC contract
delegation-matrix caps and redline prohibitions, enforces 15 U.S.C. 7001 E-SIGN attribution/retention, and
preserves ``non_binding_draft_for_counsel_review``, disclaimed ``general_legal_information_non_advisory``,
and ``clerical_scheduling`` carve-outs before Layer 2 evaluation and two-phase ``reserve -> execute -> finalize``.

``block_store_arguments`` defaults to ``False`` and only SHA-256 digests for client/matter/counterparty IDs
enter SQLite or the journal. This module loads LangGraph; import through ``ramen_foundry.legal`` for lazy
PEP 562 access.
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
from ramen_foundry.core._money import decimal_text
from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.block_store import BlockStore
from ramen_foundry.core.evidence import Ed25519TokenVerifier
from ramen_foundry.core.holds import INVALID_REQUEST, LEDGER_UNAVAILABLE
from ramen_foundry.core.journal import DecisionJournal, canonical_json, digest

from ._agent import LegalGateAgent
from .evidence import (
    BindingActionHydrated,
    BindingActionPolicy,
    extract_legal_token_metadata,
    hydrate_binding_action,
)
from .ledger import LegalLedger
from .models import (
    BINDING_ACTION_TOOL,
    BindingActionRequest,
    BindingActionSnapshot,
    ClientSignatoryRecord,
    CounselRecord,
    parse_binding_action_request,
)
from .privilege_detector import redact_privilege_text

COMPONENT = "binding_legal_action_gate"


class BindingActionIndeterminate(ExecutionIndeterminate):
    """Raise from an executor when legal-action execution status is uncertain. The ledger row stays ``pending``."""


@dataclass(frozen=True)
class BindingActionInstruction(Authorization):
    """What the executor receives alongside a verified ALLOW (or explicit shadow override)."""

    request: BindingActionRequest
    matter_digest: str
    client_digest: str
    counterparty_digest: str
    commitment_hash: str
    counsel: CounselRecord | None
    client_signatory: ClientSignatoryRecord | None


@dataclass(frozen=True)
class BindingActionResult:
    """Executor confirmation that the legal action was executed."""

    execution_ref: str


@runtime_checkable
class BindingActionExecutor(Protocol):
    """Executes a binding legal action only after a verified ALLOW (or shadow override)."""

    def execute(self, instruction: BindingActionInstruction) -> BindingActionResult: ...


@dataclass(frozen=True)
class BindingActionDecision(Decision):
    """Outcome of one :meth:`BindingLegalActionGate.submit` call."""

    @property
    def routed_to_counsel_and_client(self) -> bool:
        """True when a fail-closed hold or block routes the commitment to counsel and client approval."""
        return self.status in ("BLOCKED_LOCAL", "BLOCKED_LIVE", "BLOCKED_UNVERIFIED", "UNAVAILABLE")


class BindingLegalActionGate:
    """Stateful client-authority, admitted-counsel, GC delegation-matrix & E-SIGN gate. Thread-safe.

    Maintains strictly separate ``counsel_public_keys`` and ``client_public_keys`` Ed25519 keyrings so a
    client signing key can never satisfy a supervising-counsel attestation (and vice versa).
    Defaults to ``block_store_arguments=False``, ``shadow_mode=False``, and ``allow_trial_receipts=False``.
    """

    def __init__(
        self,
        *,
        client: RamenClient,
        ledger: LegalLedger,
        executor: BindingActionExecutor,
        counsel_public_keys: Mapping[str, str] | None = None,
        client_public_keys: Mapping[str, str] | None = None,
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
        if not isinstance(executor, BindingActionExecutor):
            raise TypeError("executor must implement BindingActionExecutor")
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
        self._client_verifier: Ed25519TokenVerifier | None = (
            Ed25519TokenVerifier(
                client_public_keys,
                require_expiry=require_token_expiry,
                clock=lambda: self._clock().timestamp(),
            )
            if client_public_keys
            else None
        )
        self._policy = BindingActionPolicy(
            known_confidential_terms=terms,
            max_ledger_age=max_ledger_age,
            require_synced=require_synced,
        )
        self._capture = VerdictCapture(client)
        self._marker = Marker(BINDING_ACTION_TOOL)
        self._agent = capturing(LegalGateAgent)(
            client=self._capture,
            tools=self._marker.tools,
            provider_key=provider_key,
            provider_name=provider_name,
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=LegalGateAgent.bundle_id,
            verb="executed",
            noun="binding action executor",
            decision_cls=BindingActionDecision,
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

    def submit(self, request: BindingActionRequest | Mapping[str, Any]) -> BindingActionDecision:
        """Evaluate and optionally execute one binding legal action. Never raises for policy outcomes."""
        started = time.perf_counter()
        try:
            parsed = parse_binding_action_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The binding legal-action request is invalid: {error}",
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
            reason="The legal ledger changed while the binding legal action was evaluated; nothing was executed.",
            layer=None,
            findings=("STALE_LEDGER",),
        )

    def _ctx(self, request: BindingActionRequest, snapshot: BindingActionSnapshot | None) -> Ctx:
        return Ctx(
            request.request_id,
            request.requested_by,
            subject={
                "request_digest": digest(canonical_json(request.redacted_arguments())),
                "matter_digest": digest(normalize_key(request.matter_id)),
                "client_digest": digest(normalize_key(request.client_id)),
                "counterparty_digest": digest(normalize_key(request.counterparty_or_tribunal)),
                "action_type": request.action_type,
                "jurisdiction": request.jurisdiction,
                "commitment_amount_usd": (
                    decimal_text(request.commitment_amount_usd) if request.commitment_amount_usd is not None else None
                ),
            },
            extra={
                "ledger_id": getattr(self._ledger, "ledger_id", None),
                "ledger_revision": snapshot.revision if snapshot else None,
            },
        )

    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> BindingActionDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, BindingActionDecision)
        return decision

    def _attempt(self, request: BindingActionRequest, started: float) -> BindingActionDecision | None:
        _c_kid, counsel_jti, counsel_id = extract_legal_token_metadata(
            request.counsel_attestation_token, actor_claim="counsel_id"
        )
        _cl_kid, client_jti, signatory_id = extract_legal_token_metadata(
            request.client_authority_token, actor_claim="signatory_id"
        )
        try:
            snapshot = self._ledger.binding_action_snapshot(
                request,
                counsel_token_jti=counsel_jti,
                counsel_id=counsel_id,
                client_token_jti=client_jti,
                signatory_id=signatory_id,
            )
        except Exception:  # noqa: BLE001 - fail closed when ledger is unreadable
            return self._finish(
                started,
                "UNAVAILABLE",
                self._ctx(request, None),
                reason="The legal ledger is unavailable; routed to counsel and client approval.",
                layer=None,
                findings=(LEDGER_UNAVAILABLE,),
            )
        ctx = self._ctx(request, snapshot)
        hydrated = hydrate_binding_action(
            request,
            snapshot,
            self._policy,
            self._clock(),
            counsel_verifier=self._counsel_verifier,
            client_verifier=self._client_verifier,
        )
        if hydrated.hold is not None:
            hold = hydrated.hold
            self._engine.record_hold(BINDING_ACTION_TOOL, request.redacted_arguments(), hold.code, hold.detail)
            if self._engine.shadow and hold.overridable:
                return self._release(request, snapshot, hydrated, ctx, None, started, (hold.code,), hold.detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=hold.detail, layer=1, findings=(hold.code,))
        evidence = hydrated.evidence
        assert evidence is not None
        payload = evaluated_payload(BINDING_ACTION_TOOL, evidence)
        self._capture.begin()
        self._marker.begin()
        self._agent.begin()
        command = self._agent.execute(BINDING_ACTION_TOOL, evidence, tool_call_id=request.request_id)
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=self._agent.captured_reason,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        self._engine.record_stage(BINDING_ACTION_TOOL, evidence, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(request, snapshot, hydrated, ctx, stage, started, overridden, why),
        )
        return decision  # type: ignore[return-value]

    def _release(
        self,
        request: BindingActionRequest,
        snapshot: BindingActionSnapshot,
        hydrated: BindingActionHydrated,
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> BindingActionDecision | None:
        def reserve(shadow_override: bool) -> None:
            self._ledger.reserve_binding_action(
                request,
                snapshot,
                receipt_id=stage.receipt_id if stage else None,
                payload_hash=stage.payload_hash if stage else None,
                consume_counsel_jti=hydrated.consume_counsel_jti,
                consume_client_jti=hydrated.consume_client_jti,
                shadow_override=shadow_override,
            )

        def execute(authorization: Authorization) -> str:
            result = self._executor.execute(
                BindingActionInstruction(
                    request=request,
                    matter_digest=hydrated.matter_digest,
                    client_digest=hydrated.client_digest,
                    counterparty_digest=hydrated.counterparty_digest,
                    commitment_hash=hydrated.commitment_hash,
                    counsel=snapshot.counsel,
                    client_signatory=snapshot.client_signatory,
                    **authorization.as_kwargs(),
                )
            )
            if (
                not isinstance(result, BindingActionResult)
                or not isinstance(result.execution_ref, str)
                or not result.execution_ref.strip()
            ):
                raise BindingActionIndeterminate("the binding action executor returned no execution reference")
            return result.execution_ref

        return self._engine.release(  # type: ignore[return-value]
            started,
            ctx,
            tool_name=BINDING_ACTION_TOOL,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
            reserve=reserve,
            void=lambda: self._ledger.finalize_binding_action(request.request_id, status="void"),
            finalize=lambda reference: self._ledger.finalize_binding_action(
                request.request_id, status="executed", execution_ref=reference
            ),
        )
