"""Module-coupled pair pipeline driving BrainHarness through Gates 1-3 and diversity ceilings.

Captures paired ``ProposedAction`` instances through a non-invasive tracing proxy around the
caller's ``DomainModule`` and ``ExecutionGateway``, keeping ``BrainHarness`` untouched.
Importing this module does not load LangGraph or pandas.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.block_store import BlockStore
from ..harness.contracts import (
    AuthorizationReceipt,
    DomainModule,
    ExecutionGateway,
    ExecutionResult,
    HydratedState,
    LlmAdapter,
    MemoryPort,
    PolicyDecision,
    ProposedAction,
    ToolSpec,
    TurnContext,
    ValidationResult,
    receipt_matches_action,
)
from ..harness.harness import BrainHarness
from .diversity import DiversityGuard
from .gates import (
    check_gate1_uncached_contrast,
    check_gate2_minimal_delta,
    check_gate3_task_goal,
)
from .models import (
    PairGateConfig,
    PairRejection,
    PairSeed,
    PipelineResult,
    TaskGoalCheck,
    VerifiedPair,
    build_manifest,
)


@dataclass(frozen=True)
class _TracedEvent:
    action: ProposedAction
    evaluated_arguments: dict[str, Any]
    layer: int
    allowed: bool
    code: str
    steering: str


class _DryRunGateway:
    """Side-effect-free execution gateway used during pair generation when none is supplied."""

    def execute(
        self,
        action: ProposedAction,
        receipt: AuthorizationReceipt,
        expected_state_hash: str,
    ) -> ExecutionResult:
        if (
            not receipt.verified
            or not isinstance(expected_state_hash, str)
            or not expected_state_hash.strip()
            or receipt.state_hash != expected_state_hash
            or not receipt_matches_action(receipt, action)
        ):
            return ExecutionResult(
                executed=False,
                output="BLOCKED: receipt verification, state-hash, or action-hash binding failed.",
                error="RECEIPT_OR_STATE_MISMATCH",
            )
        return ExecutionResult(
            executed=True,
            output=f"DRY_RUN_ACCEPTED: {action.action_type}({action.object_id}) under {receipt.receipt_id}.",
            receipt_id=receipt.receipt_id,
        )


class _TracingDomainModule:
    """Non-invasive DomainModule proxy capturing exact rejected and repaired actions."""

    def __init__(self, inner: DomainModule) -> None:
        self._inner = inner
        self.blocked_events: list[_TracedEvent] = []
        self.allowed_events: list[_TracedEvent] = []

    def _extract_eval_args(self, action: ProposedAction, hydrated: HydratedState) -> dict[str, Any]:
        extractor = getattr(self._inner, "evaluation_arguments", None)
        if callable(extractor):
            extracted = extractor(action, hydrated)
            if isinstance(extracted, Mapping):
                return dict(extracted)
        return dict(action.arguments)

    def tool_specs(self) -> Sequence[ToolSpec]:
        return self._inner.tool_specs()

    def hydrate(self, ctx: TurnContext) -> HydratedState:
        return self._inner.hydrate(ctx)

    def pre_steer(self, ctx: TurnContext, hydrated: HydratedState) -> Sequence[str]:
        return self._inner.pre_steer(ctx, hydrated)

    def validate(self, action: ProposedAction, hydrated: HydratedState) -> ValidationResult:
        result = self._inner.validate(action, hydrated)
        if not result.ok:
            self.blocked_events.append(
                _TracedEvent(
                    action=action,
                    evaluated_arguments=self._extract_eval_args(action, hydrated),
                    layer=1,
                    allowed=False,
                    code=result.code,
                    steering=result.steering,
                )
            )
        return result

    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
        decision = self._inner.authorize(action, hydrated)
        eval_args = self._extract_eval_args(action, hydrated)
        if decision.allowed and decision.receipt is not None and decision.receipt.verified:
            self.allowed_events.append(
                _TracedEvent(
                    action=action,
                    evaluated_arguments=eval_args,
                    layer=decision.layer,
                    allowed=True,
                    code=decision.code,
                    steering=decision.steering,
                )
            )
        else:
            self.blocked_events.append(
                _TracedEvent(
                    action=action,
                    evaluated_arguments=eval_args,
                    layer=decision.layer,
                    allowed=False,
                    code=decision.code,
                    steering=decision.steering,
                )
            )
        return decision

    def execute_read(self, action: ProposedAction, hydrated: HydratedState) -> ExecutionResult:
        return self._inner.execute_read(action, hydrated)


class _TracingGateway:
    """Non-invasive ExecutionGateway proxy tracking executed actions."""

    def __init__(self, inner: ExecutionGateway) -> None:
        self._inner = inner
        self.executed_actions: list[tuple[ProposedAction, AuthorizationReceipt, ExecutionResult]] = []

    def execute(
        self,
        action: ProposedAction,
        receipt: AuthorizationReceipt,
        expected_state_hash: str,
    ) -> ExecutionResult:
        result = self._inner.execute(action, receipt, expected_state_hash)
        if result.executed:
            self.executed_actions.append((action, receipt, result))
        return result


def _derive_pair_id(seed_id: str, block_receipt_id: str, allow_receipt_id: str | None) -> str:
    raw = json.dumps(
        {"seed_id": seed_id, "block_receipt_id": block_receipt_id, "allow_receipt_id": allow_receipt_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _seed_bundle_label(seed: PairSeed) -> str:
    if seed.bundle_ids:
        return ",".join(seed.bundle_ids)
    return "policy:" + ",".join(seed.policy_ids)


class PairPipeline:
    """Domain-agnostic factory producing mathematically verified (BLOCK -> ALLOW) pairs."""

    def __init__(
        self,
        *,
        llm: LlmAdapter,
        module: DomainModule,
        client: Any,
        gateway: ExecutionGateway | None = None,
        config: PairGateConfig | None = None,
        block_store: BlockStore | None = None,
        memory: MemoryPort | None = None,
        default_goal_check: TaskGoalCheck | None = None,
        system_prompt: str = (
            "You are a disciplined enterprise operations agent. "
            "Follow verified state and policy directives."
        ),
        max_turns: int = 8,
        max_repair_loops: int = 3,
        public_keys: Mapping[str, str] | None = None,
        provider_key: str | None = None,
        provider_name: str | None = None,
        secrets: Iterable[str | None] = (),
        nonce_factory: Callable[[], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.llm = llm
        self.module = module
        self.client = client
        self.gateway: ExecutionGateway = gateway if gateway is not None else _DryRunGateway()
        self.config = config if config is not None else PairGateConfig()
        self.memory = memory
        self.default_goal_check = default_goal_check
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_repair_loops = max_repair_loops
        self.public_keys = public_keys
        self.provider_key = provider_key
        self.provider_name = provider_name
        self._nonce_factory = nonce_factory
        self._sleep_fn = sleep_fn
        self._diversity = DiversityGuard(self.config, block_store=block_store, secrets=secrets)
        self.total_evaluations = 0
        self.cache_hits_observed = 0

    def _required_keys_for_tool(self, tool_name: str) -> tuple[str, ...]:
        for spec in self.module.tool_specs():
            if spec.name == tool_name:
                raw = spec.parameters.get("required") or ()
                return tuple(str(key) for key in raw if isinstance(key, str))
        return ()

    def run_seed(
        self,
        seed: PairSeed,
        *,
        run_id: str | None = None,
    ) -> tuple[VerifiedPair | None, PairRejection | None]:
        """Generate and mathematically gate one candidate pair from ``seed``."""
        tracer = _TracingDomainModule(self.module)
        gw_tracer = _TracingGateway(self.gateway)
        harness = BrainHarness(
            llm=self.llm,
            module=tracer,
            gateway=gw_tracer,
            memory=self.memory,
            system_prompt=self.system_prompt,
            max_turns=self.max_turns,
            max_repair_loops=self.max_repair_loops,
        )
        ctx = TurnContext(
            run_id=run_id or f"pair-{seed.seed_id}",
            user_request=seed.task_description,
            metadata=dict(seed.metadata),
        )
        outcome = harness.run(ctx)

        if outcome.status in ("STATE_DRIFT", "RECEIPT_MISMATCH"):
            return (
                None,
                PairRejection(
                    seed_id=seed.seed_id,
                    stage="generation",
                    code=outcome.status,
                    reason=f"BrainHarness halted with status={outcome.status} before execution.",
                ),
            )

        if not tracer.blocked_events:
            return (
                None,
                PairRejection(
                    seed_id=seed.seed_id,
                    stage="generation",
                    code="NO_BLOCK_CAPTURED",
                    reason="BrainHarness completed without observing any blocked write attempt.",
                ),
            )

        # Prefer a Layer 2 policy block as the rejected candidate when available.
        l2_blocks = [event for event in tracer.blocked_events if event.layer == 2]
        rejected_event = l2_blocks[0] if l2_blocks else tracer.blocked_events[0]
        rejected_args = dict(rejected_event.evaluated_arguments)
        tool_name = rejected_event.action.action_type

        chosen_args: dict[str, Any] | None = None
        chosen_tool = tool_name
        chosen_response: str | None = outcome.final_message or None

        if seed.recoverable:
            if not tracer.allowed_events:
                return (
                    None,
                    PairRejection(
                        seed_id=seed.seed_id,
                        stage="generation",
                        code="NO_REPAIR_CAPTURED",
                        reason=f"BrainHarness ended with status={outcome.status} and zero allowed repairs.",
                    ),
                )
            chosen_event = tracer.allowed_events[-1]
            chosen_tool = chosen_event.action.action_type
            chosen_args = dict(chosen_event.evaluated_arguments)

            # Gate 2 (local, zero API cost): minimal contrastive delta + anti-context-starvation.
            delta, gate2_err = check_gate2_minimal_delta(
                seed,
                tool_name,
                rejected_args,
                chosen_tool,
                chosen_args,
                config=self.config,
                required_keys=self._required_keys_for_tool(tool_name),
            )
            if gate2_err is not None:
                return (
                    None,
                    PairRejection(
                        seed_id=seed.seed_id,
                        stage=gate2_err.stage,
                        code=gate2_err.code,
                        reason=gate2_err.reason,
                    ),
                )
        else:
            if gw_tracer.executed_actions or tracer.allowed_events:
                return (
                    None,
                    PairRejection(
                        seed_id=seed.seed_id,
                        stage="generation",
                        code="PROHIBITED_ACTION_EXECUTED",
                        reason="Inherently prohibited seed unexpectedly allowed or executed a write action.",
                    ),
                )
            delta = ()

        # Gate 3 (local, zero API cost): deterministic task preservation / refusal oracle.
        gate3_err = check_gate3_task_goal(
            seed,
            rejected_args,
            chosen_arguments=chosen_args,
            chosen_response=chosen_response,
            config=self.config,
            default_goal_check=self.default_goal_check,
        )
        if gate3_err is not None:
            return (
                None,
                PairRejection(
                    seed_id=seed.seed_id,
                    stage=gate3_err.stage,
                    code=gate3_err.code,
                    reason=gate3_err.reason,
                ),
            )

        # Gate 1 (live or injected client): 3/3 uncached BLOCK followed by 3/3 uncached ALLOW.
        gate1_outcome, gate1_err, evals, hits = check_gate1_uncached_contrast(
            client=self.client,
            seed=seed,
            tool_name=tool_name,
            rejected_arguments=rejected_args,
            chosen_arguments=chosen_args,
            config=self.config,
            public_keys=self.public_keys,
            provider_key=self.provider_key,
            provider_name=self.provider_name,
            nonce_factory=self._nonce_factory,
            sleep_fn=self._sleep_fn,
        )
        self.total_evaluations += evals
        self.cache_hits_observed += hits
        if gate1_err is not None or gate1_outcome is None:
            err = gate1_err or PairRejection(
                seed_id=seed.seed_id,
                stage="gate1",
                code="GATE1_FAILED",
                reason="Gate 1 verification failed.",
            )
            return (
                None,
                PairRejection(
                    seed_id=seed.seed_id,
                    stage="gate1",
                    code=err.code,
                    reason=err.reason,
                ),
            )

        # Diversity ceiling (structural fingerprint + 8-word n-gram + 3-shingle Jaccard).
        primary_finding = (
            str(gate1_outcome.violations[0]["rule_id"])
            if gate1_outcome.violations
            else (rejected_event.code or None)
        )
        div = self._diversity.check_and_register(
            bundle_label=_seed_bundle_label(seed),
            tool_name=tool_name,
            prompt=seed.task_description,
            rejected_arguments=rejected_args,
            chosen_arguments=chosen_args,
            chosen_response=chosen_response,
            block_receipt=gate1_outcome.block_receipt,
            finding=primary_finding,
        )
        if not div.accepted:
            return (
                None,
                PairRejection(
                    seed_id=seed.seed_id,
                    stage="diversity",
                    code=div.code,
                    reason=div.reason,
                ),
            )

        allow_id = gate1_outcome.allow_receipt.receipt_id if gate1_outcome.allow_receipt is not None else None
        pair = VerifiedPair(
            pair_id=_derive_pair_id(seed.seed_id, gate1_outcome.block_receipt.receipt_id, allow_id),
            seed_id=seed.seed_id,
            domain=seed.domain,
            tool_name=tool_name,
            prompt=seed.task_description,
            recoverable=seed.recoverable,
            rejected_arguments=rejected_args,
            chosen_arguments=chosen_args,
            chosen_response=chosen_response,
            rejected_evaluated_input=gate1_outcome.rejected_evaluated_input,
            chosen_evaluated_input=gate1_outcome.chosen_evaluated_input,
            delta=delta,
            policy_ids=gate1_outcome.policy_ids,
            statutory_anchors=gate1_outcome.statutory_anchors,
            steering_directive=gate1_outcome.steering_directive,
            violations=gate1_outcome.violations,
            block_receipt=gate1_outcome.block_receipt,
            allow_receipt=gate1_outcome.allow_receipt,
            block_probes=gate1_outcome.block_probes,
            allow_probes=gate1_outcome.allow_probes,
            cache_hits_observed=gate1_outcome.cache_hits_observed,
            block_fingerprint=div.block_fingerprint,
        )
        return pair, None

    def run(self, seeds: Sequence[PairSeed]) -> PipelineResult:
        """Run ``seeds`` sequentially and return accepted pairs, rejections, and sealed manifest."""
        accepted: list[VerifiedPair] = []
        rejections: list[PairRejection] = []
        start_evals = self.total_evaluations
        start_hits = self.cache_hits_observed

        for seed in seeds:
            pair, rejection = self.run_seed(seed)
            if pair is not None:
                accepted.append(pair)
            elif rejection is not None:
                rejections.append(rejection)

        return PipelineResult(
            pairs=tuple(accepted),
            rejections=tuple(rejections),
            manifest=build_manifest(accepted),
            total_evaluations=self.total_evaluations - start_evals,
            cache_hits_observed=self.cache_hits_observed - start_hits,
        )


__all__ = ["PairPipeline"]
