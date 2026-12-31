"""Synchronous, framework-independent BrainHarness implementing all 6 core mechanics.

Importing this module does not load LangGraph.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from ..core.scrub import REDACTED, scrub
from ..security.secret_scanner import redact_secrets
from .checkpoint import SqliteCheckpointStore
from .contracts import (
    DomainModule,
    ExecutionGateway,
    ExecutionResult,
    HarnessOutcome,
    HydratedState,
    LlmAdapter,
    MemoryPort,
    PolicyDecision,
    ProposedAction,
    SteeringContext,
    ToolSpec,
    TurnContext,
    receipt_matches_action,
)

_PII_RE = re.compile(
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b|\b\d{8,16}\b)"
)


def _scrub_summary(text: str, limit: int = 180) -> str:
    return " ".join(_PII_RE.sub(REDACTED, redact_secrets(scrub(text))).split())[:limit]


def _validate_schema(action: ProposedAction, spec: ToolSpec | None) -> str | None:
    if spec is None:
        return f"Tool '{action.action_type}' is not allowed in the current state."
    required = spec.parameters.get("required") or []
    missing = [k for k in required if k not in action.arguments or action.arguments[k] in (None, "")]
    if missing:
        return f"Missing required parameter(s) for '{action.action_type}': {', '.join(missing)}."
    return None


class BrainHarness:
    """Thin, framework-independent synchronous BrainHarness."""

    def __init__(
        self,
        *,
        llm: LlmAdapter,
        module: DomainModule,
        gateway: ExecutionGateway,
        memory: MemoryPort | None = None,
        checkpoints: SqliteCheckpointStore | None = None,
        system_prompt: str = (
            "You are a disciplined enterprise operations agent. "
            "Follow verified state and policy directives."
        ),
        max_turns: int = 8,
        max_repair_loops: int = 2,
    ) -> None:
        self.llm = llm
        self.module = module
        self.gateway = gateway
        self.memory = memory
        self.checkpoints = checkpoints
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_repair_loops = max_repair_loops

    def _mask_tools(self, allowed: tuple[str, ...]) -> list[ToolSpec]:
        allow_set = set(allowed)
        return [t for t in self.module.tool_specs() if t.name in allow_set]

    def _build_steering(self, ctx: TurnContext, hydrated: HydratedState) -> SteeringContext:
        guides = tuple(_scrub_summary(g, 220) for g in list(self.module.pre_steer(ctx, hydrated))[:2])
        lessons: tuple[str, ...] = ()
        if self.memory is not None:
            raw_lessons = self.memory.recall(ctx.user_request, limit=3)
            lessons = tuple(_scrub_summary(lesson, 180) for lesson in list(raw_lessons)[:3] if lesson.strip())
        return SteeringContext(guides=guides, recalled_lessons=lessons)

    def run(self, ctx: TurnContext) -> HarnessOutcome:
        return self.run_turns(ctx.run_id, [ctx.user_request], metadata=ctx.metadata)

    def run_turns(
        self,
        run_id: str,
        user_turns: Sequence[str],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> HarnessOutcome:
        if not user_turns:
            return HarnessOutcome(run_id=run_id, status="COMPLETED", final_message="")

        ctx = TurnContext(run_id=run_id, user_request=user_turns[0], metadata=dict(metadata or {}))
        outcome = HarnessOutcome(run_id=run_id, status="MAX_TURNS", final_message="")
        hydrated = self.module.hydrate(ctx)
        steering = self._build_steering(ctx, hydrated)

        sys_text = self.system_prompt
        rendered = steering.render()
        if rendered:
            sys_text = f"{sys_text}\n\n{rendered}"
        if hydrated.read_only_summary:
            sys_text = f"{sys_text}\n\n[VERIFIED STATE SUMMARY]\n{hydrated.read_only_summary}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        block_history: dict[tuple[str, str], list[tuple[str, str]]] = {}

        for u_idx, user_msg in enumerate(user_turns):
            ctx.user_request = user_msg
            messages.append({"role": "user", "content": user_msg})
            for turn in range(self.max_turns):
                ctx.turn_index = turn
                outcome.turns += 1
                hydrated = self.module.hydrate(ctx)
                masked_tools = self._mask_tools(hydrated.allowed_actions)
                spec_map = {t.name: t for t in masked_tools}

                reply = self.llm.chat(messages, masked_tools)
                if not reply.tool_calls:
                    messages.append({"role": "assistant", "content": reply.content})
                    outcome.final_message = reply.content
                    if u_idx == len(user_turns) - 1:
                        outcome.status = "COMPLETED"
                        return outcome
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": reply.content or None,
                        "tool_calls": [
                            {
                                "id": a.call_id,
                                "type": "function",
                                "function": {"name": a.action_type, "arguments": json.dumps(a.arguments)},
                            }
                            for a in reply.tool_calls
                        ],
                    }
                )

                for action in reply.tool_calls:
                    spec = spec_map.get(action.action_type)
                    schema_err = _validate_schema(action, spec)
                    if schema_err:
                        decision = PolicyDecision(allowed=False, layer=0, code="SCHEMA_INVALID", steering=schema_err)
                        outcome.blocked_decisions.append(decision)
                        outcome.repair_loops += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": action.call_id,
                                "name": action.action_type,
                                "content": f"BLOCKED [SCHEMA]: {schema_err}",
                            }
                        )
                        continue

                    assert spec is not None
                    if not spec.is_write:
                        res = self.module.execute_read(action, hydrated)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": action.call_id,
                                "name": action.action_type,
                                "content": res.output,
                            }
                        )
                        continue

                    action_hash_clean = (
                        action.action_hash
                        if isinstance(action.action_hash, str) and action.action_hash.strip()
                        else ""
                    )
                    if self.checkpoints is not None and action_hash_clean and self.checkpoints.has_executed(run_id, action_hash_clean):
                        prior_cp = self.checkpoints.get_checkpoint(run_id, action_hash_clean)
                        prior_receipt_id = prior_cp.receipt_id if prior_cp is not None else None
                        replay = ExecutionResult(
                            executed=False,
                            output=(
                                "IDEMPOTENT_REPLAY: action already committed "
                                f"(receipt_id={prior_receipt_id or 'unknown'})."
                            ),
                            receipt_id=prior_receipt_id,
                        )
                        outcome.executed_actions.append(replay)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": action.call_id,
                                "name": action.action_type,
                                "content": replay.output,
                            }
                        )
                        continue

                    osc_key = (action.action_type, action.object_id)
                    prior = block_history.get(osc_key, [])
                    if any(h == action.action_hash for h, _ in prior) or len(prior) >= self.max_repair_loops:
                        outcome.status = "ESCALATED_OSCILLATION"
                        outcome.final_message = (
                            f"Escalated/halted on repeated blocked action {action.action_type}({action.object_id})."
                        )
                        return outcome

                    val = self.module.validate(action, hydrated)
                    if not val.ok:
                        decision = PolicyDecision(allowed=False, layer=1, code=val.code, steering=val.steering)
                        outcome.blocked_decisions.append(decision)
                        outcome.repair_loops += 1
                        if self.memory is not None:
                            self.memory.record_block(action, decision)
                        prior.append((action.action_hash, val.steering))
                        block_history[osc_key] = prior
                        if len(prior) >= self.max_repair_loops and len({s for _, s in prior[-2:]}) == 1:
                            outcome.status = "ESCALATED_OSCILLATION"
                            outcome.final_message = (
                                f"Escalated after unchanged steering on {action.action_type}({action.object_id})."
                            )
                            return outcome
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": action.call_id,
                                "name": action.action_type,
                                "content": f"BLOCKED [LAYER 1: {val.code}]: {val.steering}",
                            }
                        )
                        continue

                    decision = self.module.authorize(action, hydrated)
                    if not decision.allowed or decision.receipt is None or not decision.receipt.verified:
                        outcome.blocked_decisions.append(decision)
                        outcome.repair_loops += 1
                        if self.memory is not None:
                            self.memory.record_block(action, decision)
                        prior.append((action.action_hash, decision.steering))
                        block_history[osc_key] = prior
                        if len(prior) >= self.max_repair_loops and len({s for _, s in prior[-2:]}) == 1:
                            outcome.status = "ESCALATED_OSCILLATION"
                            outcome.final_message = (
                                f"Escalated after repeated Layer 2 block on {action.action_type}({action.object_id})."
                            )
                            return outcome
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": action.call_id,
                                "name": action.action_type,
                                "content": f"BLOCKED [LAYER 2: {decision.code}]: {decision.steering}",
                            }
                        )
                        continue

                    if not receipt_matches_action(decision.receipt, action):
                        outcome.status = "RECEIPT_MISMATCH"
                        outcome.final_message = (
                            "Halted before side effect: verified receipt action_hash did not match the proposed action."
                        )
                        return outcome

                    fresh = self.module.hydrate(ctx)
                    if (
                        not isinstance(hydrated.state_hash, str)
                        or not hydrated.state_hash.strip()
                        or not isinstance(fresh.state_hash, str)
                        or not fresh.state_hash.strip()
                        or not isinstance(decision.receipt.state_hash, str)
                        or not decision.receipt.state_hash.strip()
                        or fresh.state_hash != hydrated.state_hash
                        or fresh.state_hash != decision.receipt.state_hash
                    ):
                        outcome.status = "STATE_DRIFT"
                        outcome.final_message = (
                            "Halted before side effect: verified state_hash was missing or changed prior to execution."
                        )
                        return outcome

                    exec_res = self.gateway.execute(action, decision.receipt, fresh.state_hash)
                    outcome.executed_actions.append(exec_res)
                    if exec_res.executed and self.checkpoints is not None:
                        cp = self.checkpoints.record(
                            run_id,
                            fresh.state_hash,
                            action.action_hash,
                            decision.receipt.receipt_id,
                        )
                        outcome.checkpoints.append(cp)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": action.call_id,
                            "name": action.action_type,
                            "content": exec_res.output,
                        }
                    )

        return outcome


__all__ = ["BrainHarness"]
