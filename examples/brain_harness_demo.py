"""Offline CLI demonstration of the framework-independent BrainHarness.

Runs with ``--local`` (default) using an in-process scripted model, a minimal
domain module, ``SqliteCheckpointStore`` (0o700/0o600 WAL), and
``FoundryMemoryPort`` backed by ``SqliteBlockStore``. Never loads ``.env`` files
and never imports LangGraph.

Usage:
    python examples/brain_harness_demo.py --local
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ramen_foundry import BrainHarness, FoundryMemoryPort, SqliteBlockStore, SqliteCheckpointStore
from ramen_foundry.harness import (
    AuthorizationReceipt,
    ExecutionResult,
    HydratedState,
    LlmReply,
    PolicyDecision,
    ProposedAction,
    ToolSpec,
    TurnContext,
    ValidationResult,
    canonical_hash,
)


class _ScriptedOfflineLlm:
    """Deterministic local LLM stub: triggers a Layer 1 block, repairs it, then replays."""

    def __init__(self) -> None:
        self._step = 0

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolSpec]) -> LlmReply:
        del messages, tools
        self._step += 1
        if self._step == 1:
            return LlmReply(
                content="Attempting release without ticket reference.",
                tool_calls=(
                    ProposedAction(
                        call_id="call_1",
                        action_type="release_artifact",
                        object_id="rel-100",
                        arguments={"id": "rel-100", "ticket": ""},
                    ),
                ),
            )
        if self._step == 2:
            return LlmReply(
                content="Supplying verified change ticket.",
                tool_calls=(
                    ProposedAction(
                        call_id="call_2",
                        action_type="release_artifact",
                        object_id="rel-100",
                        arguments={"id": "rel-100", "ticket": "CHG-42"},
                    ),
                ),
            )
        if self._step == 3:
            return LlmReply(content="Release rel-100 committed with verified receipt.")
        if self._step == 4:
            # Cross-turn duplicate attempt of the exact same committed action
            return LlmReply(
                content="Checking duplicate release request.",
                tool_calls=(
                    ProposedAction(
                        call_id="call_3",
                        action_type="release_artifact",
                        object_id="rel-100",
                        arguments={"id": "rel-100", "ticket": "CHG-42"},
                    ),
                ),
            )
        return LlmReply(content="Idempotent replay confirmed; no duplicate side effect executed.")


class _DemoDomainModule:
    def __init__(self) -> None:
        self._revision = 1

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="release_artifact",
                description="Release a verified build artifact.",
                parameters={
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "ticket": {"type": "string"},
                    },
                    "required": ["id"],
                },
                is_write=True,
            ),
        )

    def hydrate(self, ctx: TurnContext) -> HydratedState:
        del ctx
        facts = {"revision": self._revision}
        return HydratedState(
            state_hash=canonical_hash(facts),
            allowed_actions=("release_artifact",),
            facts=facts,
            read_only_summary="Artifact rel-100 awaits a non-empty change ticket.",
        )

    def pre_steer(self, ctx: TurnContext, hydrated: HydratedState) -> Sequence[str]:
        del ctx, hydrated
        return ("Include a non-empty change ticket before calling release_artifact.",)

    def validate(self, action: ProposedAction, hydrated: HydratedState) -> ValidationResult:
        del hydrated
        if not str(action.arguments.get("ticket") or "").strip():
            return ValidationResult(
                ok=False,
                code="TICKET_REQUIRED",
                steering="Provide a non-empty change ticket identifier.",
            )
        return ValidationResult(ok=True)

    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
        receipt = AuthorizationReceipt(
            receipt_id=f"rcpt_{action.action_hash[:12]}",
            verified=True,
            state_hash=hydrated.state_hash,
            action_hash=action.action_hash,
            bundle_id="demo-release-gate",
        )
        return PolicyDecision(allowed=True, layer=2, code="ALLOW", receipt=receipt)

    def execute_read(self, action: ProposedAction, hydrated: HydratedState) -> ExecutionResult:
        del action, hydrated
        return ExecutionResult(executed=True, output="ok")


class _DemoGateway:
    def __init__(self) -> None:
        self.commits: list[str] = []

    def execute(
        self,
        action: ProposedAction,
        receipt: AuthorizationReceipt,
        expected_state_hash: str,
    ) -> ExecutionResult:
        assert receipt.verified and receipt.state_hash == expected_state_hash
        self.commits.append(f"{action.action_type}:{action.object_id}")
        return ExecutionResult(
            executed=True,
            output=f"Committed {action.action_type}({action.object_id}) under {receipt.receipt_id}.",
            receipt_id=receipt.receipt_id,
        )


def run_demo() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ramen-harness-demo-") as tmp:
        root = Path(tmp)
        with (
            SqliteCheckpointStore(root / "state" / "checkpoints.db") as checkpoints,
            SqliteBlockStore(root / "state" / "blocks.db") as blocks,
        ):
            memory = FoundryMemoryPort(blocks, bundle_id="demo-release-gate", domain="release")
            gateway = _DemoGateway()
            harness = BrainHarness(
                llm=_ScriptedOfflineLlm(),
                module=_DemoDomainModule(),
                gateway=gateway,
                memory=memory,
                checkpoints=checkpoints,
            )
            outcome = harness.run_turns(
                "demo-run-001",
                [
                    "Release artifact rel-100.",
                    "Release artifact rel-100 again.",
                ],
            )
            return {
                "status": outcome.status,
                "turns": outcome.turns,
                "repair_loops": outcome.repair_loops,
                "gateway_commits": len(gateway.commits),
                "executed_flags": [r.executed for r in outcome.executed_actions],
                "receipt_ids": [r.receipt_id for r in outcome.executed_actions],
                "checkpoints": len(outcome.checkpoints),
                "recalled_lessons": list(memory.recall("release artifact", limit=3)),
                "langgraph_loaded": "langgraph" in sys.modules,
            }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline BrainHarness demonstration.")
    parser.add_argument(
        "--local",
        action="store_true",
        default=True,
        help="Run fully offline with the scripted local model (default).",
    )
    parser.parse_args(argv)
    summary = run_demo()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "COMPLETED" and summary["gateway_commits"] == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
