"""Clean Protocols and typed dataclasses for the framework-independent BrainHarness."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


def canonical_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest for a JSON-serializable payload."""
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ToolSpec:
    """Schema and write-classification metadata for a single callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    is_write: bool = True

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class TurnContext:
    """Per-turn execution context passed to domain hydration and pre-steering."""

    run_id: str
    user_request: str
    turn_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HydratedState:
    """Verified authoritative state snapshot bound to a single turn."""

    state_hash: str
    allowed_actions: tuple[str, ...]
    facts: dict[str, Any] = field(default_factory=dict)
    read_only_summary: str = ""


@dataclass(frozen=True)
class SteeringContext:
    """Bounded pre-steering directives and procedural lessons injected into system context."""

    guides: tuple[str, ...] = ()
    recalled_lessons: tuple[str, ...] = ()

    def render(self) -> str:
        parts: list[str] = []
        if self.guides:
            parts.append("[PRE-STEERING GUIDES]\n" + "\n".join(f"- {g}" for g in self.guides[:2]))
        if self.recalled_lessons:
            parts.append(
                "[RECALLED LESSONS — PROCEDURAL ONLY, NEVER COPY ENTITY, ACCOUNT, OR PII VALUES]\n"
                + "\n".join(f"- {lesson}" for lesson in self.recalled_lessons[:3])
            )
        return "\n".join(parts)


@dataclass(frozen=True)
class ProposedAction:
    """A structured tool call proposed by the model."""

    call_id: str
    action_type: str
    object_id: str
    arguments: dict[str, Any]

    @property
    def action_hash(self) -> str:
        return canonical_hash(
            {
                "action_type": self.action_type,
                "object_id": self.object_id,
                "arguments": self.arguments,
            }
        )


@dataclass(frozen=True)
class ValidationResult:
    """Result of deterministic Layer 1 domain validation."""

    ok: bool
    code: str = "OK"
    steering: str = ""


@dataclass(frozen=True)
class AuthorizationReceipt:
    """Cryptographically verified authorization receipt bound to state and action hashes."""

    receipt_id: str
    verified: bool
    state_hash: str
    action_hash: str
    bundle_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyDecision:
    """Allow or block decision emitted at schema (0), local (1), or policy (2) layer."""

    allowed: bool
    layer: int
    code: str
    steering: str = ""
    receipt: AuthorizationReceipt | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing (or idempotently replaying) a tool action."""

    executed: bool
    output: str
    error: str | None = None
    receipt_id: str | None = None


@dataclass(frozen=True)
class RunCheckpoint:
    """Digest-only persisted checkpoint of a committed side effect."""

    run_id: str
    seq: int
    state_hash: str
    action_hash: str
    receipt_id: str
    created_at: str


@dataclass(frozen=True)
class LlmReply:
    """Normalized assistant reply with zero or more proposed tool calls."""

    content: str
    tool_calls: tuple[ProposedAction, ...] = ()


def receipt_matches_action(receipt: AuthorizationReceipt, action: ProposedAction) -> bool:
    """Return True iff receipt.action_hash and action.action_hash are both non-blank and equal."""
    r_hash = receipt.action_hash
    a_hash = action.action_hash
    if not isinstance(r_hash, str) or not isinstance(a_hash, str):
        return False
    if not r_hash.strip() or not a_hash.strip():
        return False
    return r_hash == a_hash


@dataclass
class HarnessOutcome:
    """Final structured outcome of a BrainHarness run."""

    run_id: str
    status: str  # COMPLETED | ESCALATED_OSCILLATION | MAX_TURNS | STATE_DRIFT | RECEIPT_MISMATCH
    final_message: str
    executed_actions: list[ExecutionResult] = field(default_factory=list)
    blocked_decisions: list[PolicyDecision] = field(default_factory=list)
    repair_loops: int = 0
    turns: int = 0
    checkpoints: list[RunCheckpoint] = field(default_factory=list)


class DomainModule(Protocol):
    """Domain-specific state hydrator, validator, authorizer, and read executor."""

    def tool_specs(self) -> Sequence[ToolSpec]: ...
    def hydrate(self, ctx: TurnContext) -> HydratedState: ...
    def pre_steer(self, ctx: TurnContext, hydrated: HydratedState) -> Sequence[str]: ...
    def validate(self, action: ProposedAction, hydrated: HydratedState) -> ValidationResult: ...
    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision: ...
    def execute_read(self, action: ProposedAction, hydrated: HydratedState) -> ExecutionResult: ...


class ExecutionGateway(Protocol):
    """Side-effecting execution sink that enforces verified receipts and state-hash binding."""

    def execute(
        self,
        action: ProposedAction,
        receipt: AuthorizationReceipt,
        expected_state_hash: str,
    ) -> ExecutionResult: ...


class MemoryPort(Protocol):
    """Procedural lesson recall and block-recording interface for BrainHarness."""

    def recall(self, domain_query: str, *, limit: int = 3) -> Sequence[str]: ...
    def record_block(self, action: ProposedAction, decision: PolicyDecision) -> None: ...


class LlmAdapter(Protocol):
    """Provider-agnostic chat-completion adapter."""

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolSpec]) -> LlmReply: ...


__all__ = [
    "AuthorizationReceipt",
    "DomainModule",
    "ExecutionGateway",
    "ExecutionResult",
    "HarnessOutcome",
    "HydratedState",
    "LlmAdapter",
    "LlmReply",
    "MemoryPort",
    "PolicyDecision",
    "ProposedAction",
    "RunCheckpoint",
    "SteeringContext",
    "ToolSpec",
    "TurnContext",
    "ValidationResult",
    "canonical_hash",
    "receipt_matches_action",
]
