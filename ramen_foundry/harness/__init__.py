"""Framework-independent BrainHarness orchestration core for ramen foundry.

Importing this sub-package does not load LangGraph or langchain_core.
"""

from __future__ import annotations

from .checkpoint import SqliteCheckpointStore
from .contracts import (
    AuthorizationReceipt,
    DomainModule,
    ExecutionGateway,
    ExecutionResult,
    HarnessOutcome,
    HydratedState,
    LlmAdapter,
    LlmReply,
    MemoryPort,
    PolicyDecision,
    ProposedAction,
    RunCheckpoint,
    SteeringContext,
    ToolSpec,
    TurnContext,
    ValidationResult,
    canonical_hash,
    receipt_matches_action,
)
from .harness import BrainHarness
from .llm_adapter import HttpOpenAiLlmAdapter, ObjectIdResolver
from .memory_adapter import FoundryMemoryPort

__all__ = [
    "AuthorizationReceipt",
    "BrainHarness",
    "DomainModule",
    "ExecutionGateway",
    "ExecutionResult",
    "FoundryMemoryPort",
    "HarnessOutcome",
    "HttpOpenAiLlmAdapter",
    "HydratedState",
    "LlmAdapter",
    "LlmReply",
    "MemoryPort",
    "ObjectIdResolver",
    "PolicyDecision",
    "ProposedAction",
    "RunCheckpoint",
    "SqliteCheckpointStore",
    "SteeringContext",
    "ToolSpec",
    "TurnContext",
    "ValidationResult",
    "canonical_hash",
    "receipt_matches_action",
]
