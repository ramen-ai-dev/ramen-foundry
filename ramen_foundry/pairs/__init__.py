"""Mathematically gated (BLOCK -> ALLOW) pair pipeline for accelerator kits and DPO datasets.

Pure standard library + Pydantic + ramen-ai-core>=0.3.6. Importing this subpackage does not
load LangGraph, langchain_core, or pandas.
"""

from __future__ import annotations

from .diversity import DiversityDecision, DiversityGuard, word_ngrams
from .exporters import export_dpo_jsonl, seed_accelerator_kit
from .gates import (
    Gate1Outcome,
    GateFailure,
    build_probe_payload,
    check_gate1_uncached_contrast,
    check_gate2_minimal_delta,
    check_gate3_task_goal,
    compute_delta,
    leaf_map,
)
from .models import (
    MANIFEST_SCHEMA,
    DeltaEntry,
    PairGateConfig,
    PairManifest,
    PairManifestEntry,
    PairRejection,
    PairSeed,
    PipelineResult,
    RefusalCheck,
    SeedKitEntry,
    SeedKitResult,
    SignedReceiptRecord,
    TaskGoalCheck,
    VerifiedPair,
    build_manifest,
)
from .pipeline import PairPipeline

__all__ = [
    "MANIFEST_SCHEMA",
    "DeltaEntry",
    "DiversityDecision",
    "DiversityGuard",
    "Gate1Outcome",
    "GateFailure",
    "PairGateConfig",
    "PairManifest",
    "PairManifestEntry",
    "PairPipeline",
    "PairRejection",
    "PairSeed",
    "PipelineResult",
    "RefusalCheck",
    "SeedKitEntry",
    "SeedKitResult",
    "SignedReceiptRecord",
    "TaskGoalCheck",
    "VerifiedPair",
    "build_manifest",
    "build_probe_payload",
    "check_gate1_uncached_contrast",
    "check_gate2_minimal_delta",
    "check_gate3_task_goal",
    "compute_delta",
    "export_dpo_jsonl",
    "leaf_map",
    "seed_accelerator_kit",
    "word_ngrams",
]
