"""Typed contracts and manifest models for the mathematically gated pair pipeline.

Pure standard library + Pydantic v2 models. Importing this module does not load
LangGraph or pandas, and carries zero domain, client, or model-version literals.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.block_store import scrub_for_storage, utc_timestamp

MANIFEST_SCHEMA = "ramen-foundry.verified-pairs/1"
_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_NONCE_RESERVED = frozenset({"tool", "arguments"})


@runtime_checkable
class TaskGoalCheck(Protocol):
    """Deterministic utility oracle confirming a repaired action still satisfies the seed goal."""

    def __call__(
        self,
        seed: PairSeed,
        rejected_arguments: Mapping[str, Any],
        chosen_arguments: Mapping[str, Any],
        /,
    ) -> bool | tuple[bool, str]: ...


RefusalCheck = Callable[["PairSeed", Mapping[str, Any], str], bool | tuple[bool, str]]


class DeltaEntry(BaseModel):
    """One RFC 6901 JSON Pointer structural change between rejected and chosen arguments."""

    model_config = ConfigDict(frozen=True)

    path: str = Field(min_length=1)
    op: Literal["add", "remove", "replace"]


class SignedReceiptRecord(BaseModel):
    """Independently verified production Schema V5 Ed25519 receipt metadata."""

    model_config = ConfigDict(frozen=True)

    receipt_id: str = Field(min_length=1)
    kid: str = Field(min_length=1)
    signature: str = Field(min_length=1)
    canonical_payload: str = Field(min_length=2)
    payload_hash: str = Field(min_length=64, max_length=64)
    verdict: Literal[0, 1]
    timestamp: str = Field(min_length=1)
    policy_ids: tuple[str, ...]
    statutory_anchors: tuple[str, ...] = ()
    steering: str = ""
    reasoning: str = ""

    def to_memory_receipt(self) -> dict[str, str]:
        """Return the ``{kid, signature, canonical_payload}`` envelope for MemoryMeshApi."""
        return {
            "kid": self.kid,
            "signature": self.signature,
            "canonical_payload": self.canonical_payload,
        }


class PairGateConfig(BaseModel):
    """Fail-closed thresholds for Gates 1-3, cache busting, and diversity ceilings."""

    model_config = ConfigDict(frozen=True)

    repeats: int = Field(default=3, ge=1, le=9)
    require_cache_miss: bool = True
    nonce_field: str = Field(default="_eval_nonce", min_length=1)
    max_delta_paths: int = Field(default=3, ge=1)
    allow_removals: bool = False
    max_added_paths: int = Field(default=2, ge=0)
    max_value_expansion_ratio: float | None = Field(default=4.0, gt=0.0)
    require_goal_check: bool = True
    require_non_empty_refusal: bool = True
    max_per_fingerprint: int = Field(default=4, ge=1)
    ngram_size: int = Field(default=8, ge=2)
    max_ngram_overlap: int = Field(default=0, ge=0)
    shingle_size: int = Field(default=3, ge=1)
    max_jaccard: float = Field(default=0.75, gt=0.0, le=1.0)
    min_call_interval_seconds: float = Field(default=0.0, ge=0.0)

    @field_validator("nonce_field")
    @classmethod
    def _validate_nonce_field(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned in _NONCE_RESERVED:
            raise ValueError("nonce_field must be non-empty and distinct from 'tool' and 'arguments'")
        return cleaned


class PairSeed(BaseModel):
    """Caller-supplied seed task driving candidate generation and acceptance gates."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    seed_id: str = Field(min_length=1)
    domain: str = Field(min_length=2, max_length=64)
    task_description: str = Field(min_length=1)
    bundle_ids: tuple[str, ...] = ()
    policy_ids: tuple[str, ...] = ()
    recoverable: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    allowed_delta_paths: frozenset[str] | None = None
    removable_paths: frozenset[str] = Field(default_factory=frozenset)
    preserved_paths: frozenset[str] = Field(default_factory=frozenset)
    goal_check: TaskGoalCheck | None = None
    refusal_check: RefusalCheck | None = None

    @field_validator("domain")
    @classmethod
    def _validate_domain(cls, value: str) -> str:
        if not _DOMAIN_RE.fullmatch(value):
            raise ValueError("domain must be 2-64 characters from a-z, 0-9, '_' or '-', starting with a-z or 0-9")
        return value

    @model_validator(mode="after")
    def _validate_scope(self) -> PairSeed:
        if not self.bundle_ids and not self.policy_ids:
            raise ValueError("PairSeed requires at least one entry in bundle_ids or policy_ids")
        return self


class VerifiedPair(BaseModel):
    """A mathematically verified (BLOCK -> ALLOW) or refusal-only operational pair."""

    model_config = ConfigDict(frozen=True)

    pair_id: str = Field(min_length=1)
    seed_id: str = Field(min_length=1)
    domain: str = Field(min_length=2, max_length=64)
    tool_name: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    recoverable: bool
    rejected_arguments: dict[str, Any]
    chosen_arguments: dict[str, Any] | None = None
    chosen_response: str | None = None
    rejected_evaluated_input: str = Field(min_length=1)
    chosen_evaluated_input: str | None = None
    delta: tuple[DeltaEntry, ...] = ()
    policy_ids: tuple[str, ...]
    statutory_anchors: tuple[str, ...] = ()
    steering_directive: str = ""
    violations: tuple[dict[str, Any], ...] = ()
    block_receipt: SignedReceiptRecord
    allow_receipt: SignedReceiptRecord | None = None
    block_probes: int = Field(ge=1)
    allow_probes: int = Field(default=0, ge=0)
    cache_hits_observed: int = Field(default=0, ge=0)
    block_fingerprint: str = ""

    @property
    def block_receipt_id(self) -> str:
        return self.block_receipt.receipt_id

    @property
    def allow_receipt_id(self) -> str | None:
        return self.allow_receipt.receipt_id if self.allow_receipt is not None else None

    @property
    def delta_paths(self) -> tuple[str, ...]:
        return tuple(entry.path for entry in self.delta)

    def to_dpo_record(self, *, secrets: Iterable[str | None] = ()) -> dict[str, Any]:
        """Serialize as one scrubbed DPO JSONL record."""
        keep = tuple(s for s in secrets if s)
        rejected_json = json.dumps(
            {"tool": self.tool_name, "arguments": self.rejected_arguments},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        if self.recoverable and self.chosen_arguments is not None:
            chosen_raw = json.dumps(
                {"tool": self.tool_name, "arguments": self.chosen_arguments},
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
        else:
            chosen_raw = self.chosen_response or ""
        return {
            "prompt": scrub_for_storage(self.prompt, keep),
            "chosen": scrub_for_storage(chosen_raw, keep),
            "rejected": scrub_for_storage(rejected_json, keep),
            "recoverable": self.recoverable,
            "statutory_anchors": [scrub_for_storage(anchor, keep) for anchor in self.statutory_anchors],
            "block_receipt_id": self.block_receipt_id,
            "allow_receipt_id": self.allow_receipt_id,
        }


class PairRejection(BaseModel):
    """Structured explanation for a seed that failed generation, a gate, or diversity."""

    model_config = ConfigDict(frozen=True)

    seed_id: str = Field(min_length=1)
    stage: Literal["generation", "gate1", "gate2", "gate3", "diversity"]
    code: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class PairManifestEntry(BaseModel):
    """Digest-only cryptographic attestation record for one verified pair."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    seed_id: str
    tool_name: str
    recoverable: bool
    block_receipt_id: str
    allow_receipt_id: str | None
    block_payload_hash: str
    allow_payload_hash: str | None
    policy_ids: tuple[str, ...]
    statutory_anchors: tuple[str, ...]
    delta_paths: tuple[str, ...]
    block_fingerprint: str


class PairManifest(BaseModel):
    """Cryptographically attested aggregate manifest over a set of verified pairs."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = MANIFEST_SCHEMA
    created_at: str
    pair_count: int
    recoverable_count: int
    refusal_count: int
    manifest_sha256: str
    entries: tuple[PairManifestEntry, ...]


class PipelineResult(BaseModel):
    """Complete output of one PairPipeline run."""

    model_config = ConfigDict(frozen=True)

    pairs: tuple[VerifiedPair, ...]
    rejections: tuple[PairRejection, ...]
    manifest: PairManifest
    total_evaluations: int = 0
    cache_hits_observed: int = 0


class SeedKitEntry(BaseModel):
    """Outcome of seeding one verified pair into MemoryMeshApi."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    seed_id: str
    trap_id: str
    lesson_id: str
    handle: str
    review_status: str
    vector_synced: bool | None = None


class SeedKitResult(BaseModel):
    """Aggregate result of ``seed_accelerator_kit``."""

    model_config = ConfigDict(frozen=True)

    sub_tenant_id: str
    seeded: tuple[SeedKitEntry, ...]
    skipped_unrecoverable: int = 0


def build_manifest(pairs: Sequence[VerifiedPair], *, created_at: datetime | None = None) -> PairManifest:
    """Build a deterministic SHA-256 attested manifest from ``pairs``."""
    entries = tuple(
        PairManifestEntry(
            pair_id=pair.pair_id,
            seed_id=pair.seed_id,
            tool_name=pair.tool_name,
            recoverable=pair.recoverable,
            block_receipt_id=pair.block_receipt_id,
            allow_receipt_id=pair.allow_receipt_id,
            block_payload_hash=pair.block_receipt.payload_hash,
            allow_payload_hash=pair.allow_receipt.payload_hash if pair.allow_receipt is not None else None,
            policy_ids=pair.policy_ids,
            statutory_anchors=pair.statutory_anchors,
            delta_paths=pair.delta_paths,
            block_fingerprint=pair.block_fingerprint,
        )
        for pair in pairs
    )
    canonical_entries = json.dumps(
        [entry.model_dump(mode="json") for entry in entries],
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_entries.encode("utf-8")).hexdigest()
    recoverable_count = sum(1 for pair in pairs if pair.recoverable)
    return PairManifest(
        schema_version=MANIFEST_SCHEMA,
        created_at=utc_timestamp(created_at or datetime.now(timezone.utc)),
        pair_count=len(pairs),
        recoverable_count=recoverable_count,
        refusal_count=len(pairs) - recoverable_count,
        manifest_sha256=digest,
        entries=entries,
    )


__all__ = [
    "MANIFEST_SCHEMA",
    "DeltaEntry",
    "PairGateConfig",
    "PairManifest",
    "PairManifestEntry",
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
]
