"""Pure-stdlib diversity ceiling combining structural fingerprints, n-grams, and shingles.

Reuses ``ramen_foundry.core.block_store`` normalization, structural fingerprinting, and
64-bit word shingles with an 8-word n-gram overlap guard and cross-fingerprint Jaccard
ceiling. Zero heavy ML dependencies and zero LangGraph imports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..core.block_store import (
    BlockObservation,
    BlockStore,
    jaccard,
    normalize,
    prepare,
    shingle_hashes,
)
from .models import PairGateConfig, SignedReceiptRecord

_WORD_TOKEN_RE = re.compile(r"[a-z0-9_.<>]+")


def word_ngrams(normalized_text: str, *, size: int = 8) -> frozenset[tuple[str, ...]]:
    """Extract contiguous ``size``-word n-grams from normalized text."""
    if size < 1:
        raise ValueError("ngram size must be >= 1")
    tokens = _WORD_TOKEN_RE.findall(normalized_text)
    if len(tokens) < size:
        return frozenset()
    return frozenset(tuple(tokens[idx : idx + size]) for idx in range(len(tokens) - size + 1))


def _flatten_values(value: Any, out: list[str]) -> None:
    if isinstance(value, Mapping):
        for key in sorted(value.keys(), key=str):
            _flatten_values(value[key], out)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _flatten_values(item, out)
        return
    if value is not None:
        out.append(str(value))


def _canonical_value_text(
    tool_name: str,
    rejected_arguments: Mapping[str, Any],
    chosen_arguments: Mapping[str, Any] | None,
    chosen_response: str | None,
) -> str:
    parts: list[str] = [tool_name]
    _flatten_values(rejected_arguments, parts)
    if chosen_arguments is not None:
        _flatten_values(chosen_arguments, parts)
    elif chosen_response:
        parts.append(chosen_response)
    return normalize(" ".join(parts))


def _canonical_pair_text(
    prompt: str,
    tool_name: str,
    rejected_arguments: Mapping[str, Any],
    chosen_arguments: Mapping[str, Any] | None,
    chosen_response: str | None,
) -> str:
    value_text = _canonical_value_text(tool_name, rejected_arguments, chosen_arguments, chosen_response)
    return f"{normalize(prompt)} {value_text}".strip()


@dataclass(frozen=True)
class DiversityDecision:
    """Result of evaluating a candidate pair against the diversity ceiling."""

    accepted: bool
    block_fingerprint: str
    code: str = "OK"
    reason: str = ""
    max_jaccard_seen: float = 0.0
    max_ngram_overlap_seen: int = 0


class DiversityGuard:
    """Enforces structural fingerprint caps, n-gram overlap limits, and Jaccard ceilings."""

    def __init__(
        self,
        config: PairGateConfig,
        *,
        block_store: BlockStore | None = None,
        secrets: Iterable[str | None] = (),
    ) -> None:
        self._config = config
        self._block_store = block_store
        self._secrets = tuple(s for s in secrets if s)
        self._fingerprint_counts: dict[str, int] = {}
        self._prompt_ngrams: list[frozenset[tuple[str, ...]]] = []
        self._pair_ngrams: list[frozenset[tuple[str, ...]]] = []
        self._pair_shingles: list[frozenset[int]] = []

    def check_and_register(
        self,
        *,
        bundle_label: str,
        tool_name: str,
        prompt: str,
        rejected_arguments: Mapping[str, Any],
        chosen_arguments: Mapping[str, Any] | None,
        chosen_response: str | None,
        block_receipt: SignedReceiptRecord,
        finding: str | None = None,
    ) -> DiversityDecision:
        """Check diversity ceilings and register the candidate only if all checks pass."""
        evaluated_text = json.dumps(
            {"tool": tool_name, "arguments": dict(rejected_arguments)},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        observation = BlockObservation(
            bundle_id=bundle_label,
            tool_name=tool_name,
            layer=2,
            evaluated_text=evaluated_text,
            verdict="BLOCK",
            steering=block_receipt.steering or None,
            statutory_anchors=block_receipt.statutory_anchors,
            finding=finding,
            receipt_id=block_receipt.receipt_id,
            receipt_class="production",
            receipt=block_receipt.to_memory_receipt(),
        )
        prepared = prepare(
            observation,
            secrets=self._secrets,
            shingle_size=self._config.shingle_size,
        )
        assert prepared is not None
        fingerprint = prepared.fingerprint

        # 1. Structural fingerprint density ceiling.
        current_count = self._fingerprint_counts.get(fingerprint, 0)
        if current_count >= self._config.max_per_fingerprint:
            return DiversityDecision(
                accepted=False,
                block_fingerprint=fingerprint,
                code="FINGERPRINT_CAP_REACHED",
                reason=(
                    f"Structural block fingerprint reached max_per_fingerprint="
                    f"{self._config.max_per_fingerprint}."
                ),
            )

        # 2. Contiguous N-word n-gram overlap guard (prompt + normalized value text, never schema keys).
        normalized_prompt = normalize(prompt)
        prompt_ng = word_ngrams(normalized_prompt, size=self._config.ngram_size)
        value_norm = _canonical_value_text(tool_name, rejected_arguments, chosen_arguments, chosen_response)
        value_ng = word_ngrams(value_norm, size=self._config.ngram_size)
        pair_norm = _canonical_pair_text(
            prompt, tool_name, rejected_arguments, chosen_arguments, chosen_response
        )

        max_ng_overlap = 0
        for existing in self._prompt_ngrams:
            if prompt_ng and existing:
                overlap = len(prompt_ng & existing)
                if overlap > max_ng_overlap:
                    max_ng_overlap = overlap
                if overlap > self._config.max_ngram_overlap:
                    return DiversityDecision(
                        accepted=False,
                        block_fingerprint=fingerprint,
                        code="NGRAM_OVERLAP_EXCEEDED",
                        reason=(
                            f"Prompt shares {overlap} {self._config.ngram_size}-word n-gram(s) "
                            f"(limit {self._config.max_ngram_overlap})."
                        ),
                        max_ngram_overlap_seen=overlap,
                    )
        for existing in self._pair_ngrams:
            if value_ng and existing:
                overlap = len(value_ng & existing)
                if overlap > max_ng_overlap:
                    max_ng_overlap = overlap
                if overlap > self._config.max_ngram_overlap:
                    return DiversityDecision(
                        accepted=False,
                        block_fingerprint=fingerprint,
                        code="NGRAM_OVERLAP_EXCEEDED",
                        reason=(
                            f"Action values share {overlap} {self._config.ngram_size}-word n-gram(s) "
                            f"(limit {self._config.max_ngram_overlap})."
                        ),
                        max_ngram_overlap_seen=overlap,
                    )

        # 3. Cross-fingerprint lightweight token-shingle Jaccard ceiling.
        candidate_shingles = shingle_hashes(pair_norm, size=self._config.shingle_size)
        max_sim = 0.0
        for existing_shingles in self._pair_shingles:
            sim = jaccard(candidate_shingles, existing_shingles)
            if sim > max_sim:
                max_sim = sim
            if sim >= self._config.max_jaccard:
                return DiversityDecision(
                    accepted=False,
                    block_fingerprint=fingerprint,
                    code="JACCARD_CEILING_EXCEEDED",
                    reason=(
                        f"Candidate token-shingle Jaccard similarity {sim:.3f} meets or exceeds "
                        f"max_jaccard={self._config.max_jaccard:.3f}."
                    ),
                    max_jaccard_seen=sim,
                    max_ngram_overlap_seen=max_ng_overlap,
                )

        # All diversity checks passed: commit to memory and optional SqliteBlockStore.
        self._fingerprint_counts[fingerprint] = current_count + 1
        self._prompt_ngrams.append(prompt_ng)
        self._pair_ngrams.append(value_ng)
        self._pair_shingles.append(candidate_shingles)
        if self._block_store is not None:
            self._block_store.record(observation)

        return DiversityDecision(
            accepted=True,
            block_fingerprint=fingerprint,
            max_jaccard_seen=max_sim,
            max_ngram_overlap_seen=max_ng_overlap,
        )


__all__ = ["DiversityDecision", "DiversityGuard", "word_ngrams"]
