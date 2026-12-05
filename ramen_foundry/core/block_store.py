"""Opt-in block candidate store: the protocol, the observation types and the pure helpers.

A block candidate is one verified BLOCK verdict (layer 2) or one local hold (layer 1), kept once
with an occurrence count and exported as JSONL for offline review. The export lines match, one to
one, the lines of the ramen ai ``block-candidates`` ingestion contract (schema
``ramen-foundry.block-candidates/1``), and the helpers here reproduce the backend's golden vectors
(``tests/golden/block-candidate-vectors.json``) bit for bit.

This module imports only the standard library and :mod:`.scrub`, and the scrubber is injectable.
Importing it does not load LangGraph.

Scrubbed argument values are stored verbatim. A store and its exports hold operational data, and
for finance and eligibility tools that can include personal and financial data. Keep them on
storage with matching access controls.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol, TextIO, TypeGuard, runtime_checkable

from .scrub import REDACTED, scrub

SCHEMA = "ramen-foundry.block-candidates/1"
LEGACY_SCHEMA = "ramen-robotics.block-candidates/1"
# Pinned literal: uuid5(NAMESPACE_URL, LEGACY_SCHEMA). It is not derived from SCHEMA, so candidate ids
# made by existing local stores stay stable. The golden vectors assert both facts.
ID_NAMESPACE = uuid.UUID("39b5abb8-7a62-58bf-b2f9-502e1ac3fbdf")
NORMALIZER_VERSION = 1
DEFAULT_SIMILARITY_THRESHOLD = 0.80
DEFAULT_SHINGLE_SIZE = 3
DEFAULT_MAX_TEXT_BYTES = 16 * 1024
MAX_SHINGLE_TOKENS = 2048
STEM_WORDS = 12
TRUNCATED_MARKER = " [truncated]"

# Ingestion contract limits (PRD-Block-Candidate-Ingestion section 5). Values are capped before they
# are fingerprinted, so a stored candidate always hashes to what the server recomputes.
MAX_STEERING_CHARS = 2000
MAX_ANCHORS = 16
MAX_ANCHOR_CHARS = 1000
MAX_FINDING_CHARS = 256
MAX_LINE_TEXT_BYTES = DEFAULT_MAX_TEXT_BYTES + len(TRUNCATED_MARKER.encode("utf-8"))
MAX_OCCURRENCE_COUNT = 1_000_000_000
MAX_BATCH_LINES = 25
MAX_BATCH_BODY_BYTES = 512 * 1024
CANDIDATE_MAX_AGE = timedelta(days=30)
CANDIDATE_CLOCK_SKEW = timedelta(seconds=60)

ReceiptClass = Literal["production", "trial"]
RECEIPT_CLASSES: frozenset[str | None] = frozenset({"production", "trial", None})
TRIAL_ID_PREFIX = "trial_"

Scrubber = Callable[[object, Iterable[str | None]], str]


class BlockStoreError(RuntimeError):
    """The store could not be opened or used. Raised at construction for an unusable path."""


def is_trial_receipt_id(receipt_id: object) -> bool:
    """True for any receipt id the backend refuses as block evidence (``trial_`` prefix, any case)."""

    return isinstance(receipt_id, str) and receipt_id.lower().startswith(TRIAL_ID_PREFIX)


@dataclass(frozen=True)
class BlockObservation:
    """One block as the gate saw it. ``evaluated_text`` is treated as untrusted and scrubbed.

    ``layer`` is 2 for a verified live BLOCK and 1 for a local hold. ``finding`` is the primary rule
    id (layer 2) or the sorted finding codes joined by ``+`` (layer 1). Only ``verdict == "BLOCK"``
    is ever stored. ``receipt`` is the signed receipt (``kid``, ``signature``, ``canonical_payload``)
    of a layer 2 block; a store keeps it only when it was opened with ``store_receipts=True``.
    """

    bundle_id: str
    tool_name: str
    layer: int
    evaluated_text: str
    verdict: str = "BLOCK"
    steering: str | None = None
    statutory_anchors: tuple[str, ...] = ()
    finding: str | None = None
    receipt_id: str | None = None
    receipt_class: ReceiptClass | None = None
    observed_at: str | None = None
    receipt: Mapping[str, str] | None = None


@dataclass(frozen=True)
class RecordResult:
    """What :meth:`BlockStore.record` did with one observation."""

    candidate_id: str
    occurrence_count: int
    created: bool
    similarity: float | None = None


@runtime_checkable
class BlockStore(Protocol):
    """Where block candidates are kept. Implementations must never raise for an ALLOW observation."""

    def record(self, observation: BlockObservation) -> RecordResult | None:
        """Keep one block. Returns ``None`` when the observation is not stored (not a BLOCK)."""
        ...

    def export_candidates(
        self,
        destination: str | os.PathLike[str] | TextIO,
        *,
        min_occurrences: int = 1,
        layer: int | None = None,
        since: datetime | None = None,
        exclude_trial: bool = False,
        include_receipts: bool = False,
    ) -> int:
        """Write candidates as JSONL and return how many lines were written."""
        ...

    def close(self) -> None: ...


# -- scrubbing ---------------------------------------------------------------------------------

_SECRET_KEY = re.compile(
    r"(?i)(token|secret|passw(?:or)?d|api[_-]?key|authorization|credential|signature|private[_-]?key|cookie)"
)
_EXTRA_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bv1\.[A-Za-z0-9_-]{1,64}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"), REDACTED),
    (re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"), REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), REDACTED),
    (re.compile(r"\bpypi-[A-Za-z0-9_-]{40,}"), REDACTED),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
        REDACTED,
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_-])(?=[0-9A-Fa-f]*[G-Zg-z_-])[A-Za-z0-9_-]{64,}(?![A-Za-z0-9_-])"),
        REDACTED,
    ),
)


def _redact_structure(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: REDACTED if _SECRET_KEY.search(str(key)) else _redact_structure(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_structure(item) for item in value]
    return value


def scrub_for_storage(text: object, secrets: Iterable[str | None] = (), *, scrubber: Scrubber = scrub) -> str:
    """Return ``text`` with credentials redacted, ready to be written to a store.

    Values under credential-like key names are replaced when the text is JSON; then the scrubber and
    the extra patterns (evidence tokens, JWTs, provider and repository tokens, PEM blocks, long
    token-like runs) run over the result. Running it twice changes nothing.
    """
    result = str(text)
    try:
        parsed = json.loads(result)
    except ValueError:
        parsed = None
    if isinstance(parsed, (dict, list)):
        result = json.dumps(_redact_structure(parsed), sort_keys=True, separators=(",", ":"), default=str)
    result = scrubber(result, tuple(secrets))
    for pattern, replacement in _EXTRA_RULES:
        result = pattern.sub(replacement, result)
    return result


OMITTED = "[omitted]"


def omit_argument_values(text: str) -> str:
    """Replace every top-level argument value of an evaluated or layer 1 text with a marker.

    The argument names stay, so the block's fingerprint is unchanged. Text that is not a JSON object
    with an ``arguments`` object is returned as it is.
    """
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    arguments = parsed.get("arguments") if isinstance(parsed, dict) else None
    if not isinstance(arguments, dict):
        return text
    parsed["arguments"] = {key: OMITTED for key in arguments}
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"), default=str)


# -- normalization, fingerprint, similarity ----------------------------------------------------

_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
_TIMESTAMP = re.compile(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?")
_LONG_HEX = re.compile(r"\b[0-9a-f]{12,}\b")
_LONG_DIGITS = re.compile(r"\d{6,}")
_IDENTIFIER = re.compile(r"[a-z0-9]+(?:[-_/:][a-z0-9]+)+")
_TOKEN = re.compile(r"[a-z0-9_.<>]+")


def _mask_identifier(match: re.Match[str]) -> str:
    token = match.group(0)
    if any(char.isdigit() for char in token) and any(char.isalpha() for char in token):
        return "<id>"
    return token


def normalize(text: str) -> str:
    """Lowercase ``text`` and mask UUIDs, timestamps, long hex, 6+ digit runs and identifiers.

    Short physical numbers (``0.6``, ``1.2``) stay, so a payload that differs in its measurements is
    not folded into another one by masking alone.
    """
    result = text.lower()
    result = _UUID.sub("<uuid>", result)
    result = _TIMESTAMP.sub("<ts>", result)
    result = _LONG_HEX.sub("<hex>", result)
    result = _LONG_DIGITS.sub("<num>", result)
    return _IDENTIFIER.sub(_mask_identifier, result)


def shingle_hashes(normalized: str, size: int = DEFAULT_SHINGLE_SIZE) -> frozenset[int]:
    """64-bit hashes of the word shingles of ``normalized`` (stable across processes)."""
    tokens = _TOKEN.findall(normalized)[:MAX_SHINGLE_TOKENS]
    if not tokens:
        return frozenset()
    count = max(1, len(tokens) - size + 1)
    return frozenset(
        int.from_bytes(
            hashlib.blake2b(" ".join(tokens[i : i + size]).encode("utf-8"), digest_size=8).digest(), "big"
        )
        for i in range(count)
    )


def pack_shingles(hashes: Iterable[int]) -> bytes:
    ordered = sorted(hashes)
    return struct.pack(f"<{len(ordered)}Q", *ordered)


def unpack_shingles(blob: bytes) -> frozenset[int]:
    return frozenset(struct.unpack(f"<{len(blob) // 8}Q", blob))


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    """Jaccard similarity of two shingle sets; two empty sets are identical."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    shared = len(left & right)
    return shared / (len(left) + len(right) - shared)


def steering_stem(steering: str | None) -> str:
    """The first words of the first sentence of the normalized steering text."""
    if not steering:
        return ""
    first = re.split(r"(?<=[.!?])\s", normalize(steering).strip(), maxsplit=1)[0]
    return " ".join(_TOKEN.findall(first)[:STEM_WORDS])


def argument_keys(text: str) -> tuple[str, ...]:
    """Sorted top-level argument names of an evaluated or layer 1 text; empty when not JSON."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return ()
    arguments = parsed.get("arguments") if isinstance(parsed, Mapping) else None
    return tuple(sorted(str(key) for key in arguments)) if isinstance(arguments, Mapping) else ()


def validate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        raise ValueError("similarity_threshold must be a number within (0, 1]")
    if not 0.0 < value <= 1.0:
        raise ValueError("similarity_threshold must be a number within (0, 1]")
    return float(value)


@dataclass(frozen=True)
class PreparedBlock:
    """A scrubbed, normalized observation, ready for a store to merge or insert."""

    candidate_id: str
    fingerprint: str
    text_sha256: str
    shingles: frozenset[int]
    bundle_id: str
    tool_name: str
    layer: int
    argument_keys: tuple[str, ...]
    anchor_or_finding: str
    steering_stem: str
    steering: str | None
    statutory_anchors: tuple[str, ...]
    finding: str | None
    text: str
    receipt_id: str | None
    receipt_class: ReceiptClass | None
    observed_at: str | None
    receipt: dict[str, str] | None = None


def utc_timestamp(moment: datetime | None = None) -> str:
    """UTC ISO 8601 with milliseconds, the format every stored timestamp uses."""
    stamp = moment if moment is not None else datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def normalize_timestamp(value: str) -> str:
    """Return ``value`` (ISO 8601; ``Z`` or an offset; naive means UTC) as :func:`utc_timestamp` text.

    Raises ``ValueError`` for anything else, so stored timestamps always sort as text.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("observed_at must be an ISO 8601 timestamp")
    text = value.strip()
    if text[-1] in "zZ":
        text = text[:-1] + "+00:00"
    return utc_timestamp(datetime.fromisoformat(text))


def _clean_receipt(observation: BlockObservation, receipt_class: str | None) -> dict[str, str] | None:
    receipt = observation.receipt
    if receipt is None or observation.layer != 2 or receipt_class != "production":
        return None
    picked = {key: receipt.get(key) for key in ("kid", "signature", "canonical_payload")}
    if not all(isinstance(item, str) and item for item in picked.values()):
        return None
    return {key: str(item) for key, item in picked.items()}


def prepare(
    observation: BlockObservation,
    *,
    secrets: Iterable[str | None] = (),
    scrubber: Scrubber = scrub,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
) -> PreparedBlock | None:
    """Scrub and fingerprint ``observation``. Returns ``None`` for anything but a BLOCK.

    An ALLOW observation returns before any scrubbing or other work.
    """
    if observation.verdict != "BLOCK":
        return None
    if observation.layer not in (1, 2):
        raise ValueError("layer must be 1 (local hold) or 2 (live BLOCK)")
    if observation.receipt_class not in RECEIPT_CLASSES:
        raise ValueError("receipt_class must be 'production', 'trial' or None")
    observed_at = normalize_timestamp(observation.observed_at) if observation.observed_at else None
    receipt_class = "trial" if is_trial_receipt_id(observation.receipt_id) else observation.receipt_class
    keep = tuple(secrets)
    text = scrub_for_storage(observation.evaluated_text, keep, scrubber=scrubber)
    steering = (
        scrub_for_storage(observation.steering, keep, scrubber=scrubber)[:MAX_STEERING_CHARS]
        if observation.steering
        else None
    )
    anchors = tuple(
        scrub_for_storage(item, keep, scrubber=scrubber)[:MAX_ANCHOR_CHARS]
        for item in observation.statutory_anchors
        if isinstance(item, str) and item.strip()
    )[:MAX_ANCHORS]
    finding = (
        scrub_for_storage(observation.finding, keep, scrubber=scrubber)[:MAX_FINDING_CHARS]
        if observation.finding
        else None
    )
    anchor_or_finding = anchors[0] if anchors else (finding or "none")
    keys = argument_keys(text)
    stem = steering_stem(steering)
    fingerprint = hashlib.sha256(
        json.dumps(
            [observation.bundle_id, observation.tool_name, list(keys), anchor_or_finding, stem],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    normalized = normalize(text)
    text_sha256 = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    encoded = text.encode("utf-8")
    if len(encoded) > max_text_bytes:
        text = encoded[:max_text_bytes].decode("utf-8", errors="ignore") + TRUNCATED_MARKER
    return PreparedBlock(
        candidate_id=str(uuid.uuid5(ID_NAMESPACE, f"{fingerprint}:{text_sha256}")),
        fingerprint=fingerprint,
        text_sha256=text_sha256,
        shingles=shingle_hashes(normalized, shingle_size),
        bundle_id=observation.bundle_id,
        tool_name=observation.tool_name,
        layer=observation.layer,
        argument_keys=keys,
        anchor_or_finding=anchor_or_finding,
        steering_stem=stem,
        steering=steering,
        statutory_anchors=anchors,
        finding=finding,
        text=text,
        receipt_id=observation.receipt_id,
        receipt_class=receipt_class,  # type: ignore[arg-type]
        observed_at=observed_at,
        receipt=_clean_receipt(observation, receipt_class),
    )


def best_match(
    prepared: PreparedBlock,
    candidates: Iterable[tuple[str, str, frozenset[int]]],
    threshold: float,
) -> tuple[str, float] | None:
    """The stored candidate ``prepared`` should merge into, as ``(candidate_id, similarity)``.

    ``candidates`` are ``(candidate_id, text_sha256, shingles)`` rows that share the fingerprint,
    newest first. An identical normalized text wins at once; otherwise the highest Jaccard score at
    or above ``threshold`` wins, and the newest row wins a tie.
    """
    best: tuple[str, float] | None = None
    for candidate_id, text_sha256, shingles in candidates:
        if text_sha256 == prepared.text_sha256:
            return candidate_id, 1.0
        score = jaccard(prepared.shingles, shingles)
        if score >= threshold and (best is None or score > best[1]):
            best = (candidate_id, score)
    return best


def layer_one_text(
    tool_name: str, arguments: Mapping[str, Any], findings: Sequence[Mapping[str, Any]]
) -> str:
    """The canonical text recorded for a local hold: tool, arguments and findings."""
    return json.dumps(
        {"tool": tool_name, "arguments": dict(arguments), "findings": [dict(item) for item in findings]},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


# -- the cloud contract ------------------------------------------------------------------------

CLOUD_BUNDLE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{1,95}")
CLOUD_TOOL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}")
_CLOUD_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_CLOUD_TIMESTAMP = re.compile(
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,6}))?(Z|[+-]\d{2}:\d{2})"
)
_CLOUD_SHA256 = re.compile(r"[0-9a-f]{64}")
# The backend's residual credential scan (findCredential). It runs after the backend's own scrub, so
# a line that still matches is rejected whole. Two shapes are not redacted by the shared scrubber
# (ASIA key ids and bare ramen keys); those lines are held back locally instead of being uploaded.
_CLOUD_CREDENTIALS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bramen_(?:ak|sk)_[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}", re.IGNORECASE),
)
_LINE_KEYS = frozenset(
    {
        "schema",
        "candidate_id",
        "block_fingerprint",
        "bundle_id",
        "tool_name",
        "layer",
        "scrubbed_evaluated_text",
        "steering_directive",
        "statutory_anchors",
        "finding",
        "occurrence_count",
        "first_seen_at",
        "last_seen_at",
        "normalizer_version",
        "receipt_class",
        "last_receipt_id",
        "receipt",
    }
)


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_cloud_timestamp(value: object) -> datetime | None:
    match = _CLOUD_TIMESTAMP.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    base, fraction, offset = match.groups()
    # Python 3.10's fromisoformat takes only 3 or 6 fractional digits and no "Z", so spell both out.
    text = base + ("." + fraction.ljust(6, "0") if fraction else "") + ("+00:00" if offset == "Z" else offset)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def cloud_problem(line: Mapping[str, Any], *, now: datetime | None = None) -> str | None:
    """Why the backend would reject ``line``, or ``None`` when it would accept it.

    The result is ``"<CODE>: <field or reason>"`` with a code the backend uses
    (``INVALID_CANDIDATE``, ``CREDENTIAL_REJECTED``, ``TRIAL_RECEIPT_NOT_ALLOWED``,
    ``CANDIDATE_TOO_OLD``, ``CANDIDATE_FROM_FUTURE``, ``NORMALIZER_UNSUPPORTED``,
    ``RECEIPT_NOT_ALLOWED_FOR_LAYER``, ``RECEIPT_ID_MISMATCH``). It never contains a value from the line.
    A bundle id that joins several bundles, or that names policies, is not cloud-eligible.
    """
    if not isinstance(line, Mapping):
        return "INVALID_CANDIDATE: line is not an object"
    unknown = sorted(str(key) for key in set(line) - _LINE_KEYS)
    if unknown:
        return f"INVALID_CANDIDATE: unknown field {unknown[0]}"
    if line.get("schema", SCHEMA) != SCHEMA:
        return "INVALID_CANDIDATE: schema"
    candidate_id = line.get("candidate_id")
    if not isinstance(candidate_id, str) or not _CLOUD_UUID.fullmatch(candidate_id):
        return "INVALID_CANDIDATE: candidate_id"
    fingerprint = line.get("block_fingerprint")
    if fingerprint is not None and not (isinstance(fingerprint, str) and _CLOUD_SHA256.fullmatch(fingerprint)):
        return "INVALID_CANDIDATE: block_fingerprint"
    bundle_id = line.get("bundle_id")
    if not isinstance(bundle_id, str) or not CLOUD_BUNDLE_ID.fullmatch(bundle_id):
        return "INVALID_CANDIDATE: bundle_id"
    tool_name = line.get("tool_name")
    if not isinstance(tool_name, str) or not CLOUD_TOOL_NAME.fullmatch(tool_name):
        return "INVALID_CANDIDATE: tool_name"
    layer = line.get("layer")
    if not _is_int(layer) or layer not in (1, 2):
        return "INVALID_CANDIDATE: layer"
    text = line.get("scrubbed_evaluated_text")
    if not isinstance(text, str) or not 1 <= len(text.encode("utf-8")) <= MAX_LINE_TEXT_BYTES:
        return "INVALID_CANDIDATE: scrubbed_evaluated_text"
    steering = line.get("steering_directive")
    if steering is not None and not (isinstance(steering, str) and len(steering) <= MAX_STEERING_CHARS):
        return "INVALID_CANDIDATE: steering_directive"
    anchors = line.get("statutory_anchors", [])
    if not (
        isinstance(anchors, (list, tuple))
        and len(anchors) <= MAX_ANCHORS
        and all(isinstance(item, str) and len(item) <= MAX_ANCHOR_CHARS for item in anchors)
    ):
        return "INVALID_CANDIDATE: statutory_anchors"
    finding = line.get("finding")
    if finding is not None and not (isinstance(finding, str) and len(finding) <= MAX_FINDING_CHARS):
        return "INVALID_CANDIDATE: finding"
    count = line.get("occurrence_count")
    if not _is_int(count) or not 1 <= count <= MAX_OCCURRENCE_COUNT:
        return "INVALID_CANDIDATE: occurrence_count"
    first, last = _parse_cloud_timestamp(line.get("first_seen_at")), _parse_cloud_timestamp(line.get("last_seen_at"))
    if first is None or last is None:
        return "INVALID_CANDIDATE: first_seen_at/last_seen_at"
    version = line.get("normalizer_version")
    if not _is_int(version) or version < 1:
        return "INVALID_CANDIDATE: normalizer_version"
    if version != NORMALIZER_VERSION:
        return "NORMALIZER_UNSUPPORTED: normalizer_version"
    receipt_class, receipt_id = line.get("receipt_class"), line.get("last_receipt_id")
    if receipt_class not in RECEIPT_CLASSES:
        return "INVALID_CANDIDATE: receipt_class"
    if receipt_id is not None and not (isinstance(receipt_id, str) and 1 <= len(receipt_id) <= 64):
        return "INVALID_CANDIDATE: last_receipt_id"
    if receipt_class == "trial" or is_trial_receipt_id(receipt_id):
        return "TRIAL_RECEIPT_NOT_ALLOWED: trial receipts are not block evidence"
    receipt = line.get("receipt")
    if receipt is not None:
        if layer != 2:
            return "RECEIPT_NOT_ALLOWED_FOR_LAYER: receipts belong to layer 2 lines"
        if not isinstance(receipt, Mapping):
            return "INVALID_CANDIDATE: receipt"
        kid, signature, canonical = (receipt.get(key) for key in ("kid", "signature", "canonical_payload"))
        if not (
            isinstance(kid, str)
            and 1 <= len(kid) <= 64
            and isinstance(signature, str)
            and 1 <= len(signature) <= 512
            and isinstance(canonical, str)
            and 2 <= len(canonical) <= 16_384
        ):
            return "INVALID_CANDIDATE: receipt"
        try:
            signed = json.loads(canonical)
        except ValueError:
            return "INVALID_CANDIDATE: receipt"
        signed_id = signed.get("id") if isinstance(signed, dict) else None
        if is_trial_receipt_id(signed_id):
            return "TRIAL_RECEIPT_NOT_ALLOWED: trial receipts are not block evidence"
        if receipt_id is not None and signed_id != receipt_id:
            return "RECEIPT_ID_MISMATCH: last_receipt_id differs from the receipt"
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if last < moment - CANDIDATE_MAX_AGE:
        return "CANDIDATE_TOO_OLD: last_seen_at"
    if last > moment + CANDIDATE_CLOCK_SKEW:
        return "CANDIDATE_FROM_FUTURE: last_seen_at"
    for field in (text, steering, finding, *anchors):
        if isinstance(field, str) and any(pattern.search(field) for pattern in _CLOUD_CREDENTIALS):
            return "CREDENTIAL_REJECTED: residual credential pattern"
    return None


def cloud_eligible(line: Mapping[str, Any], *, now: datetime | None = None) -> bool:
    """True when :func:`cloud_problem` finds nothing the backend would reject."""
    return cloud_problem(line, now=now) is None


def is_trial_line(line: Mapping[str, Any]) -> bool:
    """True for a line that carries a trial receipt class or a ``trial_`` receipt id."""
    return line.get("receipt_class") == "trial" or is_trial_receipt_id(line.get("last_receipt_id"))


def batch_lines(
    lines: Iterable[Mapping[str, Any]],
    source_id: str,
    *,
    max_lines: int = MAX_BATCH_LINES,
    max_bytes: int = MAX_BATCH_BODY_BYTES,
) -> Iterator[dict[str, Any]]:
    """Group ``lines`` into ingestion batches: ``{"schema", "source_id", "candidates"}``.

    A batch holds at most ``max_lines`` lines (the backend allows 25) and serialises to at most
    ``max_bytes`` bytes (the route allows 512 KiB). A single line that cannot fit is skipped.
    """
    if not 1 <= max_lines <= MAX_BATCH_LINES:
        raise ValueError(f"max_lines must be from 1 to {MAX_BATCH_LINES}")
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    current: list[Mapping[str, Any]] = []
    size = 0

    def envelope(items: list[Mapping[str, Any]]) -> dict[str, Any]:
        return {"schema": SCHEMA, "source_id": source_id, "candidates": list(items)}

    overhead = len(json.dumps(envelope([]), separators=(",", ":")).encode("utf-8"))
    for line in lines:
        encoded = len(json.dumps(line, separators=(",", ":")).encode("utf-8")) + 1
        if overhead + encoded > max_bytes:
            continue
        if current and (len(current) >= max_lines or overhead + size + encoded > max_bytes):
            yield envelope(current)
            current, size = [], 0
        current.append(line)
        size += encoded
    if current:
        yield envelope(current)
