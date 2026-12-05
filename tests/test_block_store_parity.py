"""Bit-for-bit parity with the backend's block candidate golden vectors (offline).

``tests/golden/block-candidate-vectors.json`` is a byte-for-byte copy of
``ramen-ai-backend/packages/workers/19_memory-worker/tests/golden/block-candidate-vectors.json``
(backend commit 6e97b6b). The file was generated from the Python reference
(``ramen_robotics.gate.block_store`` and ``scrub``, ramen-robotics commit e871f73). The 19_memory-worker
TypeScript implementation checks the same file, so passing here proves Python <-> TypeScript parity.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core import block_store as bs
from ramen_foundry.core.scrub import scrub

VECTORS_PATH = Path(__file__).parent / "golden" / "block-candidate-vectors.json"
VECTORS_SHA256 = "ac1837eb53cf734d956f24848c2f3b19750e4e09952b079a217a52dfb11b4ec6"
BACKEND_COMMIT = "6e97b6b"
ROBOTICS_COMMIT = "e871f73"
BACKEND_COPY = (
    Path(__file__).resolve().parents[2]
    / "ramen-ai-backend/packages/workers/19_memory-worker/tests/golden/block-candidate-vectors.json"
)

VECTORS: dict[str, Any] = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
EXPECTED_COUNTS = {
    "scrub_for_storage": 27,
    "normalize": 14,
    "shingles": 6,
    "prepared": 8,
    "jaccard": 6,
    "blake2b_digest8": 19,
    "python_json_dumps": 5,
}


def test_the_vendored_file_is_the_pinned_byte_for_byte_copy() -> None:
    assert hashlib.sha256(VECTORS_PATH.read_bytes()).hexdigest() == VECTORS_SHA256
    provenance = VECTORS["provenance"]
    assert provenance["ramen_robotics_commit"] == ROBOTICS_COMMIT
    assert provenance["block_store_py_sha256"] == (
        "950558e09c6d9e879f3579a2427128275ea9c5a481e4806f3f8e6ec92d8c7202"
    )
    assert provenance["scrub_py_sha256"] == "82a8ba3106b5111a10fc27560a0e9d5b8c586ff5cc9e20fe2d38017477f1b583"
    assert BACKEND_COMMIT == "6e97b6b"


def test_the_vector_counts_total_85() -> None:
    counts = {name: len(VECTORS[name]) for name in EXPECTED_COUNTS}
    assert counts == EXPECTED_COUNTS
    assert sum(counts.values()) == 85


@pytest.mark.skipif(not os.environ.get("RAMEN_BACKEND_VECTORS") or not BACKEND_COPY.is_file(), reason="opt-in drift check")
def test_the_vendored_file_has_not_drifted_from_the_backend_copy() -> None:
    assert BACKEND_COPY.read_bytes() == VECTORS_PATH.read_bytes()


def test_the_pinned_constants_match_the_contract() -> None:
    constants = VECTORS["constants"]
    assert bs.SCHEMA == constants["wire_schema"] == "ramen-foundry.block-candidates/1"
    assert bs.LEGACY_SCHEMA == constants["legacy_local_schema"]
    assert str(bs.ID_NAMESPACE) == constants["candidate_id_namespace"] == "39b5abb8-7a62-58bf-b2f9-502e1ac3fbdf"
    # The namespace is the uuid5 of the legacy schema string, not of the wire schema string.
    assert uuid.uuid5(uuid.NAMESPACE_URL, constants["legacy_local_schema"]) == bs.ID_NAMESPACE
    assert uuid.uuid5(uuid.NAMESPACE_URL, constants["wire_schema"]) != bs.ID_NAMESPACE
    assert bs.NORMALIZER_VERSION == constants["normalizer_version"]
    assert bs.DEFAULT_SIMILARITY_THRESHOLD == constants["default_similarity_threshold"]
    assert bs.DEFAULT_SHINGLE_SIZE == constants["shingle_size"]
    assert bs.MAX_SHINGLE_TOKENS == constants["max_shingle_tokens"]
    assert bs.STEM_WORDS == constants["stem_words"]
    assert bs.DEFAULT_MAX_TEXT_BYTES == constants["default_max_text_bytes"]
    assert bs.TRUNCATED_MARKER == constants["truncated_marker"]


@pytest.mark.parametrize("vector", VECTORS["scrub_for_storage"], ids=lambda v: v["input"][:32])
def test_scrub_for_storage(vector: dict[str, Any]) -> None:
    assert bs.scrub_for_storage(vector["input"]) == vector["expected"]
    assert bs.scrub_for_storage(vector["expected"]) == vector["expected"]  # idempotent


@pytest.mark.parametrize("vector", VECTORS["normalize"], ids=lambda v: v["input"][:32])
def test_normalize(vector: dict[str, Any]) -> None:
    assert bs.normalize(vector["input"]) == vector["expected"]


@pytest.mark.parametrize("index", range(len(VECTORS["shingles"])))
def test_shingles(index: int) -> None:
    vector = VECTORS["shingles"][index]
    hashes = bs.shingle_hashes(vector["normalized"])
    assert len(hashes) == vector["count"]
    assert hashlib.sha256(bs.pack_shingles(hashes)).hexdigest() == vector["packed_sha256"]
    if vector["hashes"] is not None:  # the one large vector lists only its count and packed digest
        assert sorted(f"{item:016x}" for item in hashes) == sorted(vector["hashes"])


@pytest.mark.parametrize("index", range(len(VECTORS["prepared"])))
def test_prepare(index: int) -> None:
    vector = VECTORS["prepared"][index]
    given, expected = vector["input"], vector["expected"]
    prepared = bs.prepare(
        bs.BlockObservation(
            bundle_id=given["bundle_id"],
            tool_name=given["tool_name"],
            layer=given["layer"],
            evaluated_text=given["evaluated_text"],
            steering=given.get("steering"),
            statutory_anchors=tuple(given.get("statutory_anchors") or ()),
            finding=given.get("finding"),
        )
    )
    assert prepared is not None
    assert prepared.fingerprint == expected["block_fingerprint"]
    assert prepared.text_sha256 == expected["text_sha256"]
    assert list(prepared.argument_keys) == expected["argument_keys"]
    assert prepared.anchor_or_finding == expected["anchor_or_finding"]
    assert prepared.steering_stem == expected["steering_stem"]
    assert prepared.steering == expected["steering"]
    assert list(prepared.statutory_anchors) == expected["statutory_anchors"]
    assert prepared.text == expected["scrubbed_evaluated_text"]
    assert prepared.candidate_id == expected["candidate_id"]
    assert len(prepared.shingles) == expected["shingle_count"]
    assert hashlib.sha256(bs.pack_shingles(prepared.shingles)).hexdigest() == expected["packed_shingles_sha256"]
    if expected.get("shingles") is not None:
        assert sorted(f"{item:016x}" for item in prepared.shingles) == sorted(expected["shingles"])


@pytest.mark.parametrize("index", range(len(VECTORS["jaccard"])))
def test_jaccard(index: int) -> None:
    vector = VECTORS["jaccard"][index]
    left = bs.shingle_hashes(bs.normalize(vector["left"]))
    right = bs.shingle_hashes(bs.normalize(vector["right"]))
    assert bs.jaccard(left, right) == pytest.approx(vector["jaccard"], abs=1e-12)
    assert (bs.jaccard(left, right) >= bs.DEFAULT_SIMILARITY_THRESHOLD) is vector["merges_at_default_threshold"]


@pytest.mark.parametrize("vector", VECTORS["blake2b_digest8"], ids=lambda v: f"{len(v['hex']) // 2}-bytes")
def test_blake2b_digest8(vector: dict[str, str]) -> None:
    assert hashlib.blake2b(bytes.fromhex(vector["hex"]), digest_size=8).hexdigest() == vector["digest8"]


@pytest.mark.parametrize("index", range(len(VECTORS["python_json_dumps"])))
def test_the_fingerprint_payload_serialisation(index: int) -> None:
    vector = VECTORS["python_json_dumps"][index]
    dumped = json.dumps(vector["value"], sort_keys=True, separators=(",", ":"))
    assert dumped == vector["dumped"]
    assert hashlib.sha256(dumped.encode("utf-8")).hexdigest() == vector["sha256"]


def test_the_scrubber_module_is_the_one_the_vectors_pin() -> None:
    assert scrub("key sk-" + "a" * 20) == "key [redacted]"


def test_truncated_text_is_hashed_untruncated_as_the_contract_states() -> None:
    """PRD section 6: the Python store hashes the untruncated text; the backend hashes what it receives."""
    long_text = json.dumps({"arguments": {"note": "lorem ipsum dolor " * 2000}, "tool": "t"})
    prepared = bs.prepare(
        bs.BlockObservation(bundle_id="b1", tool_name="t", layer=2, evaluated_text=long_text, finding="F")
    )
    assert prepared is not None and prepared.text.endswith(bs.TRUNCATED_MARKER)
    scrubbed = bs.scrub_for_storage(long_text)
    assert len(scrubbed.encode()) > bs.DEFAULT_MAX_TEXT_BYTES
    assert prepared.text_sha256 == hashlib.sha256(bs.normalize(scrubbed).encode()).hexdigest()
    assert len(prepared.text.encode()) <= bs.MAX_LINE_TEXT_BYTES == 16_396
