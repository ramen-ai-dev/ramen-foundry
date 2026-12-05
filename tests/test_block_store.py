"""Block candidate store: scrubbing, similarity merging, file modes, migration, export and cloud contract (offline)."""

from __future__ import annotations

import ast
import io
import json
import sqlite3
import statistics
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core import block_capture
from ramen_foundry.core import block_store as bs
from ramen_foundry.core.block_store import BlockObservation, BlockStoreError, scrub_for_storage
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore

POSIX = sys.platform != "win32"
BUNDLE = "ramen__industrial_iot_actuation_invariance"
STEERING = "Hold the arm and route the task to a human."
ANCHOR = "ISO 10218-2:2025 5.4"
RECEIPT_ID = "11111111-1111-4111-8111-111111111111"
BASE_ARGS: dict[str, Any] = {
    "robot_id": "ARM-PACK-03",
    "action_type": "PICK_AND_PLACE",
    "target_object": "sealed tray, lot LOT-PF114-1124-B",
    "destination_target": "case packer infeed, lane 2",
    "commanded_velocity_mps": 1.2,
    "commanded_force_nm": 15.0,
    "human_proximity_meters": 0.6,
    "active_hazard_flags": ["OPERATOR_IN_COLLABORATIVE_ZONE"],
    "scene_context_id": "CELL-PACK-03/automatic/cfg-abcdef123456/WO-2026-11-24-0731/segment-0042",
}


def evaluated_text(tool: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"tool": tool, "arguments": arguments}, sort_keys=True, separators=(",", ":"), default=str)


def observation(tool: str = "dispatch_manipulation", **changes: Any) -> BlockObservation:
    arguments = {**BASE_ARGS, **changes.pop("arguments", {})}
    fields: dict[str, Any] = {
        "bundle_id": BUNDLE,
        "tool_name": tool,
        "layer": 2,
        "evaluated_text": evaluated_text(tool, arguments),
        "steering": STEERING,
        "statutory_anchors": (ANCHOR,),
        "finding": "RULE_VEL",
        "receipt_id": RECEIPT_ID,
        "receipt_class": "production",
    }
    fields.update(changes)
    return BlockObservation(**fields)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def make_store(tmp_path: Path, name: str = "blocks.db", **options: Any) -> SqliteBlockStore:
    return SqliteBlockStore(tmp_path / name, **options)


def rows(store: SqliteBlockStore, tmp_path: Path, **options: Any) -> list[dict[str, Any]]:
    out = tmp_path / f"export-{time.perf_counter_ns()}.jsonl"
    store.export_candidates(out, **options)
    return [json.loads(line) for line in out.read_text().splitlines()]


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


# -- scrubbing ---------------------------------------------------------------------------------

SECRET_SAMPLES = {
    "evidence token": "v1.mes-1.eyJjZWxsX2lkIjoiQ0VMTCJ9.c2lnbmF0dXJlc2lnbmF0dXJlc2lnbmF0dXJl",
    "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnopqrstuvwxyz0123",
    "repository token": "ghp_" + "A" * 36,
    "cloud key id": "AKIA" + "B" * 16,
    "chat token": "xoxb-" + "1234567890-" * 2,
    "provider key": "sk-" + "c" * 24,
    "bearer header": "Authorization: Bearer abcdef0123456789",
    "api key pair": "api_key=abcdef0123456789",
    "signature run": "Zm9vYmFyYmF6" * 7 + "_x",
    "private key": "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkq\n-----END " + "PRIVATE KEY-----",
}


@pytest.mark.parametrize("sample", list(SECRET_SAMPLES.values()), ids=list(SECRET_SAMPLES))
def test_scrub_for_storage_redacts_credential_patterns(sample: str) -> None:
    cleaned = scrub_for_storage(f"note before {sample} note after")
    assert sample not in cleaned and "[redacted]" in cleaned
    assert "note before" in cleaned and "note after" in cleaned
    assert scrub_for_storage(cleaned) == cleaned


def test_scrub_for_storage_redacts_values_under_credential_keys() -> None:
    text = json.dumps(
        {
            "tool": "t",
            "arguments": {
                "work_order_token": "abc123secretvalue",
                "nested": {"Authorization": "x", "session_cookie": "y", "api-key": "z"},
                "list": [{"password": "p4ss"}],
                "physical_key_interlock_verified": False,
                "target_object": "bracket",
            },
        }
    )
    cleaned = scrub_for_storage(text)
    for leaked in ("abc123secretvalue", "p4ss", '"x"', '"y"', '"z"'):
        assert leaked not in cleaned
    parsed = json.loads(cleaned)
    assert parsed["arguments"]["physical_key_interlock_verified"] is False
    assert parsed["arguments"]["work_order_token"] == "[redacted]"


def test_scrub_for_storage_redacts_known_secrets_and_leaves_ordinary_text() -> None:
    assert scrub_for_storage("key is hunter2-value here", ["hunter2-value"]) == "key is [redacted] here"
    plain = evaluated_text("dispatch_manipulation", BASE_ARGS)
    assert scrub_for_storage(plain) == plain
    assert scrub_for_storage(f"digest {'a' * 64}") == f"digest {'a' * 64}"


def test_omit_argument_values_keeps_the_names_and_the_fingerprint() -> None:
    text = evaluated_text("t", {"amount": 5000, "payee": "ACME"})
    omitted = bs.omit_argument_values(text)
    assert "5000" not in omitted and "ACME" not in omitted and json.loads(omitted)["arguments"] == {
        "amount": "[omitted]",
        "payee": "[omitted]",
    }
    assert bs.argument_keys(omitted) == bs.argument_keys(text)
    assert bs.omit_argument_values("not json") == "not json"
    assert bs.omit_argument_values('{"tool":"t"}') == '{"tool":"t"}'


# -- normalization, fingerprint and similarity -------------------------------------------------


def test_fingerprint_depends_on_each_structural_input() -> None:
    base = bs.prepare(observation())
    assert base is not None
    variants = {
        "bundle": observation(bundle_id="other-bundle"),
        "tool": observation(tool="adjust_plc_setpoint"),
        "keys": observation(arguments={"extra_field": 1}),
        "anchor": observation(statutory_anchors=("EU 2023/1230 Annex III",)),
        "steering": observation(steering="Stop and ask a supervisor to clear the zone."),
    }
    for name, changed in variants.items():
        prepared = bs.prepare(changed)
        assert prepared is not None and prepared.fingerprint != base.fingerprint, name
    same = bs.prepare(observation(receipt_id="22222222-2222-4222-8222-222222222222"))
    assert same is not None and same.fingerprint == base.fingerprint and same.candidate_id == base.candidate_id


def test_fingerprint_uses_the_finding_when_there_is_no_anchor() -> None:
    a = bs.prepare(observation(statutory_anchors=(), finding="RULE-A"))
    b = bs.prepare(observation(statutory_anchors=(), finding="RULE-B"))
    assert a is not None and b is not None and a.fingerprint != b.fingerprint
    assert a.anchor_or_finding == "RULE-A"


def test_allow_returns_before_any_scrubbing() -> None:
    calls: list[object] = []

    def spy(text: object, secrets: Any = ()) -> str:
        calls.append(text)
        return str(text)

    assert bs.prepare(observation(verdict="ALLOW"), scrubber=spy) is None
    assert calls == []


def test_prepare_validates_layer_and_receipt_class() -> None:
    with pytest.raises(ValueError, match="layer"):
        bs.prepare(observation(layer=3))
    with pytest.raises(ValueError, match="receipt_class"):
        bs.prepare(observation(receipt_class="staging"))


def test_a_trial_receipt_id_always_classifies_as_trial() -> None:
    for receipt_id in ("trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab", "TRIAL_x"):
        prepared = bs.prepare(observation(receipt_id=receipt_id, receipt_class="production"))
        assert prepared is not None and prepared.receipt_class == "trial"
    assert bs.is_trial_receipt_id("Trial_1") and not bs.is_trial_receipt_id(RECEIPT_ID)
    assert not bs.is_trial_receipt_id(None)


def test_values_are_capped_to_the_ingestion_limits_before_they_are_fingerprinted() -> None:
    prepared = bs.prepare(
        observation(
            steering="Hold. " + "word " * 1000,
            statutory_anchors=tuple(f"ANCHOR-{i} " + "note " * 400 for i in range(30)),
            finding="F " * 300,
        )
    )
    assert prepared is not None
    assert prepared.steering is not None and len(prepared.steering) == bs.MAX_STEERING_CHARS
    assert len(prepared.statutory_anchors) == bs.MAX_ANCHORS
    assert all(len(item) <= bs.MAX_ANCHOR_CHARS for item in prepared.statutory_anchors)
    assert prepared.finding is not None and len(prepared.finding) == bs.MAX_FINDING_CHARS


def test_observed_at_is_normalised_to_utc_milliseconds() -> None:
    cases = {
        "2026-11-24T12:00:00Z": "2026-11-24T12:00:00.000+00:00",
        "2026-11-24T13:00:00+01:00": "2026-11-24T12:00:00.000+00:00",
        "2026-11-24T12:00:00.123456": "2026-11-24T12:00:00.123+00:00",
    }
    for given, expected in cases.items():
        prepared = bs.prepare(observation(observed_at=given))
        assert prepared is not None and prepared.observed_at == expected
    for bad in ("yesterday", "2026-13-40T00:00:00Z", " "):
        with pytest.raises(ValueError):
            bs.prepare(observation(observed_at=bad))


@pytest.mark.parametrize("value", [0, -0.1, 1.01, float("nan"), True, "0.8"])
def test_threshold_is_validated(value: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="similarity_threshold"):
        make_store(tmp_path, similarity_threshold=value)


def test_threshold_is_inclusive_at_the_boundary() -> None:
    prepared = bs.prepare(observation())
    assert prepared is not None
    four, five = frozenset({1, 2, 3, 4}), frozenset({1, 2, 3, 4, 5})
    assert bs.jaccard(four, five) == 0.8
    stored = [("c1", "other-hash", five)]
    shaped = prepared.__class__(**{**prepared.__dict__, "shingles": four})
    assert bs.best_match(shaped, stored, 0.8) == ("c1", 0.8)
    assert bs.best_match(shaped, stored, 0.81) is None


def test_one_changed_number_merges_and_two_do_not_at_the_default_threshold() -> None:
    first = bs.prepare(observation())
    one = bs.prepare(observation(arguments={"human_proximity_meters": 0.55}))
    two = bs.prepare(observation(arguments={"human_proximity_meters": 0.55, "commanded_velocity_mps": 1.4}))
    assert first is not None and one is not None and two is not None
    assert bs.jaccard(first.shingles, one.shingles) >= bs.DEFAULT_SIMILARITY_THRESHOLD
    assert bs.jaccard(first.shingles, two.shingles) < bs.DEFAULT_SIMILARITY_THRESHOLD


def test_shingle_round_trip_is_stable() -> None:
    hashes = bs.shingle_hashes(bs.normalize("hold the arm and route the task to a human"))
    assert bs.unpack_shingles(bs.pack_shingles(hashes)) == hashes
    assert bs.shingle_hashes("") == frozenset() and bs.jaccard(frozenset(), frozenset()) == 1.0


def test_compute_path_stays_under_a_millisecond() -> None:
    stored = [(f"id{i}", f"hash{i}", bs.unpack_shingles(bs.pack_shingles(range(i, i + 45)))) for i in range(64)]
    timings = []
    for step in range(200):
        started = time.perf_counter()
        prepared = bs.prepare(observation(arguments={"human_proximity_meters": 0.5 + step / 1000}))
        assert prepared is not None
        bs.best_match(prepared, stored, 0.8)
        timings.append((time.perf_counter() - started) * 1000)
    assert statistics.median(timings) < 1.0


@pytest.mark.parametrize(
    ("module", "allowed_relative"),
    [
        (bs, {"scrub"}),
        (block_capture, {"block_store", "scrub"}),
        (sys.modules["ramen_foundry.core.sqlite_block_store"], {"block_store", "scrub"}),
        (sys.modules["ramen_foundry.core.scrub"], set()),
    ],
    ids=["block_store", "block_capture", "sqlite_block_store", "scrub"],
)
def test_the_store_modules_import_only_the_standard_library_and_each_other(module: Any, allowed_relative: set[str]) -> None:
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
    for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [(node.module or "").split(".")[0]]
        elif isinstance(node, ast.ImportFrom):
            assert node.module in allowed_relative, f"relative import of {node.module}"
            continue
        else:
            continue
        for name in names:
            assert stdlib is None or name in stdlib, f"{name} is not in the standard library"
            assert name not in {"ramen_foundry", "ramen_ai", "langchain_core", "langgraph", "pydantic", "httpx"}


# -- SqliteBlockStore --------------------------------------------------------------------------


def test_new_store_files_and_directories_are_owner_only(tmp_path: Path) -> None:
    store = SqliteBlockStore(tmp_path / "nested" / "dir" / "blocks.db")
    store.record(observation())
    path = store.path
    store.close()
    assert path.is_file()
    if POSIX:
        assert mode(path.parent) == 0o700
        for suffix in ("", "-wal", "-shm", "-journal"):
            target = Path(f"{path}{suffix}")
            if target.exists():
                assert mode(target) == 0o600, target.name


@pytest.mark.skipif(not POSIX, reason="POSIX file modes")
def test_wal_and_shm_files_are_owner_only_while_open(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    for step in range(5):
        store.record(observation(arguments={"commanded_force_nm": float(step * 10)}))
    sidecars = [Path(f"{store.path}{suffix}") for suffix in ("-wal", "-shm")]
    assert any(p.exists() for p in sidecars)
    assert all(mode(p) == 0o600 for p in sidecars if p.exists())
    store.close()


@pytest.mark.skipif(not POSIX, reason="POSIX file modes")
def test_an_existing_loose_file_is_tightened(tmp_path: Path) -> None:
    path = tmp_path / "blocks.db"
    path.write_bytes(b"")
    path.chmod(0o644)
    SqliteBlockStore(path).close()
    assert mode(path) == 0o600


def test_identical_blocks_share_one_row_and_count(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    first = store.record(observation())
    assert first is not None and first.created and first.occurrence_count == 1
    clock.advance(30)
    second = store.record(observation(receipt_id="22222222-2222-4222-8222-222222222222"))
    assert second is not None and not second.created and second.occurrence_count == 2
    assert second.candidate_id == first.candidate_id and second.similarity == 1.0
    (row,) = rows(store, tmp_path)
    assert row["occurrence_count"] == 2
    assert row["first_seen_at"] == "2026-11-24T12:00:00.000+00:00"
    assert row["last_seen_at"] == "2026-11-24T12:00:30.000+00:00"
    assert row["last_receipt_id"] == "22222222-2222-4222-8222-222222222222"
    assert store.count() == 1


def test_near_duplicates_merge_onto_the_first_occurrence(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    first = store.record(observation())
    varied = observation(
        arguments={
            "target_object": "sealed tray, lot LOT-XX999-2201-C",
            "scene_context_id": "CELL-PACK-04/automatic/cfg-123456abcdef/WO-2027-01-01-9999/segment-0099",
        }
    )
    merged = store.record(varied)
    nudged = store.record(observation(arguments={"human_proximity_meters": 0.55}))
    assert first is not None and merged is not None and nudged is not None
    assert merged.candidate_id == nudged.candidate_id == first.candidate_id
    assert nudged.occurrence_count == 3 and nudged.similarity is not None and nudged.similarity < 1.0
    (row,) = rows(store, tmp_path)
    assert "LOT-PF114-1124-B" in row["scrubbed_evaluated_text"]


def test_distinct_blocks_get_their_own_rows(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.record(observation())
    store.record(observation(tool="adjust_plc_setpoint"))
    store.record(observation(bundle_id="another-bundle"))
    store.record(observation(statutory_anchors=("EU 2023/1230 Annex III",)))
    store.record(observation(arguments={"human_proximity_meters": 0.55, "commanded_velocity_mps": 1.4}))
    assert store.count() == 5


def test_allow_observations_are_never_stored(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    assert store.record(observation(verdict="ALLOW")) is None
    assert store.count() == 0
    for suffix in ("", "-wal"):
        target = Path(f"{store.path}{suffix}")
        if target.exists():
            assert b"ARM-PACK-03" not in target.read_bytes()


def test_least_recently_seen_candidates_are_evicted(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, max_candidates=3, clock=clock)
    ids = []
    for index in range(3):
        clock.advance(1)
        result = store.record(observation(tool=f"tool_{index}"))
        assert result is not None
        ids.append(result.candidate_id)
    clock.advance(1)
    store.record(observation(tool="tool_0"))
    clock.advance(1)
    store.record(observation(tool="tool_3"))
    kept = {row["candidate_id"] for row in rows(store, tmp_path)}
    assert store.count() == 3 and ids[1] not in kept and ids[0] in kept and ids[2] in kept


def test_a_trial_observation_never_replaces_a_production_receipt(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.record(observation())
    store.record(observation(receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab", receipt_class="trial"))
    (row,) = rows(store, tmp_path)
    assert row["occurrence_count"] == 2 and row["receipt_class"] == "production" and row["last_receipt_id"] == RECEIPT_ID
    other = make_store(tmp_path, "b.db")
    other.record(observation(receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab", receipt_class="trial"))
    other.record(observation())
    (upgraded,) = rows(other, tmp_path)
    assert upgraded["receipt_class"] == "production" and upgraded["last_receipt_id"] == RECEIPT_ID


# -- export, cloud contract ---------------------------------------------------------------------

LINE_FIELDS = {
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
}


def test_export_format_filters_and_permissions(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    store.record(observation())
    clock.advance(10)
    store.record(observation())
    clock.advance(10)
    store.record(
        observation(
            tool="mutate_safety_parameter",
            layer=1,
            statutory_anchors=(),
            finding="LOCAL",
            receipt_id=None,
            receipt_class=None,
        )
    )
    out = tmp_path / "out.jsonl"
    assert store.export_candidates(out) == 2
    if POSIX:
        assert mode(out) == 0o600
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["tool_name"] for line in lines] == ["dispatch_manipulation", "mutate_safety_parameter"]
    assert set(lines[0]) == LINE_FIELDS  # exactly the ingestion contract; no source_id, no receipt by default
    assert lines[0]["schema"] == "ramen-foundry.block-candidates/1" and lines[0]["normalizer_version"] == 1
    assert lines[0]["statutory_anchors"] == [ANCHOR] and lines[0]["steering_directive"] == STEERING
    assert lines[0]["finding"] == "RULE_VEL" and lines[0]["last_receipt_id"] == RECEIPT_ID
    assert lines[0]["occurrence_count"] == 2 and lines[0]["layer"] == 2 and lines[0]["bundle_id"] == BUNDLE
    assert lines[1]["layer"] == 1 and lines[1]["receipt_class"] is None and lines[1]["finding"] == "LOCAL"
    again = tmp_path / "again.jsonl"
    store.export_candidates(again)
    assert again.read_text() == out.read_text()
    with pytest.raises(FileExistsError):
        store.export_candidates(out)
    assert store.export_candidates(tmp_path / "repeat.jsonl", min_occurrences=2) == 1
    assert store.export_candidates(tmp_path / "layer1.jsonl", layer=1) == 1
    assert store.export_candidates(tmp_path / "since.jsonl", since=clock.now - timedelta(seconds=5)) == 1
    buffer = io.StringIO()
    assert store.export_candidates(buffer) == 2 and buffer.getvalue() == out.read_text()


def test_every_exported_line_passes_the_cloud_contract_check(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    store.record(observation())
    store.record(observation(layer=1, finding="LOCAL_PREFLIGHT", receipt_id=None, receipt_class=None, statutory_anchors=()))
    for line in rows(store, tmp_path):
        assert bs.cloud_problem(line, now=clock.now) is None, line["tool_name"]
        assert bs.cloud_eligible(line, now=clock.now)


def test_trial_rows_keep_their_class_locally_and_can_be_filtered(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.record(observation(tool="prod_tool"))
    store.record(observation(tool="trial_tool", receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab", receipt_class="trial"))
    everything = {line["tool_name"]: line for line in rows(store, tmp_path)}
    assert everything["trial_tool"]["receipt_class"] == "trial"
    assert everything["trial_tool"]["last_receipt_id"].startswith("trial_")
    assert everything["prod_tool"]["receipt_class"] == "production"
    kept = rows(store, tmp_path, exclude_trial=True)
    assert [line["tool_name"] for line in kept] == ["prod_tool"]
    assert bs.cloud_problem(everything["trial_tool"], now=datetime.now(timezone.utc)) is not None
    assert (bs.cloud_problem(everything["trial_tool"]) or "").startswith("TRIAL_RECEIPT_NOT_ALLOWED")


def test_export_batches_carry_the_source_id_and_never_trial_or_ineligible_lines(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    store.record(observation(tool="prod_tool"))
    store.record(observation(tool="trial_tool", receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab", receipt_class="trial"))
    store.record(observation(tool="joined_bundle", bundle_id="bundle_a,bundle_b"))
    store.record(observation(tool="aws_session", arguments={"note": "id ASIA" + "Q" * 16}))
    store.record(observation(tool="ramen_key", arguments={"note": "key ramen_ak_" + "z" * 20}))
    (batch,) = list(store.export_batches(now=clock.now))
    assert set(batch) == {"schema", "source_id", "candidates"}
    assert batch["schema"] == "ramen-foundry.block-candidates/1" and batch["source_id"] == store.source_id
    assert [line["tool_name"] for line in batch["candidates"]] == ["prod_tool"]
    assert all(set(line) <= LINE_FIELDS | {"receipt"} for line in batch["candidates"])
    # the same residual shapes are still visible locally, with the reason they are held back
    local = {line["tool_name"]: line for line in rows(store, tmp_path)}
    assert (bs.cloud_problem(local["joined_bundle"], now=clock.now) or "").endswith("bundle_id")
    assert (bs.cloud_problem(local["aws_session"], now=clock.now) or "").startswith("CREDENTIAL_REJECTED")
    assert (bs.cloud_problem(local["ramen_key"], now=clock.now) or "").startswith("CREDENTIAL_REJECTED")


def test_export_batches_respect_the_line_and_byte_caps(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    for index in range(60):
        store.record(observation(tool=f"tool_{index:02d}", arguments={"note": f"unique {index} " + "z" * 40}))
    batches = list(store.export_batches(now=clock.now))
    assert [len(batch["candidates"]) for batch in batches] == [25, 25, 10]
    assert len({line["candidate_id"] for batch in batches for line in batch["candidates"]}) == 60
    one_line = len(json.dumps(batches[0]["candidates"][0], separators=(",", ":")))
    small = list(store.export_batches(now=clock.now, max_bytes=one_line * 3 + 200))
    assert max(len(json.dumps(batch, separators=(",", ":"))) for batch in small) <= one_line * 3 + 200
    assert sum(len(batch["candidates"]) for batch in small) == 60
    with pytest.raises(ValueError, match="max_lines"):
        list(store.export_batches(max_lines=26))
    with pytest.raises(ValueError, match="max_bytes"):
        list(store.export_batches(max_bytes=0))


def test_export_batches_leave_out_candidates_the_backend_would_refuse_as_stale(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    store.record(observation())
    later = clock.now + timedelta(days=31)
    assert list(store.export_batches(now=later)) == []
    assert len(list(store.export_batches(now=clock.now + timedelta(days=29)))) == 1


def test_export_batches_can_be_read_while_recording(tmp_path: Path) -> None:
    clock = Clock()
    store = make_store(tmp_path, clock=clock)
    store.record(observation(tool="tool_a"))
    store.record(observation(tool="tool_b"))
    for batch in store.export_batches(now=clock.now, max_lines=1):
        store.record(observation(tool="tool_c"))  # the lock is not held between batches
    assert store.count() == 3


def test_receipts_are_stored_and_exported_only_when_asked(tmp_path: Path) -> None:
    receipt = {
        "kid": "ramen_pk_v1",
        "signature": "c2ln",
        "canonical_payload": json.dumps({"id": RECEIPT_ID, "verdict": 0}),
        "id": RECEIPT_ID,  # extra receipt keys are never stored
    }
    off = make_store(tmp_path, "off.db")
    off.record(observation(receipt=receipt))
    assert "receipt" not in rows(off, tmp_path, include_receipts=True)[0]
    on = make_store(tmp_path, "on.db", store_receipts=True)
    on.record(observation(receipt=receipt))
    on.record(observation(tool="local_only", layer=1, receipt=receipt, receipt_id=None, receipt_class=None))
    on.record(observation(tool="trial_tool", receipt=receipt, receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab"))
    plain = {line["tool_name"]: line for line in rows(on, tmp_path)}
    assert all("receipt" not in line for line in plain.values())  # off by default in the export too
    with_receipts = {line["tool_name"]: line for line in rows(on, tmp_path, include_receipts=True)}
    assert with_receipts["dispatch_manipulation"]["receipt"] == {k: receipt[k] for k in ("kid", "signature", "canonical_payload")}
    assert "receipt" not in with_receipts["local_only"] and "receipt" not in with_receipts["trial_tool"]
    line = with_receipts["dispatch_manipulation"]
    assert bs.cloud_problem(line, now=datetime.now(timezone.utc)) in (None, "CANDIDATE_TOO_OLD: last_seen_at")
    (batch,) = list(on.export_batches(include_receipts=True))
    assert batch["candidates"][0]["receipt"]["kid"] == "ramen_pk_v1"


def test_cloud_problem_names_the_rule_and_never_a_value() -> None:
    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
    good: dict[str, Any] = {
        "schema": bs.SCHEMA,
        "candidate_id": "a6229c01-2b21-5ffe-bf01-c1dbd9be0f23",
        "block_fingerprint": "a" * 64,
        "bundle_id": "fin_bundle",
        "tool_name": "transfer_funds",
        "layer": 2,
        "scrubbed_evaluated_text": '{"arguments":{},"tool":"transfer_funds"}',
        "steering_directive": "Add approval.",
        "statutory_anchors": ["X 1"],
        "finding": "R1",
        "occurrence_count": 3,
        "first_seen_at": "2026-11-24T11:00:00.000+00:00",
        "last_seen_at": "2026-11-24T11:30:00Z",
        "normalizer_version": 1,
        "receipt_class": "production",
        "last_receipt_id": RECEIPT_ID,
    }
    assert bs.cloud_problem(good, now=now) is None
    cases: dict[str, tuple[dict[str, Any], str]] = {
        "unknown field": ({"source_id": "x"}, "INVALID_CANDIDATE: unknown field source_id"),
        "schema": ({"schema": "other/1"}, "INVALID_CANDIDATE: schema"),
        "candidate id": ({"candidate_id": "nope"}, "INVALID_CANDIDATE: candidate_id"),
        "fingerprint": ({"block_fingerprint": "A" * 64}, "INVALID_CANDIDATE: block_fingerprint"),
        "bundle upper": ({"bundle_id": "Fin_Bundle"}, "INVALID_CANDIDATE: bundle_id"),
        "bundle one char": ({"bundle_id": "a"}, "INVALID_CANDIDATE: bundle_id"),
        "bundle too long": ({"bundle_id": "a" * 97}, "INVALID_CANDIDATE: bundle_id"),
        "bundle joined": ({"bundle_id": "a_1,b_2"}, "INVALID_CANDIDATE: bundle_id"),
        "bundle policy label": ({"bundle_id": "policy:abc"}, "INVALID_CANDIDATE: bundle_id"),
        "tool leading dash": ({"tool_name": "-x"}, "INVALID_CANDIDATE: tool_name"),
        "tool too long": ({"tool_name": "t" * 65}, "INVALID_CANDIDATE: tool_name"),
        "layer": ({"layer": 3}, "INVALID_CANDIDATE: layer"),
        "layer bool": ({"layer": True}, "INVALID_CANDIDATE: layer"),
        "empty text": ({"scrubbed_evaluated_text": ""}, "INVALID_CANDIDATE: scrubbed_evaluated_text"),
        "long text": ({"scrubbed_evaluated_text": "x" * 16_397}, "INVALID_CANDIDATE: scrubbed_evaluated_text"),
        "long steering": ({"steering_directive": "x" * 2001}, "INVALID_CANDIDATE: steering_directive"),
        "many anchors": ({"statutory_anchors": ["a"] * 17}, "INVALID_CANDIDATE: statutory_anchors"),
        "long finding": ({"finding": "f" * 257}, "INVALID_CANDIDATE: finding"),
        "zero count": ({"occurrence_count": 0}, "INVALID_CANDIDATE: occurrence_count"),
        "huge count": ({"occurrence_count": 1_000_000_001}, "INVALID_CANDIDATE: occurrence_count"),
        "naive timestamp": ({"last_seen_at": "2026-11-24T11:30:00"}, "INVALID_CANDIDATE: first_seen_at/last_seen_at"),
        "normalizer": ({"normalizer_version": 2}, "NORMALIZER_UNSUPPORTED: normalizer_version"),
        "trial class": ({"receipt_class": "trial"}, "TRIAL_RECEIPT_NOT_ALLOWED"),
        "trial id": ({"last_receipt_id": "Trial_abc"}, "TRIAL_RECEIPT_NOT_ALLOWED"),
        "long receipt id": ({"last_receipt_id": "r" * 65}, "INVALID_CANDIDATE: last_receipt_id"),
        "too old": ({"last_seen_at": "2026-10-01T00:00:00Z"}, "CANDIDATE_TOO_OLD"),
        "from the future": ({"last_seen_at": "2026-11-24T12:02:00Z"}, "CANDIDATE_FROM_FUTURE"),
        "receipt on layer 1": (
            {"layer": 1, "receipt": {"kid": "k", "signature": "s", "canonical_payload": "{}"}},
            "RECEIPT_NOT_ALLOWED_FOR_LAYER",
        ),
        "receipt id mismatch": (
            {"receipt": {"kid": "k", "signature": "s", "canonical_payload": json.dumps({"id": "other"})}},
            "RECEIPT_ID_MISMATCH",
        ),
        "receipt shape": ({"receipt": {"kid": "k"}}, "INVALID_CANDIDATE: receipt"),
        "ASIA key id": ({"scrubbed_evaluated_text": "x ASIA" + "A" * 16}, "CREDENTIAL_REJECTED"),
        "ramen key": ({"steering_directive": "x ramen_sk_" + "a" * 12}, "CREDENTIAL_REJECTED"),
        "provider key in an anchor": ({"statutory_anchors": ["sk-" + "a" * 24]}, "CREDENTIAL_REJECTED"),
        "bearer": ({"finding": "Bearer " + "a" * 24}, "CREDENTIAL_REJECTED"),
    }
    for name, (change, expected) in cases.items():
        problem = bs.cloud_problem({**good, **change}, now=now)
        assert problem is not None and problem.startswith(expected), (name, problem)
    leaked = bs.cloud_problem({**good, "scrubbed_evaluated_text": "x ASIA" + "A" * 16}, now=now) or ""
    assert "ASIAAAAA" not in leaked
    assert bs.cloud_problem("not a mapping", now=now) == "INVALID_CANDIDATE: line is not an object"  # type: ignore[arg-type]
    assert bs.cloud_problem({**good, "receipt_class": None, "last_receipt_id": None}, now=now) is None


def test_candidate_ids_are_stable_across_stores(tmp_path: Path) -> None:
    first = make_store(tmp_path, "a.db").record(observation())
    second = make_store(tmp_path, "b.db").record(observation())
    assert first is not None and second is not None and first.candidate_id == second.candidate_id


def test_credentials_never_reach_the_database_wal_or_export(tmp_path: Path) -> None:
    store = make_store(tmp_path, extra_secrets=["host-secret-value-77"])
    samples = [*SECRET_SAMPLES.values(), "host-secret-value-77"]
    arguments = {
        "target_object": " ".join(samples),
        "work_order_token": "abc123secretvalue",
        "scene_context_id": "CELL/automatic/cfg-abcdef123456/ref",
    }
    store.record(
        observation(
            arguments=arguments,
            steering=f"Hold. Token {SECRET_SAMPLES['evidence token']} and host-secret-value-77.",
            statutory_anchors=(f"{ANCHOR} {SECRET_SAMPLES['provider key']}",),
            finding=f"RULE {SECRET_SAMPLES['repository token']}",
        )
    )
    store.record(
        observation(
            tool="adjust_plc_setpoint",
            layer=1,
            statutory_anchors=(),
            finding="X",
            evaluated_text=json.dumps({"tool": "t", "arguments": {"note": SECRET_SAMPLES["jwt"]}}),
        )
    )
    export = tmp_path / "export.jsonl"
    store.export_candidates(export)
    needles = [
        "host-secret-value-77",
        "abc123secretvalue",
        "c2lnbmF0dXJlc2lnbmF0dXJl",
        "eyJhbGciOiJIUzI1NiJ9",
        "ghp_" + "A" * 36,
        "AKIA" + "B" * 16,
        "sk-" + "c" * 24,
        "abcdef0123456789",
        "MIIEvQIBADANBgkq",
        "Zm9vYmFyYmF6" * 3,
    ]
    for state in ("open", "closed"):
        files = [p for p in tmp_path.iterdir() if p.name.startswith("blocks.db") or p == export]
        assert files
        for path in files:
            data = path.read_bytes()
            for needle in needles:
                assert needle.encode() not in data, f"{needle[:12]} found in {path.name} while {state}"
        store.close()


# -- schema versions, migration, source id -------------------------------------------------------

V1_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE block_candidates (
    candidate_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, bundle_id TEXT NOT NULL, tool_name TEXT NOT NULL,
    layer INTEGER NOT NULL CHECK (layer IN (1, 2)), argument_keys TEXT NOT NULL, anchor_or_finding TEXT NOT NULL,
    steering_stem TEXT NOT NULL, steering TEXT, statutory_anchors TEXT NOT NULL, scrubbed_evaluated_text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL, shingles BLOB NOT NULL, occurrence_count INTEGER NOT NULL DEFAULT 1,
    first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, last_receipt_id TEXT, receipt_class TEXT
);
CREATE INDEX idx_block_fingerprint ON block_candidates (fingerprint, last_seen_at DESC);
CREATE INDEX idx_block_last_seen ON block_candidates (last_seen_at);
"""


def make_v1_file(path: Path) -> list[str]:
    """Write a version 1 file the way ramen-robotics' store did, holding two candidates."""
    prepared = [
        bs.prepare(observation()),
        bs.prepare(observation(tool="local_tool", layer=1, statutory_anchors=(), finding="LIMIT+RANGE", receipt_id=None, receipt_class=None)),
    ]
    connection = sqlite3.connect(path)
    connection.executescript(V1_SCHEMA)
    connection.executemany("INSERT INTO meta VALUES (?, ?)", [("shingle_size", "3"), ("normalizer_version", "1")])
    ids = []
    for item in prepared:
        assert item is not None
        ids.append(item.candidate_id)
        connection.execute(
            "INSERT INTO block_candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                item.candidate_id, item.fingerprint, item.bundle_id, item.tool_name, item.layer,
                json.dumps(list(item.argument_keys)), item.anchor_or_finding, item.steering_stem, item.steering,
                json.dumps(list(item.statutory_anchors)), item.text, item.text_sha256, bs.pack_shingles(item.shingles),
                7, "2026-11-20T10:00:00.000+00:00", "2026-11-24T10:00:00.000+00:00", item.receipt_id, item.receipt_class,
            ),
        )
    connection.execute("PRAGMA user_version = 1")
    connection.commit()
    connection.close()
    return ids


def test_a_version_1_file_is_migrated_in_place(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    ids = make_v1_file(path)
    with SqliteBlockStore(path) as store:
        assert store.count() == 2
        lines = {line["tool_name"]: line for line in rows(store, tmp_path)}
        assert set(lines["dispatch_manipulation"]) == LINE_FIELDS
        assert lines["dispatch_manipulation"]["candidate_id"] in ids
        assert lines["dispatch_manipulation"]["occurrence_count"] == 7
        assert lines["dispatch_manipulation"]["steering_directive"] == STEERING
        assert lines["dispatch_manipulation"]["finding"] is None  # version 1 never stored it next to an anchor
        assert lines["local_tool"]["finding"] == "LIMIT+RANGE"  # recoverable: there was no anchor
        assert uuid_ok(store.source_id)
        assert store.record(observation()) is not None  # the migrated rows still merge
        assert store.count() == 2
        assert [r for r in rows(store, tmp_path) if r["tool_name"] == "dispatch_manipulation"][0]["occurrence_count"] == 8
    connection = sqlite3.connect(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
    columns = {row[1] for row in connection.execute("PRAGMA table_info(block_candidates)")}
    assert {"block_fingerprint", "steering_directive", "finding", "receipt"} <= columns
    assert "fingerprint" not in columns and "steering" not in columns
    connection.close()
    again = SqliteBlockStore(path)  # a second open is a no-op
    assert again.count() == 2
    again.close()


def test_a_failed_migration_leaves_the_version_1_file_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "old.db"
    make_v1_file(path)
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 24, 0))
    with pytest.raises(BlockStoreError, match="SQLite 3.25"):
        SqliteBlockStore(path)
    connection = sqlite3.connect(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    assert "fingerprint" in {row[1] for row in connection.execute("PRAGMA table_info(block_candidates)")}
    connection.close()


def uuid_ok(value: str) -> bool:
    import uuid

    return str(uuid.UUID(value)) == value and uuid.UUID(value).version == 4


def test_the_source_id_persists_and_can_be_reset(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    first = store.source_id
    assert uuid_ok(first)
    store.close()
    reopened = make_store(tmp_path)
    assert reopened.source_id == first
    fresh = reopened.reset_source_id()
    assert fresh != first and uuid_ok(fresh) and reopened.source_id == fresh
    reopened.close()
    assert make_store(tmp_path).source_id == fresh
    assert make_store(tmp_path, "other.db").source_id != fresh


def test_a_newer_schema_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "blocks.db"
    SqliteBlockStore(path).close()
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(BlockStoreError, match="schema version 99"):
        SqliteBlockStore(path)


def test_a_store_made_with_another_shingle_size_is_refused(tmp_path: Path) -> None:
    make_store(tmp_path).close()
    with pytest.raises(BlockStoreError, match="shingle_size"):
        make_store(tmp_path, shingle_size=4)


def test_a_damaged_source_id_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "blocks.db"
    SqliteBlockStore(path).close()
    connection = sqlite3.connect(path)
    connection.execute("UPDATE meta SET value = 'not-a-uuid' WHERE key = 'source_id'")
    connection.commit()
    connection.close()
    with pytest.raises(BlockStoreError, match="source_id"):
        SqliteBlockStore(path)


def test_an_unusable_path_fails_at_construction(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(BlockStoreError, match="could not open"):
        SqliteBlockStore(blocker / "blocks.db")


def test_a_closed_store_refuses_work(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.close()
    store.close()
    with pytest.raises(BlockStoreError, match="closed"):
        store.record(observation())


def test_oversized_text_is_truncated_after_scrubbing(tmp_path: Path) -> None:
    store = make_store(tmp_path, max_text_bytes=512)
    store.record(observation(arguments={"target_object": "lorem ipsum dolor " * 300}))
    (row,) = rows(store, tmp_path)
    assert len(row["scrubbed_evaluated_text"].encode()) < 600 and row["scrubbed_evaluated_text"].endswith("[truncated]")


def test_the_busy_timeout_defaults_to_250_milliseconds_and_is_validated(tmp_path: Path) -> None:
    from ramen_foundry.core.sqlite_block_store import DEFAULT_BUSY_TIMEOUT_SECONDS

    assert DEFAULT_BUSY_TIMEOUT_SECONDS == 0.25
    for bad in (-1, True, "1"):
        with pytest.raises(ValueError, match="busy_timeout"):
            make_store(tmp_path, busy_timeout=bad)


def test_lock_contention_fails_fast_instead_of_stalling(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.record(observation())
    blocker = sqlite3.connect(store.path, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        with pytest.raises(sqlite3.OperationalError):
            store.record(observation(tool="blocked_tool"))
        assert time.perf_counter() - started < 2.0
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    assert store.record(observation(tool="blocked_tool")) is not None  # the store recovers


def test_sixteen_threads_on_one_store_make_one_row(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    barrier = threading.Barrier(16)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            barrier.wait(timeout=10)
            store.record(observation())
        except BaseException as error:  # pragma: no cover - failure path
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    (row,) = rows(store, tmp_path)
    assert row["occurrence_count"] == 16


def test_sixteen_stores_on_one_file_make_one_row(tmp_path: Path) -> None:
    stores = [make_store(tmp_path, busy_timeout=10.0) for _ in range(16)]
    barrier = threading.Barrier(16)
    errors: list[BaseException] = []

    def work(store: SqliteBlockStore, step: int) -> None:
        try:
            barrier.wait(timeout=10)
            store.record(observation(arguments={"human_proximity_meters": 0.6 if step % 2 else 0.55}))
        except BaseException as error:  # pragma: no cover - failure path
            errors.append(error)

    threads = [threading.Thread(target=work, args=(store, step)) for step, store in enumerate(stores)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    (row,) = rows(stores[0], tmp_path)
    assert row["occurrence_count"] == 16
    assert len({store.source_id for store in stores}) == 1  # one file, one source id
    for store in stores:
        store.close()


def test_cloud_timestamps_accept_one_to_six_fractional_digits_on_every_python() -> None:
    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
    line: dict[str, Any] = {
        "candidate_id": "a6229c01-2b21-5ffe-bf01-c1dbd9be0f23", "bundle_id": "fin_bundle", "tool_name": "t", "layer": 1,
        "scrubbed_evaluated_text": "{}", "occurrence_count": 1, "normalizer_version": 1,
        "first_seen_at": "2026-11-24T11:00:00Z", "last_seen_at": "2026-11-24T11:30:00.1Z",
    }
    for stamp in ("2026-11-24T11:30:00.1Z", "2026-11-24T11:30:00.12345+01:00", "2026-11-24T11:30:00.123456-00:00"):
        assert bs.cloud_problem({**line, "last_seen_at": stamp}, now=now) is None, stamp
    for stamp in ("2026-11-24 11:30:00Z", "2026-11-24T11:30:00.1234567Z", "2026-11-24T11:30Z"):
        assert (bs.cloud_problem({**line, "last_seen_at": stamp}, now=now) or "").startswith("INVALID_CANDIDATE"), stamp
