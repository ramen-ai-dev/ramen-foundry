"""SqliteClaimsLedger: permissions, exact arithmetic, hydration from history and the two-phase commit."""
from __future__ import annotations

import os
import sqlite3
import stat
import threading
from decimal import Decimal
from pathlib import Path

import pytest

from ramen_foundry.fintech import (
    ApprovalUnavailable,
    ClaimsLedger,
    DuplicateRequest,
    LedgerError,
    SqliteClaimsLedger,
    SqliteSpendLedger,
    StaleSnapshot,
    parse_claim_request,
)
from ramen_foundry.fintech._sqlite import SqliteLedgerBase
from tests.claims_fixtures import POLICY, TOKEN, UNIT, claim, make_claims_ledger, parsed


def mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_it_satisfies_the_protocol_and_hydrates_exact_figures_from_history(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    assert isinstance(ledger, ClaimsLedger) and isinstance(ledger, SqliteLedgerBase)
    snap = ledger.snapshot(parsed())
    assert snap.policy is not None and snap.policy.attributes == {"coverage_tier": "standard"}
    assert snap.unit_block is not None and snap.unit_block.unit_block_limit_usd == Decimal(150_000)
    assert snap.drawn_usd == Decimal(40_000) and snap.remaining_aggregate_usd == Decimal(460_000)
    assert snap.inspection is not None and snap.inspection.assessed_usd == Decimal(70_000) and snap.inspection.consumed_by is None
    assert snap.synced_through is not None and not snap.duplicate_request and snap.intake_dates == ()
    ledger.close()


def test_files_are_owner_only_and_the_journal_mode_is_wal(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "claims"
    ledger = SqliteClaimsLedger(root / "claims.db")
    ledger.put_unit_block(POLICY, UNIT, unit_block_limit_usd=1, deductible_usd=0, source="s")
    assert mode(root) == 0o700
    for suffix in ("", "-wal", "-shm"):
        target = Path(f"{root / 'claims.db'}{suffix}")
        if target.exists():
            assert mode(target) == 0o600, suffix
    ledger.close()
    check = sqlite3.connect(str(root / "claims.db"))
    assert check.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    check.close()


def test_money_is_stored_and_summed_exactly(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "c.db")
    ledger.put_policy(POLICY, status="ACTIVE", effective="2026-01-01", expiry="2026-12-31", confirmed_by="x", aggregate_limit_usd="1.0")
    ledger.record_claim("A", policy_id=POLICY, unit_block_id=UNIT, subject_id="s", amount_usd=0.1)
    ledger.record_claim("B", policy_id=POLICY, unit_block_id=UNIT, subject_id="s", amount_usd=0.2)
    snap = ledger.snapshot(parsed())
    assert snap.drawn_usd == Decimal("0.3") and snap.remaining_aggregate_usd == Decimal("0.7")  # floats would not
    ledger.close()


def test_the_aggregate_spans_unit_blocks_and_never_goes_negative(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    ledger.record_claim("OTHER", policy_id=POLICY, unit_block_id="UB-2", subject_id="s", amount_usd=100_000, status="pending")
    snap = ledger.snapshot(parsed())
    assert snap.drawn_usd == Decimal(40_000) and snap.remaining_aggregate_usd == Decimal(360_000)
    ledger.record_claim("HUGE", policy_id=POLICY, unit_block_id="UB-2", subject_id="s", amount_usd=900_000, status="open")
    assert ledger.snapshot(parsed()).remaining_aggregate_usd == Decimal(0)
    ledger.close()


def test_identifiers_compare_ignoring_case_and_space(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    snap = ledger.snapshot(parsed(policy_id=" pol-1 ", unit_block_id="ub-1", subject_id="SUBJECT-1"))
    assert snap.policy is not None and snap.unit_block is not None and snap.drawn_usd == Decimal(40_000)
    ledger.close()


def test_a_missing_record_is_missing_not_zero(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "empty.db")
    snap = ledger.snapshot(parsed())
    assert snap.policy is None and snap.unit_block is None and snap.inspection is None and snap.synced_through is None
    assert snap.drawn_usd == 0 and snap.remaining_aggregate_usd == 0
    ledger.close()


def test_endorsements_and_intake_records_are_read_per_policy_and_subject(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    ledger.put_endorsement("END-1", policy_id=POLICY, reference="written extension")
    ledger.record_intake(POLICY, "subject-1", "2026-08-04")
    ledger.record_intake(POLICY, "subject-1", "2026-08-05")
    snap = ledger.snapshot(parsed(endorsement_id="end-1"))
    assert snap.endorsement is not None and snap.endorsement.reference == "written extension"
    assert snap.intake_dates == ("2026-08-04", "2026-08-05")
    assert ledger.snapshot(parsed(endorsement_id="END-9")).endorsement is None
    assert ledger.snapshot(parsed(subject_id="subject-9")).intake_dates == ()
    ledger.close()


def test_reserve_records_a_pending_draw_uses_the_token_and_refuses_a_stale_snapshot(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    req = parsed()
    snap = ledger.snapshot(req)
    record = ledger.reserve(req, snap, receipt_id="r", payload_hash="h", consume_token=TOKEN)
    assert record.status == "pending" and record.amount_usd == Decimal(60_000) and record.receipt_id == "r" and record.tool == "confirm_eligibility"
    after = ledger.snapshot(parsed(request_id="NEXT"))
    assert after.drawn_usd == Decimal(100_000) and after.remaining_aggregate_usd == Decimal(400_000)
    assert after.inspection is not None and after.inspection.consumed_by == "CLM-REQ-1"
    with pytest.raises(StaleSnapshot):
        ledger.reserve(parsed(request_id="NEXT"), snap, receipt_id="r", payload_hash="h", consume_token=None)
    assert ledger.get_claim("NEXT") is None
    ledger.close()


def test_a_duplicate_request_id_is_refused(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    with pytest.raises(DuplicateRequest):
        ledger.record_claim("HIST-1", policy_id=POLICY, unit_block_id=UNIT, subject_id="s", amount_usd=1)
    req = parsed()
    ledger.reserve(req, ledger.snapshot(req), receipt_id=None, payload_hash=None, consume_token=None)
    again = ledger.snapshot(req)
    assert again.duplicate_request
    with pytest.raises(DuplicateRequest):
        ledger.reserve(req, again, receipt_id=None, payload_hash=None, consume_token=None)
    ledger.close()


def test_a_used_token_rolls_the_whole_reservation_back_and_void_releases_it(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    first = parsed()
    ledger.reserve(first, ledger.snapshot(first), receipt_id="r", payload_hash="h", consume_token=TOKEN)
    second = parsed(request_id="SECOND")
    with pytest.raises(ApprovalUnavailable):
        ledger.reserve(second, ledger.snapshot(second), receipt_id="r", payload_hash="h", consume_token=TOKEN)
    assert ledger.get_claim("SECOND") is None
    voided = ledger.finalize("CLM-REQ-1", status="void")
    assert voided.status == "void"
    assert ledger.snapshot(second).inspection.consumed_by is None  # type: ignore[union-attr]
    assert ledger.snapshot(second).drawn_usd == Decimal(40_000)
    ledger.close()


def test_finalize_marks_paid_once_and_only_a_pending_claim(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    req = parsed()
    ledger.reserve(req, ledger.snapshot(req), receipt_id="r", payload_hash="h", consume_token=TOKEN)
    done = ledger.finalize("CLM-REQ-1", status="paid", settlement_ref="REF-1")
    assert done.status == "paid" and done.settlement_ref == "REF-1"
    with pytest.raises(LedgerError):
        ledger.finalize("CLM-REQ-1", status="void")
    with pytest.raises(LedgerError):
        ledger.finalize("MISSING", status="paid")
    with pytest.raises(ValueError):
        ledger.finalize("CLM-REQ-1", status="open")  # type: ignore[arg-type]
    ledger.close()


def test_the_revision_rises_with_every_write(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "r.db")
    seen = [ledger.revision]
    ledger.put_unit_block(POLICY, UNIT, unit_block_limit_usd=1, deductible_usd=0, source="s")
    seen.append(ledger.revision)
    ledger.mark_synced("system")
    seen.append(ledger.revision)
    assert seen == sorted(set(seen)) and len(seen) == 3 and ledger.ledger_id
    ledger.close()


def test_loading_validates_what_the_caller_supplies(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "v.db")
    good = {"status": "ACTIVE", "effective": "2026-01-01", "expiry": "2026-12-31", "confirmed_by": "x", "aggregate_limit_usd": 1}
    for bad in (
        {"attributes": {"policy_system_record": 1}},
        {"attributes": {"x": [1]}},
        {"attributes": {"x": float("nan")}},
        {"effective": "01/01/2026"},
        {"aggregate_limit_usd": -1},
        {"status": " "},
    ):
        with pytest.raises((TypeError, ValueError)):
            ledger.put_policy(POLICY, **{**good, **bad})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.put_unit_block(POLICY, UNIT, unit_block_limit_usd=0, deductible_usd=0, source="s")
    with pytest.raises(ValueError):
        ledger.record_claim("X", policy_id=POLICY, unit_block_id=UNIT, subject_id="s", amount_usd=1, status="void")  # type: ignore[arg-type]
    ledger.close()


def test_closed_ledgers_newer_schemas_and_foreign_files_are_refused(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "a.db")
    ledger.close()
    with pytest.raises(LedgerError):
        ledger.snapshot(parsed())
    newer = tmp_path / "newer.db"
    SqliteClaimsLedger(newer).close()
    raw = sqlite3.connect(str(newer))
    raw.execute("PRAGMA user_version = 99")
    raw.close()
    with pytest.raises(LedgerError):
        SqliteClaimsLedger(newer)
    spend = tmp_path / "spend.db"
    SqliteSpendLedger(spend).close()
    with pytest.raises(LedgerError):  # a spend ledger file is not a claims ledger
        SqliteClaimsLedger(spend)
    with pytest.raises(LedgerError):
        SqliteClaimsLedger(tmp_path / "x" / ("y" * 5000) / "z.db")


def test_requests_refuse_unknown_keys_bad_values_and_reserved_fact_names() -> None:
    parse_claim_request(claim())
    for bad in (
        {"drawn_usd": 1},
        {"remaining_aggregate_usd": 1},
        {"tool": "release_payment"},
        {"date_of_loss": "2026-13-40"},
        {"date_of_loss": "yesterday"},
        {"approved_amount_usd": 0},
        {"approved_amount_usd": True},
        {"subject_id": " "},
        {"verified_file_findings": "x" * 2001},
        {"exclusion_facts": {"policy_system_record": 1}},
        {"exclusion_facts": {"a": [1]}},
        {"exclusion_facts": {"a": float("inf")}},
    ):
        with pytest.raises((TypeError, ValueError)):
            parse_claim_request(claim(**bad))
    with pytest.raises(ValueError):
        parse_claim_request({"request_id": "only"})
    assert parse_claim_request(claim(approved_amount_usd="60000.50")).approved_amount_usd == Decimal("60000.50")


def test_concurrent_writers_never_double_book_an_inspection(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path, busy_timeout=5.0)
    outcomes: list[str] = []

    def worker(name: str) -> None:
        req = parsed(request_id=name)
        for _ in range(20):
            snap = ledger.snapshot(req)
            if snap.inspection is not None and snap.inspection.consumed_by is not None:
                outcomes.append("used")
                return
            try:
                ledger.reserve(req, snap, receipt_id="r", payload_hash="h", consume_token=TOKEN)
            except StaleSnapshot:
                continue
            except ApprovalUnavailable:
                outcomes.append("used")
                return
            outcomes.append("reserved")
            return

    threads = [threading.Thread(target=worker, args=(f"W{index}",)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("reserved") == 1 and outcomes.count("used") == 5
    ledger.close()
