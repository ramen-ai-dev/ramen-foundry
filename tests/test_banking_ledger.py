"""SqliteBankingLedger: permissions, exact arithmetic, the rolling window, single-use callbacks and the two-phase commit."""
from __future__ import annotations

import os
import sqlite3
import stat
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from ramen_foundry.fintech import (
    ApprovalUnavailable,
    BankingLedger,
    DuplicateRequest,
    LedgerError,
    SqliteBankingLedger,
    SqliteClaimsLedger,
    StaleSnapshot,
)
from ramen_foundry.fintech._sqlite import SqliteLedgerBase
from tests.banking_fixtures import (
    ACCOUNT,
    BANK,
    BENEFICIARY,
    CALLBACK,
    COOLING,
    MODEL,
    NAME,
    NUMBER,
    OTHER_BANK,
    ROUTING,
    make_banking_ledger,
    parsed_notice,
    parsed_wire,
    stamp,
)


def mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_it_satisfies_the_protocol_and_hydrates_exact_figures_from_history(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    assert isinstance(ledger, BankingLedger) and isinstance(ledger, SqliteLedgerBase)
    snap = ledger.wire_snapshot(parsed_wire())
    assert snap.beneficiary is not None and (snap.beneficiary.beneficiary_name, snap.beneficiary.routing_number, snap.beneficiary.account_number) == (NAME, ROUTING, NUMBER)
    assert snap.corridor is not None and snap.corridor.per_wire_limit_usd == Decimal(50_000) and snap.corridor.dual_control_threshold_usd == Decimal(20_000)
    assert snap.window_total_usd == Decimal(30_000) and snap.window_count == 1 and snap.callback is None
    assert snap.synced_through is not None and not snap.duplicate_request
    ledger.close()


def test_files_are_owner_only_and_the_journal_mode_is_wal(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "bank"
    ledger = SqliteBankingLedger(root / "banking.db")
    ledger.put_model(MODEL, registered_by="model risk")
    assert mode(root) == 0o700
    for suffix in ("", "-wal", "-shm"):
        target = Path(f"{root / 'banking.db'}{suffix}")
        if target.exists():
            assert mode(target) == 0o600, suffix
    ledger.close()
    check = sqlite3.connect(str(root / "banking.db"))
    assert check.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    check.close()


def test_money_is_stored_as_text_and_summed_exactly(tmp_path: Path) -> None:
    ledger = SqliteBankingLedger(tmp_path / "b.db")
    ledger.put_corridor(ACCOUNT, BANK, per_wire_limit_usd="1.0", daily_limit_usd="1.0", dual_control_threshold_usd="1.0", source="s")
    ledger.put_beneficiary(BENEFICIARY, account_id=ACCOUNT, bank_code=BANK, beneficiary_name=NAME, routing_number=ROUTING, account_number=NUMBER)
    ledger.record_wire("A", beneficiary_id=BENEFICIARY, amount_usd=0.1)
    ledger.record_wire("B", beneficiary_id=BENEFICIARY, amount_usd=0.2)
    assert ledger.wire_snapshot(parsed_wire()).window_total_usd == Decimal("0.3")  # binary floats would give 0.30000000000000004
    ledger.close()
    raw = sqlite3.connect(str(tmp_path / "b.db"))
    assert sorted(row[0] for row in raw.execute("SELECT amount_usd FROM wires")) == ["0.1", "0.2"]
    assert raw.execute("SELECT typeof(amount_usd) FROM wires").fetchone()[0] == "text"
    raw.close()


def test_the_rolling_window_counts_the_corridor_inside_the_window_and_only_open_pending_and_paid(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, history=False)
    ledger.record_wire("IN-1", beneficiary_id=BENEFICIARY, amount_usd=1_000, timestamp_utc=stamp(-timedelta(hours=23)))
    ledger.record_wire("IN-2", beneficiary_id=BENEFICIARY, amount_usd=2_000, status="pending")
    ledger.record_wire("OLD", beneficiary_id=BENEFICIARY, amount_usd=4_000, timestamp_utc=stamp(-timedelta(hours=25)))
    assert ledger.wire_snapshot(parsed_wire()).window_total_usd == Decimal(3_000)
    assert ledger.wire_snapshot(parsed_wire(), window_hours=48).window_total_usd == Decimal(7_000)
    assert ledger.wire_snapshot(parsed_wire(), window_hours=1).window_total_usd == Decimal(2_000)
    # Another corridor (a different bank code) has its own window.
    ledger.put_beneficiary("BEN-B", account_id=ACCOUNT, bank_code=OTHER_BANK, beneficiary_name="n", routing_number="r", account_number="a")
    assert ledger.wire_snapshot(parsed_wire(beneficiary_id="BEN-B")).window_total_usd == Decimal(0)
    with pytest.raises(ValueError):
        ledger.wire_snapshot(parsed_wire(), window_hours=0)
    with pytest.raises(ValueError):
        ledger.wire_snapshot(parsed_wire(), window_hours=True)  # type: ignore[arg-type]
    ledger.close()


def test_the_window_follows_the_ledger_clock(tmp_path: Path) -> None:
    later = datetime.now(timezone.utc) + timedelta(hours=30)
    ledger = make_banking_ledger(tmp_path, clock=lambda: later)
    assert ledger.wire_snapshot(parsed_wire()).window_total_usd == Decimal(0)  # the 2-hour-old wire is 32 hours old by then
    ledger.close()


def test_a_missing_record_is_missing_not_zero(tmp_path: Path) -> None:
    ledger = SqliteBankingLedger(tmp_path / "empty.db")
    snap = ledger.wire_snapshot(parsed_wire())
    assert snap.beneficiary is None and snap.corridor is None and snap.synced_through is None and snap.window_total_usd == 0
    assert ledger.notice_snapshot(parsed_notice()).model is None
    ledger.close()


def test_identifiers_compare_ignoring_case_and_space(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    snap = ledger.wire_snapshot(parsed_wire(beneficiary_id=" ben-1 "))
    assert snap.beneficiary is not None and snap.corridor is not None and snap.window_count == 1
    assert ledger.notice_snapshot(parsed_notice(model_hash=MODEL.upper())).model is not None
    ledger.close()


def test_a_backfilled_wire_needs_a_beneficiary_and_a_unique_id(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    with pytest.raises(LedgerError):
        ledger.record_wire("X", beneficiary_id="NOBODY", amount_usd=1)
    with pytest.raises(DuplicateRequest):
        ledger.record_wire("HIST-1", beneficiary_id=BENEFICIARY, amount_usd=1)
    with pytest.raises(ValueError):
        ledger.record_wire("Y", beneficiary_id=BENEFICIARY, amount_usd=1, status="void")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.record_wire("Z", beneficiary_id=BENEFICIARY, amount_usd=0)
    ledger.close()


def test_loading_validates_what_it_stores(tmp_path: Path) -> None:
    ledger = SqliteBankingLedger(tmp_path / "v.db")
    for bad in ("", "  ", None):
        with pytest.raises(ValueError):
            ledger.put_model(bad, registered_by="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.put_corridor(ACCOUNT, BANK, per_wire_limit_usd=0, daily_limit_usd=1, dual_control_threshold_usd=1, source="s")
    with pytest.raises(ValueError):
        ledger.put_corridor(ACCOUNT, BANK, per_wire_limit_usd=1, daily_limit_usd=1, dual_control_threshold_usd=-1, source="s")
    with pytest.raises(ValueError):
        ledger.put_beneficiary("B", account_id="a", bank_code="b", beneficiary_name="n", routing_number="r", account_number="a", cooling_off_until="soon")
    with pytest.raises(ValueError):
        ledger.record_callback("T", beneficiary_id="B", amount_usd=float("nan"), verified_by="x")
    ledger.close()


def test_reserve_records_a_pending_wire_uses_the_callback_and_refuses_a_stale_snapshot(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_wire(amount_usd=25_000, callback_token=CALLBACK)
    snap = ledger.wire_snapshot(request)
    assert snap.callback is not None and snap.callback.consumed_by is None and snap.callback.bound_amount_usd == Decimal(25_000)
    record = ledger.reserve_wire(request, snap, receipt_id="r", payload_hash="h", consume_token=CALLBACK)
    assert record.status == "pending" and record.amount_usd == Decimal(25_000) and record.receipt_id == "r" and record.bank_code == BANK
    after = ledger.wire_snapshot(parsed_wire(request_id="NEXT", callback_token=CALLBACK))
    assert after.window_total_usd == Decimal(55_000) and after.callback is not None and after.callback.consumed_by == "WIRE-1"
    with pytest.raises(StaleSnapshot):
        ledger.reserve_wire(parsed_wire(request_id="NEXT"), snap, receipt_id=None, payload_hash=None, consume_token=None)
    assert ledger.get_wire("NEXT") is None
    ledger.close()


def test_a_duplicate_request_id_is_refused(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_wire()
    ledger.reserve_wire(request, ledger.wire_snapshot(request), receipt_id=None, payload_hash=None, consume_token=None)
    again = ledger.wire_snapshot(request)
    assert again.duplicate_request
    with pytest.raises(DuplicateRequest):
        ledger.reserve_wire(request, again, receipt_id=None, payload_hash=None, consume_token=None)
    ledger.close()


def test_a_used_callback_rolls_the_whole_reservation_back_and_void_releases_it(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    first = parsed_wire(amount_usd=25_000, callback_token=CALLBACK)
    ledger.reserve_wire(first, ledger.wire_snapshot(first), receipt_id="r", payload_hash="h", consume_token=CALLBACK)
    second = parsed_wire(request_id="SECOND", amount_usd=25_000, callback_token=CALLBACK)
    with pytest.raises(ApprovalUnavailable):
        ledger.reserve_wire(second, ledger.wire_snapshot(second), receipt_id="r", payload_hash="h", consume_token=CALLBACK)
    assert ledger.get_wire("SECOND") is None  # the insert was rolled back with the failed token
    ledger.finalize_wire("WIRE-1", status="void")
    released = ledger.get_callback(CALLBACK)
    assert released is not None and released.consumed_by is None
    assert ledger.wire_snapshot(parsed_wire()).window_total_usd == Decimal(30_000)  # a void wire stops counting
    ledger.close()


def test_a_token_that_is_unknown_cannot_be_consumed(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_wire()
    with pytest.raises(ApprovalUnavailable):
        ledger.reserve_wire(request, ledger.wire_snapshot(request), receipt_id=None, payload_hash=None, consume_token="NOPE")
    assert ledger.get_wire("WIRE-1") is None
    ledger.close()


def test_finalize_moves_only_a_pending_wire_to_paid_or_void(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_wire()
    ledger.reserve_wire(request, ledger.wire_snapshot(request), receipt_id=None, payload_hash=None, consume_token=None)
    paid = ledger.finalize_wire("WIRE-1", status="paid", execution_ref="REF")
    assert paid.status == "paid" and paid.execution_ref == "REF"
    with pytest.raises(LedgerError):
        ledger.finalize_wire("WIRE-1", status="void")
    with pytest.raises(LedgerError):
        ledger.finalize_wire("MISSING", status="paid")
    with pytest.raises(ValueError):
        ledger.finalize_wire("WIRE-1", status="open")  # type: ignore[arg-type]
    ledger.close()


def test_re_recording_a_callback_makes_it_unused_again(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_wire(amount_usd=25_000, callback_token=CALLBACK)
    ledger.reserve_wire(request, ledger.wire_snapshot(request), receipt_id=None, payload_hash=None, consume_token=CALLBACK)
    ledger.record_callback(CALLBACK, beneficiary_id=BENEFICIARY, amount_usd=25_000, verified_by="callback desk")
    callback = ledger.get_callback(CALLBACK)
    assert callback is not None and callback.consumed_by is None and callback.verified_out_of_band
    assert ledger.get_callback("UNKNOWN") is None
    ledger.close()


def test_notices_are_reserved_once_and_finalized(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    request = parsed_notice()
    snap = ledger.notice_snapshot(request)
    assert snap.model is not None and snap.model.registered_by == "model risk" and not snap.duplicate_request
    record = ledger.reserve_notice(request, snap, receipt_id="r", payload_hash="h")
    assert record.status == "pending" and record.reason_codes == ("LOW_BALANCE", "LONG_TERM") and record.application_id == "APP-1"
    with pytest.raises(StaleSnapshot):
        ledger.reserve_notice(parsed_notice(request_id="N2"), snap, receipt_id=None, payload_hash=None)
    again = ledger.notice_snapshot(request)
    assert again.duplicate_request
    with pytest.raises(DuplicateRequest):
        ledger.reserve_notice(request, again, receipt_id=None, payload_hash=None)
    issued = ledger.finalize_notice("NOTICE-1", status="issued", notice_ref="REF")
    assert issued.status == "issued" and issued.notice_ref == "REF" and ledger.get_notice("NOTICE-1") == issued
    with pytest.raises(LedgerError):
        ledger.finalize_notice("NOTICE-1", status="void")
    with pytest.raises(ValueError):
        ledger.finalize_notice("NOTICE-1", status="paid")  # type: ignore[arg-type]
    assert [item.request_id for item in ledger.notices()] == ["NOTICE-1"]
    ledger.close()


def test_every_write_raises_the_revision_and_a_read_does_not(tmp_path: Path) -> None:
    ledger = SqliteBankingLedger(tmp_path / "r.db")
    start = ledger.revision
    ledger.put_model(MODEL, registered_by="x")
    assert ledger.revision == start + 1
    ledger.wire_snapshot(parsed_wire())
    ledger.notice_snapshot(parsed_notice())
    assert ledger.revision == start + 1
    ledger.mark_synced("source")
    assert ledger.revision == start + 2
    assert ledger.ledger_id and ledger.path == tmp_path / "r.db"
    ledger.close()


def test_a_closed_ledger_and_a_foreign_file_are_refused(tmp_path: Path) -> None:
    ledger = SqliteBankingLedger(tmp_path / "x.db")
    ledger.close()
    with pytest.raises(LedgerError):
        ledger.wire_snapshot(parsed_wire())
    SqliteClaimsLedger(tmp_path / "claims.db").close()
    with pytest.raises(LedgerError):
        SqliteBankingLedger(tmp_path / "claims.db")


def test_the_ledger_id_is_stable_across_reopens(tmp_path: Path) -> None:
    first = SqliteBankingLedger(tmp_path / "id.db")
    ledger_id = first.ledger_id
    first.close()
    second = SqliteBankingLedger(tmp_path / "id.db")
    assert second.ledger_id == ledger_id
    second.close()


def test_a_cooling_off_beneficiary_keeps_its_timestamp(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    snap = ledger.wire_snapshot(parsed_wire(beneficiary_id=COOLING))
    assert snap.beneficiary is not None and snap.beneficiary.cooling_off_until is not None
    assert snap.beneficiary.cooling_off_until > snap.as_of
    ledger.close()


def test_concurrent_reservations_with_one_callback_succeed_exactly_once(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, busy_timeout=5.0)
    results: list[str] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        request = parsed_wire(request_id=f"C-{index}", amount_usd=25_000, callback_token=CALLBACK)
        while True:
            snap = ledger.wire_snapshot(request)
            try:
                ledger.reserve_wire(request, snap, receipt_id=None, payload_hash=None, consume_token=CALLBACK)
                outcome = "reserved"
            except StaleSnapshot:
                continue
            except ApprovalUnavailable:
                outcome = "used"
            with lock:
                results.append(outcome)
            return

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["reserved"] + ["used"] * 5
    assert len([item for item in ledger.wires() if item.request_id.startswith("C-")]) == 1
    ledger.close()
