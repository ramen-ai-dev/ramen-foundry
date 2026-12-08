"""SqliteSpendLedger: permissions, exact arithmetic, snapshots and the two-phase commit."""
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
    DuplicateRequest,
    LedgerError,
    SpendLedger,
    SqliteSpendLedger,
    StaleSnapshot,
    parse_payment_request,
)
from ramen_foundry.fintech._money import exact_float, to_decimal
from ramen_foundry.templates._money import exact_usd
from tests.fintech_fixtures import ACCOUNT, GROUP, PAYEE, make_ledger, parsed, request


def mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_it_satisfies_the_protocol_and_reads_a_seeded_snapshot(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    assert isinstance(ledger, SpendLedger)
    snap = ledger.snapshot(parsed())
    assert snap.vendor_group == GROUP and snap.vendor_exposure_usd == Decimal(21_000)
    assert snap.limits is not None and snap.limits.per_order_usd == Decimal(100_000)
    assert [item.clearance_id for item in snap.clearances] == ["BC-1"] and snap.clearances[0].balance_usd == Decimal(80_000)
    assert snap.invoice_prior_usd == 0 and snap.invoice_prior_count == 0 and not snap.duplicate_request
    assert snap.synced_through is not None
    ledger.close()


def test_files_are_owner_only_and_the_journal_mode_is_wal(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "ledger"
    ledger = SqliteSpendLedger(root / "spend.db")
    ledger.put_vendor(PAYEE, ACCOUNT, vendor_group=GROUP)
    assert mode(root) == 0o700
    for suffix in ("", "-wal", "-shm"):
        target = Path(f"{root / 'spend.db'}{suffix}")
        if target.exists():
            assert mode(target) == 0o600, suffix
    ledger.close()
    assert mode(root / "spend.db") == 0o600
    check = sqlite3.connect(str(root / "spend.db"))
    assert check.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    check.close()


def test_money_is_stored_and_summed_exactly(tmp_path: Path) -> None:
    ledger = SqliteSpendLedger(tmp_path / "l.db")
    ledger.put_vendor(PAYEE, ACCOUNT, vendor_group=GROUP)
    ledger.record_payment("P1", invoice_id="I", payee=PAYEE, payee_account=ACCOUNT, amount_usd=0.1)
    ledger.record_payment("P2", invoice_id="I", payee=PAYEE, payee_account=ACCOUNT, amount_usd=0.2)
    snap = ledger.snapshot(parsed())
    assert snap.vendor_exposure_usd == Decimal("0.3")  # binary floats would give 0.30000000000000004
    assert snap.vendor_exposure_usd <= Decimal("0.3")
    ledger.close()


def test_amount_helpers_match_the_0_3_0_reading_and_refuse_what_cannot_round_trip() -> None:
    for value in (0.1, 0.2, 1e16, 24_900.0, 0.30000000000000004):
        assert to_decimal(value) == exact_usd(value)
    assert exact_float(Decimal("24900.00")) == 24_900.0
    for bad in (Decimal("12345678901234567890.12"), Decimal("1E-400")):
        with pytest.raises(ValueError):
            exact_float(bad)
    for bad_input in (True, float("nan"), float("inf"), "x", None, [1]):
        with pytest.raises((TypeError, ValueError)):
            to_decimal(bad_input)


def test_a_duplicate_request_id_is_refused(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    with pytest.raises(DuplicateRequest):
        ledger.record_payment("HIST-1", invoice_id="I", payee=PAYEE, payee_account=ACCOUNT, amount_usd=1)
    snap = ledger.snapshot(parsed())
    ledger.reserve(parsed(), snap, clearance_id="BC-1", receipt_id="r", payload_hash="h")
    again = ledger.snapshot(parsed())
    assert again.duplicate_request
    with pytest.raises(DuplicateRequest):
        ledger.reserve(parsed(), again, clearance_id="BC-1", receipt_id="r", payload_hash="h")
    ledger.close()


def test_reserve_refuses_a_stale_snapshot_so_two_requests_cannot_both_spend(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    first, second = parsed(request_id="A"), parsed(request_id="B")
    snap_first, snap_second = ledger.snapshot(first), ledger.snapshot(second)
    ledger.reserve(first, snap_first, clearance_id="BC-1", receipt_id="r1", payload_hash="h1")
    with pytest.raises(StaleSnapshot):
        ledger.reserve(second, snap_second, clearance_id="BC-1", receipt_id="r2", payload_hash="h2")
    assert ledger.get_payment("B") is None
    ledger.close()


def test_reservations_reduce_the_hydrated_balance_and_void_releases_them(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    req = parsed(amount_usd=30_000)
    ledger.reserve(req, ledger.snapshot(req), clearance_id="BC-1", receipt_id="r", payload_hash="h")
    snap = ledger.snapshot(parsed(request_id="NEXT"))
    assert snap.clearances[0].balance_usd == Decimal(50_000)
    assert snap.vendor_exposure_usd == Decimal(51_000)
    ledger.finalize("REQ-1", status="void")
    snap = ledger.snapshot(parsed(request_id="NEXT"))
    assert snap.clearances[0].balance_usd == Decimal(80_000) and snap.vendor_exposure_usd == Decimal(21_000)
    paid_req = parsed(request_id="PAID", amount_usd=10_000)
    ledger.reserve(paid_req, ledger.snapshot(paid_req), clearance_id="BC-1", receipt_id="r", payload_hash="h")
    done = ledger.finalize("PAID", status="paid", execution_ref="X")
    assert done.status == "paid" and done.execution_ref == "X"
    with pytest.raises(LedgerError):
        ledger.finalize("PAID", status="void")  # only a pending payment can be finalized
    ledger.close()


def test_put_clearance_resets_the_spend_the_ledger_reserved(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    req = parsed(amount_usd=30_000)
    ledger.reserve(req, ledger.snapshot(req), clearance_id="BC-1", receipt_id="r", payload_hash="h")
    ledger.put_clearance(
        "BC-1", cost_center="Ops", fiscal_period="FY-1", spend_category="supplies", balance_usd=50_000, status="OPEN", confirmed_by="ERP"
    )
    assert ledger.snapshot(parsed(request_id="N")).clearances[0].balance_usd == Decimal(50_000)
    ledger.close()


def test_approvals_are_single_use_and_come_back_when_a_payment_is_voided(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    req = parsed(amount_usd=40_000, approval_tokens=["TOK-1", "TOK-2", "NOPE"])
    snap = ledger.snapshot(req)
    assert snap.unknown_tokens == ("NOPE",) and [item.approver_id for item in snap.approvals] == ["ctrl-1", "cfo-1"]
    ledger.reserve(req, snap, clearance_id="BC-1", receipt_id="r", payload_hash="h", consume_tokens=["TOK-1", "TOK-2"])
    again = ledger.snapshot(parsed(request_id="R2", amount_usd=40_000, approval_tokens=["TOK-1"]))
    assert again.approvals[0].consumed_by == "REQ-1"
    with pytest.raises(ApprovalUnavailable):
        ledger.reserve(parsed(request_id="R2"), again, clearance_id="BC-1", receipt_id="r", payload_hash="h", consume_tokens=["TOK-1"])
    assert ledger.get_payment("R2") is None  # the whole reservation rolled back
    ledger.finalize("REQ-1", status="void")
    assert ledger.snapshot(parsed(request_id="R3", approval_tokens=["TOK-1"])).approvals[0].consumed_by is None
    ledger.close()


def test_invoice_history_and_the_optional_window_are_hydrated_per_vendor_group(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    for index in (1, 2):
        ledger.record_payment(f"T{index}", invoice_id="INV-S", payee=PAYEE, payee_account=ACCOUNT, amount_usd=24_900, status="pending")
    ledger.record_payment("OLD", invoice_id="INV-X", payee=PAYEE, payee_account=ACCOUNT, amount_usd=5, timestamp_utc="2020-01-01T00:00:00Z")
    snap = ledger.snapshot(parsed(invoice_id="inv-s"), window_hours=24)  # invoice ids compare case-insensitively
    assert snap.invoice_prior_usd == Decimal(49_800) and snap.invoice_prior_count == 2
    assert snap.window_prior_usd == Decimal(70_800)
    assert snap.window_prior_count == 3  # HIST-1 (now) and the two tranches; the 2020 row is outside the window
    assert ledger.snapshot(parsed()).window_prior_usd is None
    with pytest.raises(ValueError):
        ledger.snapshot(parsed(), window_hours=0)
    ledger.close()


def test_a_missing_record_is_missing_not_zero(tmp_path: Path) -> None:
    ledger = SqliteSpendLedger(tmp_path / "empty.db")
    snap = ledger.snapshot(parsed())
    assert snap.vendors == () and snap.limits is None and snap.clearances == () and snap.synced_through is None
    ledger.close()


def test_closed_ledgers_newer_schemas_and_foreign_files_are_refused(tmp_path: Path) -> None:
    ledger = SqliteSpendLedger(tmp_path / "a.db")
    ledger.close()
    with pytest.raises(LedgerError):
        ledger.snapshot(parsed())
    newer = tmp_path / "newer.db"
    SqliteSpendLedger(newer).close()
    raw = sqlite3.connect(str(newer))
    raw.execute("PRAGMA user_version = 99")
    raw.close()
    with pytest.raises(LedgerError):
        SqliteSpendLedger(newer)
    foreign = tmp_path / "foreign.db"
    other = sqlite3.connect(str(foreign))
    other.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    other.execute("INSERT INTO meta VALUES ('schema', 'something-else')")
    other.commit()
    other.close()
    with pytest.raises(LedgerError):
        SqliteSpendLedger(foreign)
    with pytest.raises(LedgerError):
        SqliteSpendLedger(tmp_path / "missing-dir" / "x" / ("y" * 5000) / "z.db")


def test_requests_refuse_unknown_keys_bad_amounts_and_long_notes() -> None:
    parse_payment_request(request())
    for bad in (
        {"invoice_total_usd": 1.0},
        {"vendor_exposure": {}},
        {"amount_usd": 0},
        {"amount_usd": -1},
        {"amount_usd": True},
        {"payee": " "},
        {"approval_tokens": "TOK-1"},
        {"note": "x" * 501},
    ):
        with pytest.raises((TypeError, ValueError)):
            parse_payment_request(request(**bad))
    assert parse_payment_request(request(amount_usd="9000.50")).amount_usd == Decimal("9000.50")


def test_concurrent_writers_never_double_book_an_approval(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path, busy_timeout=5.0)
    outcomes: list[str] = []

    def worker(name: str) -> None:
        req = parsed(request_id=name, approval_tokens=["TOK-1"])
        for _ in range(20):
            snap = ledger.snapshot(req)
            if snap.approvals[0].consumed_by is not None:
                outcomes.append("used")
                return
            try:
                ledger.reserve(req, snap, clearance_id="BC-1", receipt_id="r", payload_hash="h", consume_tokens=["TOK-1"])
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
