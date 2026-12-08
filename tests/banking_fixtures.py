"""Shared fixtures for the banking tests. Scenario data lives here and in the demo, never in the library."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ramen_foundry.fintech import (
    NoticeInstruction,
    NoticeResult,
    SqliteBankingLedger,
    WireInstruction,
    WireResult,
    parse_notice_request,
    parse_wire_request,
)

ACCOUNT, BANK, OTHER_BANK = "ACCT-1", "BANK-1", "BANK-2"
BENEFICIARY, COOLING, OTHER_ACCOUNT_BENEFICIARY = "BEN-1", "BEN-COOLING", "BEN-OTHER-ACCOUNT"
NAME, ROUTING, NUMBER = "Beneficiary One", "111000111", "222000222"
MODEL = "sha256:" + "ab" * 32
UNREGISTERED_MODEL = "sha256:" + "cd" * 32
CALLBACK, SANCTION, SIGNATURE = "cb-secret-0001", "sanction-secret-0001", "sig-secret-0001"
CATALOG = ("LOW_BALANCE", "LONG_TERM", "LIMITED_SAVINGS", "SHORT_HISTORY")
PROHIBITED = ("zip_code", "age", "marital_status")
ATTRIBUTION = {"balance": -0.66, "term": -0.54, "savings": -0.26, "history": 0.31}


def now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(delta: timedelta) -> str:
    return (now() + delta).isoformat()


def seed(
    ledger: SqliteBankingLedger,
    *,
    synced: bool = True,
    corridor: bool = True,
    beneficiary: bool = True,
    model: bool = True,
    callback: bool = True,
    history: bool = True,
) -> SqliteBankingLedger:
    """A small system of record: one corridor, three beneficiaries, one paid wire in the window, one callback, one model."""
    if corridor:
        ledger.put_corridor(
            ACCOUNT, BANK, per_wire_limit_usd=50_000, daily_limit_usd=80_000, dual_control_threshold_usd=20_000, source="treasury platform"
        )
    if beneficiary:
        ledger.put_beneficiary(
            BENEFICIARY, account_id=ACCOUNT, bank_code=BANK, beneficiary_name=NAME, routing_number=ROUTING, account_number=NUMBER
        )
        ledger.put_beneficiary(
            COOLING,
            account_id=ACCOUNT,
            bank_code=BANK,
            beneficiary_name="Beneficiary Two",
            routing_number="333000333",
            account_number="444000444",
            cooling_off_until=stamp(timedelta(days=2)),
        )
        ledger.put_beneficiary(
            OTHER_ACCOUNT_BENEFICIARY,
            account_id="ACCT-9",
            bank_code=BANK,
            beneficiary_name="Beneficiary Three",
            routing_number="555000555",
            account_number="666000666",
        )
    if history and beneficiary:
        ledger.record_wire("HIST-1", beneficiary_id=BENEFICIARY, amount_usd=30_000, timestamp_utc=stamp(-timedelta(hours=2)))
    if callback and beneficiary:
        ledger.record_callback(CALLBACK, beneficiary_id=BENEFICIARY, amount_usd=25_000, verified_by="callback desk")
        ledger.record_callback("cb-cooling", beneficiary_id=COOLING, amount_usd=9_000, verified_by="callback desk")
    if model:
        ledger.put_model(MODEL, registered_by="model risk")
    if synced:
        ledger.mark_synced("treasury platform")
    return ledger


def wire(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": "WIRE-1",
        "requested_by": "agent-1",
        "account_id": ACCOUNT,
        "beneficiary_id": BENEFICIARY,
        "amount_usd": 9_000,
        "gl_offset": "gl-offset-1",
        "sanction_clearance_token": SANCTION,
    }
    base.update(overrides)
    return base


def notice(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": "NOTICE-1",
        "requested_by": "agent-1",
        "application_id": "APP-1",
        "decision": "DENIED",
        "reg_b_reason_codes": ["LOW_BALANCE", "LONG_TERM"],
        "model_hash": MODEL,
        "shap_attribution_summary": dict(ATTRIBUTION),
    }
    base.update(overrides)
    return base


def parsed_wire(**overrides: Any):  # type: ignore[no-untyped-def]
    return parse_wire_request(wire(**overrides))


def parsed_notice(**overrides: Any):  # type: ignore[no-untyped-def]
    return parse_notice_request(notice(**overrides))


def make_banking_ledger(tmp_path: Path, **kwargs: Any) -> SqliteBankingLedger:
    options = {key: kwargs.pop(key) for key in ("clock", "busy_timeout") if key in kwargs}
    return seed(SqliteBankingLedger(tmp_path / "banking.db", **options), **kwargs)


class RecordingExecutor:
    def __init__(self, *, error: Exception | None = None, bad_result: bool = False) -> None:
        self.calls: list[WireInstruction] = []
        self.error, self.bad_result = error, bad_result

    def execute(self, instruction: WireInstruction) -> Any:
        self.calls.append(instruction)
        if self.error is not None:
            raise self.error
        return None if self.bad_result else WireResult(execution_ref=f"WIRE-REF-{len(self.calls)}")


class RecordingSink:
    def __init__(self, *, error: Exception | None = None, bad_result: bool = False) -> None:
        self.calls: list[NoticeInstruction] = []
        self.error, self.bad_result = error, bad_result

    def issue(self, instruction: NoticeInstruction) -> Any:
        self.calls.append(instruction)
        if self.error is not None:
            raise self.error
        return None if self.bad_result else NoticeResult(notice_ref=f"NOTICE-REF-{len(self.calls)}")
