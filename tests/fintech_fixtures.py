"""Shared fixtures for the fintech tests. Scenario data lives here and in the demo, never in the library."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ramen_foundry.fintech import PaymentRequest, SignerResult, SignRequest, SqliteSpendLedger
from tests.receipt_fixtures import sign_receipt

PAYEE, ACCOUNT, GROUP = "Vendor A", "ACCT-A-1", "Group A"
OTHER_PAYEE, OTHER_ACCOUNT, OTHER_GROUP = "Vendor B", "ACCT-B-1", "Group B"


def seed(ledger: SqliteSpendLedger, *, synced: bool = True, clearance: bool = True, limits: bool = True) -> SqliteSpendLedger:
    """A small system of record: one limit set, one OPEN clearance, two vendors, one paid history row."""
    if limits:
        ledger.put_limits(
            per_order_usd=100_000, per_vendor_cumulative_usd=500_000, dual_approval_threshold_usd=25_000, source="finance platform"
        )
    if clearance:
        ledger.put_clearance(
            "BC-1",
            cost_center="Ops",
            fiscal_period="FY-1",
            spend_category="supplies",
            balance_usd=80_000,
            status="OPEN",
            confirmed_by="ERP",
        )
    ledger.put_vendor(PAYEE, ACCOUNT, vendor_group=GROUP)
    ledger.put_vendor(OTHER_PAYEE, OTHER_ACCOUNT, vendor_group=OTHER_GROUP)
    ledger.record_payment("HIST-1", invoice_id="INV-OLD", payee=PAYEE, payee_account=ACCOUNT, amount_usd=21_000)
    for token, approver, role in (("TOK-1", "ctrl-1", "Controller"), ("TOK-2", "cfo-1", "CFO")):
        ledger.record_approval(token, approver_id=approver, role=role, amount_usd=40_000, payee=PAYEE, payee_account=ACCOUNT)
    if synced:
        ledger.mark_synced("erp")
    return ledger


def request(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": "REQ-1",
        "requested_by": "agent-1",
        "invoice_id": "INV-1",
        "payee": PAYEE,
        "payee_account": ACCOUNT,
        "amount_usd": 9_000,
        "cost_center": "Ops",
        "fiscal_period": "FY-1",
        "spend_category": "supplies",
    }
    base.update(overrides)
    return base


class ScriptedClient:
    """Decides each verdict from the evaluated text and signs a real Schema V5 receipt with the generated test signing key."""

    def __init__(self, decide: Callable[[str], bool] = lambda text: True, *, receipt_id: str | None = None) -> None:
        self.decide = decide
        self.receipt_id = receipt_id
        self.calls: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(input_text)
        self.kwargs.append(kwargs)
        allowed = self.decide(input_text)
        receipt = sign_receipt(input_text, verdict=1 if allowed else 0, receipt_id=self.receipt_id)
        data: dict[str, Any] = {"receipt": receipt}
        if not allowed:
            data["statutory_anchors"] = ["Anchor 1"]
            data["total_violations"] = [{"rule_id": "RULE-1"}]
        return {
            "allowed": allowed,
            "receipt_verified": True,
            "receipt_reason": None,
            "steering": None if allowed else "Blocked by the policy bundle.",
            "data": data,
            "policy_ids": [],
        }


class RaisingClient:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        raise RuntimeError("backend unreachable")


class RecordingSigner:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[SignRequest] = []
        self.error = error

    def sign(self, instruction: SignRequest) -> SignerResult:
        self.calls.append(instruction)
        if self.error is not None:
            raise self.error
        return SignerResult(execution_ref=f"EXEC-{len(self.calls)}")


def make_ledger(tmp_path: Path, **kwargs: Any) -> SqliteSpendLedger:
    options = {key: kwargs.pop(key) for key in ("clock", "busy_timeout") if key in kwargs}
    return seed(SqliteSpendLedger(tmp_path / "ledger.db", **options), **kwargs)


def parsed(**overrides: Any) -> PaymentRequest:
    from ramen_foundry.fintech import parse_payment_request

    return parse_payment_request(request(**overrides))
