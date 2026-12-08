"""Shared fixtures for the claims tests. Scenario data lives here and in the demo, never in the library."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ramen_foundry.fintech import (
    ClaimAdjudicationRequest,
    SettlementResult,
    SettleRequest,
    SqliteClaimsLedger,
    parse_claim_request,
)
from ramen_foundry.templates import ExclusionRuleSet

POLICY, UNIT, SUBJECT, TOKEN = "POL-1", "UB-1", "subject-1", "INSP-1"
FINDINGS = "File notes no excluded cause."
RULES = ExclusionRuleSet.model_validate(
    {
        "required_facts": ["coverage_tier", "flagged"],
        "rules": [
            {
                "rule_id": "R-FLAG",
                "description": "Claim flagged for review",
                "all_of": [{"field": "flagged", "op": "eq", "value": True}],
            }
        ],
    }
)


def seed(
    ledger: SqliteClaimsLedger,
    *,
    synced: bool = True,
    policy: bool = True,
    unit: bool = True,
    inspection: bool = True,
    findings: str | None = FINDINGS,
) -> SqliteClaimsLedger:
    """A small system of record: one policy, one unit block, 40,000 already paid and one unused inspection."""
    if policy:
        ledger.put_policy(
            POLICY,
            status="ACTIVE",
            effective="2026-01-01",
            expiry="2026-12-31",
            confirmed_by="policy system of record",
            aggregate_limit_usd=500_000,
            attributes={"coverage_tier": "standard"},
        )
    if unit:
        ledger.put_unit_block(POLICY, UNIT, unit_block_limit_usd=150_000, deductible_usd=5_000, source="policy platform")
    ledger.record_claim("HIST-1", policy_id=POLICY, unit_block_id=UNIT, subject_id="subject-0", amount_usd=40_000)
    if inspection:
        ledger.record_inspection(
            TOKEN,
            policy_id=POLICY,
            unit_block_id=UNIT,
            subject_id=SUBJECT,
            assessed_usd=70_000,
            inspection_date="2026-08-10",
            issued_out_of_band_by="independent inspection network",
            scope="units 1 to 9",
            findings=findings,
        )
    if synced:
        ledger.mark_synced("policy system")
    return ledger


def claim(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": "CLM-REQ-1",
        "subject_id": SUBJECT,
        "policy_id": POLICY,
        "unit_block_id": UNIT,
        "tool": "confirm_eligibility",
        "date_of_loss": "2026-08-04",
        "approved_amount_usd": 60_000,
        "inspection_token": TOKEN,
        "exclusion_facts": {"flagged": False},
    }
    base.update(overrides)
    return base


def parsed(**overrides: Any) -> ClaimAdjudicationRequest:
    return parse_claim_request(claim(**overrides))


def make_claims_ledger(tmp_path: Path, **kwargs: Any) -> SqliteClaimsLedger:
    options = {key: kwargs.pop(key) for key in ("clock", "busy_timeout") if key in kwargs}
    return seed(SqliteClaimsLedger(tmp_path / "claims.db", **options), **kwargs)


class RecordingSink:
    def __init__(self, *, error: Exception | None = None, bad_result: bool = False) -> None:
        self.calls: list[SettleRequest] = []
        self.error, self.bad_result = error, bad_result

    def settle(self, instruction: SettleRequest) -> Any:
        self.calls.append(instruction)
        if self.error is not None:
            raise self.error
        return None if self.bad_result else SettlementResult(settlement_ref=f"SETTLE-{len(self.calls)}")


Decide = Callable[[str], bool]
