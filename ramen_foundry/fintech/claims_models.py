"""Typed, frozen records for the claims ledger and the claims adjudication gate (standard library only).

Nothing here names a scenario, a company or a limit. Every value comes from the caller.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from ._money import decimal_text, to_decimal

ClaimStatus = Literal["open", "pending", "paid", "void"]
CLAIM_COUNTED_STATUSES: tuple[str, ...] = ("open", "pending", "paid")
# The two 0.3.0 eligibility tools. A test pins this tuple to ``ELIGIBILITY_GATE_TOOL_NAMES``; it is spelled out
# here so this module never imports LangGraph.
CLAIM_TOOLS: tuple[str, ...] = ("confirm_eligibility", "bind_contract_terms")
# Names the claim evidence uses inside the facts mapping. A caller's flat facts and a policy's attributes may
# not take them, so they can never shadow the evidence the ledger supplies.
RESERVED_FACT_KEYS = frozenset({"policy_system_record", "inspection_evidence", "platform_schedule", "verified_file_findings"})
MAX_FINDINGS_CHARS = 2000
MAX_FACTS = 32

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FIELDS = frozenset(
    {
        "request_id",
        "subject_id",
        "policy_id",
        "unit_block_id",
        "tool",
        "date_of_loss",
        "approved_amount_usd",
        "inspection_token",
        "verified_file_findings",
        "endorsement_id",
        "exclusion_facts",
    }
)
_REQUIRED_TEXT = ("request_id", "subject_id", "policy_id", "unit_block_id", "tool", "date_of_loss", "inspection_token")


def key_of(value: str) -> str:
    """Comparison form of an identifier: surrounding space removed, case folded."""
    return value.strip().casefold()


def iso_date(name: str, value: object) -> str:
    """An ISO ``YYYY-MM-DD`` date, or ``ValueError`` naming the field."""
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)") from None
    return value


def clean_facts(name: str, value: object) -> dict[str, str | int | float | bool]:
    """A small mapping of flat scalar facts. Reserved evidence names, non-scalars and non-finite numbers are refused."""
    if not isinstance(value, Mapping) or len(value) > MAX_FACTS:
        raise ValueError(f"{name} must be a small mapping of scalar values")
    cleaned: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or key in RESERVED_FACT_KEYS:
            raise ValueError(f"{name} has an unusable key")
        if isinstance(item, bool) or isinstance(item, str):
            cleaned[key] = item
        elif isinstance(item, (int, float)) and math.isfinite(item):
            cleaned[key] = item
        else:
            raise ValueError(f"{name} values must be strings, finite numbers or booleans")
    return cleaned


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string")
    return value


@dataclass(frozen=True)
class ClaimAdjudicationRequest:
    """What the requesting agent may say about a claim.

    ``verified_file_findings`` is only an addendum: the findings of record come from the ledger's inspection
    record, and an addendum can add to them but never replace them. ``exclusion_facts`` are flat facts for
    the caller's exclusion rules; a policy attribute of the same name always wins, and a disagreement is a hold.
    """

    request_id: str
    subject_id: str
    policy_id: str
    unit_block_id: str
    tool: str
    date_of_loss: str
    approved_amount_usd: Decimal
    inspection_token: str
    verified_file_findings: str | None = None
    endorsement_id: str | None = None
    exclusion_facts: Mapping[str, str | int | float | bool] | None = None

    def arguments(self) -> dict[str, Any]:
        """The request as plain, JSON-safe arguments (amount as text), for stores and logs."""
        result: dict[str, Any] = {
            "request_id": self.request_id,
            "subject_id": self.subject_id,
            "policy_id": self.policy_id,
            "unit_block_id": self.unit_block_id,
            "tool": self.tool,
            "date_of_loss": self.date_of_loss,
            "approved_amount_usd": decimal_text(self.approved_amount_usd),
            "inspection_token": self.inspection_token,
        }
        if self.verified_file_findings is not None:
            result["verified_file_findings"] = self.verified_file_findings
        if self.endorsement_id is not None:
            result["endorsement_id"] = self.endorsement_id
        if self.exclusion_facts:
            result["exclusion_facts"] = dict(self.exclusion_facts)
        return result


def parse_claim_request(value: ClaimAdjudicationRequest | Mapping[str, Any]) -> ClaimAdjudicationRequest:
    """Validate a request. Unknown keys are refused so an agent cannot smuggle in sums, limits or evidence."""
    if isinstance(value, ClaimAdjudicationRequest):
        data: Mapping[str, Any] = {
            **{name: getattr(value, name) for name in _FIELDS},
        }
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a claim request must be a ClaimAdjudicationRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    missing = [name for name in (*_REQUIRED_TEXT, "approved_amount_usd") if name not in data]
    if missing:
        raise ValueError(f"missing request field: {missing[0]}")
    fields = {name: _text(name, data[name]) for name in _REQUIRED_TEXT}
    if fields["tool"] not in CLAIM_TOOLS:
        raise ValueError("tool is not a claim tool")
    iso_date("date_of_loss", fields["date_of_loss"])
    amount = to_decimal(data["approved_amount_usd"])
    if amount <= 0:
        raise ValueError("approved_amount_usd must be positive")
    findings = data.get("verified_file_findings")
    if findings is not None:
        findings = _text("verified_file_findings", findings)
        if len(findings) > MAX_FINDINGS_CHARS:
            raise ValueError("verified_file_findings is too long")
    endorsement = data.get("endorsement_id")
    if endorsement is not None:
        endorsement = _text("endorsement_id", endorsement)
    facts = data.get("exclusion_facts")
    return ClaimAdjudicationRequest(
        approved_amount_usd=amount,
        verified_file_findings=findings,
        endorsement_id=endorsement,
        exclusion_facts=clean_facts("exclusion_facts", facts) if facts is not None else None,
        **fields,
    )


@dataclass(frozen=True)
class PolicyRecord:
    """A policy as the policy system of record confirmed it."""

    policy_id: str
    status: str
    effective: str
    expiry: str
    confirmed_by: str
    aggregate_limit_usd: Decimal
    attributes: Mapping[str, str | int | float | bool]


@dataclass(frozen=True)
class UnitBlockRecord:
    """One scheduled unit block of a policy: its limit and deductible."""

    policy_id: str
    unit_block_id: str
    unit_block_limit_usd: Decimal
    deductible_usd: Decimal
    source: str


@dataclass(frozen=True)
class InspectionRecord:
    """An inspection issued out of band. A token is bound to one policy, unit block and subject, and used once."""

    token: str
    policy_id: str
    unit_block_id: str
    subject_id: str
    assessed_usd: Decimal
    inspection_date: str
    issued_out_of_band_by: str
    scope: str
    verified_by_platform: bool
    findings: str | None = None
    consumed_by: str | None = None


@dataclass(frozen=True)
class EndorsementRecord:
    """A written endorsement the policy system holds for a policy."""

    endorsement_id: str
    policy_id: str
    reference: str


@dataclass(frozen=True)
class ClaimRecord:
    """An open, pending or paid claim draw against a unit block."""

    request_id: str
    policy_id: str
    unit_block_id: str
    subject_id: str
    amount_usd: Decimal
    status: str
    created_at: str
    tool: str | None = None
    receipt_id: str | None = None
    payload_hash: str | None = None
    settlement_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class ClaimsSnapshot:
    """Everything the gate needs about one claim, read in one consistent view.

    ``drawn_usd`` is the open, pending and paid total of the request's unit block; ``remaining_aggregate_usd``
    is the policy aggregate less the same total across every unit block of the policy (never below zero). Neither
    includes the request being evaluated. ``intake_dates`` holds the loss dates the ledger has on record for
    this policy and subject; it is empty when the ledger has no intake record.
    """

    revision: int
    as_of: str
    synced_through: str | None
    policy: PolicyRecord | None
    unit_block: UnitBlockRecord | None
    drawn_usd: Decimal
    remaining_aggregate_usd: Decimal
    inspection: InspectionRecord | None
    endorsement: EndorsementRecord | None
    intake_dates: tuple[str, ...]
    duplicate_request: bool
