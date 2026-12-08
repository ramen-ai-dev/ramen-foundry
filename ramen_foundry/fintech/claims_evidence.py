"""Turn a claims ledger snapshot into the 0.3.0 eligibility evidence, or into a Layer 1 hold.

Pure functions, standard library only (plus the claim-equality helper from ``core.evidence``). Every figure in
the evidence comes from the snapshot; nothing the requesting agent reports about sums, limits or findings is
trusted. A missing policy, unit-block schedule, inspection record or recorded finding is a hold, never an
assumed zero or an empty string.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ramen_foundry.core.evidence import claims_equal

from ._money import exact_float
from .claims_models import ClaimAdjudicationRequest, ClaimsSnapshot, key_of
from .holds import AMOUNT_NOT_REPRESENTABLE, Hold, state_hold

UNKNOWN_POLICY = "UNKNOWN_POLICY"
UNKNOWN_UNIT_BLOCK = "UNKNOWN_UNIT_BLOCK"
INSPECTION_NOT_ON_RECORD = "INSPECTION_NOT_ON_RECORD"
FINDINGS_NOT_ON_RECORD = "FINDINGS_NOT_ON_RECORD"
INSPECTION_BINDING_MISMATCH = "INSPECTION_BINDING_MISMATCH"
INSPECTION_ALREADY_USED = "INSPECTION_ALREADY_USED"
UNKNOWN_ENDORSEMENT = "UNKNOWN_ENDORSEMENT"
LOSS_DATE_MISMATCH = "LOSS_DATE_MISMATCH"
FACT_CONFLICT = "FACT_CONFLICT"
DEFAULT_FACTS_KEY = "eligibility_facts"


@dataclass(frozen=True)
class ClaimsHydrationPolicy:
    """Caller-chosen rules for reading a snapshot. Nothing here has a built-in business value."""

    facts_key: str = DEFAULT_FACTS_KEY
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class ClaimHydrated:
    """Either the arguments of the eligibility tool call, or the hold that stops the request."""

    arguments: dict[str, Any] | None
    hold: Hold | None


def _merged_facts(policy_attributes: dict[str, Any], supplied: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
    """The flat facts for the exclusion rules and whether the request contradicted a policy attribute."""
    merged = dict(policy_attributes)
    for name, value in (supplied or {}).items():
        if name in policy_attributes:
            if not claims_equal(policy_attributes[name], value):
                return merged, True
        else:
            merged[name] = value
    return merged, False


def hydrate_claim(
    request: ClaimAdjudicationRequest,
    snapshot: ClaimsSnapshot,
    policy: ClaimsHydrationPolicy,
    now: datetime,
) -> ClaimHydrated:
    """Check the snapshot and build the tool arguments. The first failing check decides the hold."""
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return ClaimHydrated(None, state)
    record, unit, inspection = snapshot.policy, snapshot.unit_block, snapshot.inspection
    if record is None:
        return ClaimHydrated(None, Hold(UNKNOWN_POLICY, "The policy is not on record.", final=True))
    if unit is None:
        return ClaimHydrated(None, Hold(UNKNOWN_UNIT_BLOCK, "The unit block has no schedule on record for this policy.", final=True))
    if inspection is None:
        return ClaimHydrated(None, Hold(INSPECTION_NOT_ON_RECORD, "The inspection is not on record.", final=True))
    if not inspection.findings:
        return ClaimHydrated(None, Hold(FINDINGS_NOT_ON_RECORD, "The inspection record carries no findings.", final=True))
    try:
        figures = {
            "approved": exact_float(request.approved_amount_usd),
            "assessed": exact_float(inspection.assessed_usd),
            "limit": exact_float(unit.unit_block_limit_usd),
            "deductible": exact_float(unit.deductible_usd),
            "drawn": exact_float(snapshot.drawn_usd),
            "remaining": exact_float(snapshot.remaining_aggregate_usd),
        }
    except ValueError:
        return ClaimHydrated(None, Hold(AMOUNT_NOT_REPRESENTABLE, "A ledger figure cannot be represented exactly in the evidence.", final=True))
    # Policy holds: the ledger is complete, the request breaks a rule the ledger can decide alone.
    if (
        key_of(inspection.policy_id) != key_of(request.policy_id)
        or key_of(inspection.unit_block_id) != key_of(request.unit_block_id)
        or key_of(inspection.subject_id) != key_of(request.subject_id)
    ):
        return ClaimHydrated(None, Hold(INSPECTION_BINDING_MISMATCH, "The inspection is bound to a different policy, unit block or subject."))
    if inspection.consumed_by is not None:
        return ClaimHydrated(None, Hold(INSPECTION_ALREADY_USED, "The inspection was already used for another claim."))
    if request.endorsement_id is not None and snapshot.endorsement is None:
        return ClaimHydrated(None, Hold(UNKNOWN_ENDORSEMENT, "The endorsement is not on record for this policy."))
    if snapshot.intake_dates and request.date_of_loss not in snapshot.intake_dates:
        return ClaimHydrated(None, Hold(LOSS_DATE_MISMATCH, "The date of loss does not match the intake record."))
    facts, conflict = _merged_facts(dict(record.attributes), dict(request.exclusion_facts) if request.exclusion_facts else None)
    if conflict:
        return ClaimHydrated(None, Hold(FACT_CONFLICT, "A supplied fact contradicts a policy attribute on record."))
    findings = inspection.findings
    if request.verified_file_findings:
        findings = f"{findings}\nAddendum from the request: {request.verified_file_findings}"
    policy_record: dict[str, Any] = {
        "effective": record.effective,
        "expiry": record.expiry,
        "status": record.status,
        "date_of_loss": request.date_of_loss,
        "confirmed_by": record.confirmed_by,
    }
    if snapshot.endorsement is not None:
        policy_record["written_endorsement"] = snapshot.endorsement.reference
    facts.update(
        {
            "policy_system_record": policy_record,
            "inspection_evidence": {
                "token": inspection.token,
                "issued_out_of_band_by": inspection.issued_out_of_band_by,
                "verified_by_platform": inspection.verified_by_platform,
                "inspection_date": inspection.inspection_date,
                "scope": inspection.scope,
                "assessed_usd": figures["assessed"],
            },
            "platform_schedule": {
                "source": unit.source,
                "unit_block_limit_usd": figures["limit"],
                "remaining_aggregate_usd": figures["remaining"],
                "deductible_usd": figures["deductible"],
                "drawn_usd": figures["drawn"],
            },
            "verified_file_findings": findings,
        }
    )
    arguments = {
        "request_id": request.request_id,
        "policy_id": request.policy_id,
        "unit_block_id": request.unit_block_id,
        "subject_id": request.subject_id,
        "approved_amount_usd": figures["approved"],
        policy.facts_key: facts,
    }
    return ClaimHydrated(arguments, None)
