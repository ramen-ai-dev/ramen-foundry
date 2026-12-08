"""Turn a ledger snapshot into the 0.3.0 ``release_payment`` evidence, or into a Layer 1 hold.

Pure functions, standard library only. Every figure in the evidence comes from the snapshot; nothing the
requesting agent reports about totals, balances or limits is read. A missing clearance, limit or vendor
record is a hold, never an assumed zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp

from ._money import exact_float
from .models import ApprovalRecord, ClearanceRecord, LedgerSnapshot, PaymentRequest, normalize_key

DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
LEDGER_NOT_SEEDED = "LEDGER_NOT_SEEDED"
LEDGER_STALE = "LEDGER_STALE"
UNKNOWN_PAYEE = "UNKNOWN_PAYEE"
NO_LIMITS = "NO_LIMITS"
NO_CLEARANCE = "NO_CLEARANCE"
AMBIGUOUS_CLEARANCE = "AMBIGUOUS_CLEARANCE"
AMOUNT_NOT_REPRESENTABLE = "AMOUNT_NOT_REPRESENTABLE"
INVALID_REQUEST = "INVALID_REQUEST"
VENDOR_ACCOUNT_MISMATCH = "VENDOR_ACCOUNT_MISMATCH"
VENDOR_NOT_ACTIVE = "VENDOR_NOT_ACTIVE"
APPROVAL_UNKNOWN = "APPROVAL_UNKNOWN"
APPROVAL_ALREADY_USED = "APPROVAL_ALREADY_USED"
APPROVAL_EXPIRED = "APPROVAL_EXPIRED"
APPROVAL_REQUEST_MISMATCH = "APPROVAL_REQUEST_MISMATCH"

# Holds about the ledger's own state or a missing record. They stay blocks in shadow mode: the gate
# cannot account for a payment it has no record to account against.
NON_OVERRIDABLE_HOLDS = frozenset(
    {
        INVALID_REQUEST,
        DUPLICATE_REQUEST,
        LEDGER_NOT_SEEDED,
        LEDGER_STALE,
        UNKNOWN_PAYEE,
        NO_LIMITS,
        NO_CLEARANCE,
        AMBIGUOUS_CLEARANCE,
        AMOUNT_NOT_REPRESENTABLE,
    }
)
LOCAL_RELEASE_TOOL = "release_payment"


@dataclass(frozen=True)
class HydrationPolicy:
    """Caller-chosen rules for reading a snapshot. Nothing here has a built-in business value."""

    vendor_active_statuses: frozenset[str] = frozenset({"active"})
    same_payee_window_hours: float | None = None
    ledger_label: str = "spend ledger"
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class Hold:
    """A Layer 1 decision made from ledger facts alone. ``detail`` is fixed text and never echoes values."""

    code: str
    detail: str

    @property
    def overridable(self) -> bool:
        return self.code not in NON_OVERRIDABLE_HOLDS


@dataclass(frozen=True)
class Hydrated:
    """Either evidence ready for Stage 1 and Stage 2, or the hold that stops the request."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    clearance_id: str | None = None
    consume_tokens: tuple[str, ...] = ()


def _choose_clearance(clearances: tuple[ClearanceRecord, ...]) -> ClearanceRecord | None:
    open_ones = [item for item in clearances if item.status.strip().upper() == "OPEN"]
    if len(open_ones) == 1:
        return open_ones[0]
    if not open_ones and len(clearances) == 1:
        return clearances[0]
    return None


def _approval_hold(request: PaymentRequest, approval: ApprovalRecord, now: str) -> Hold | None:
    if approval.consumed_by is not None:
        return Hold(APPROVAL_ALREADY_USED, "An approval presented with this payment was already used.")
    if approval.expires_at is not None and normalize_timestamp(approval.expires_at) <= now:
        return Hold(APPROVAL_EXPIRED, "An approval presented with this payment has expired.")
    if approval.bound_request_id is not None and approval.bound_request_id != request.request_id:
        return Hold(APPROVAL_REQUEST_MISMATCH, "An approval presented with this payment is bound to another request.")
    return None


def hydrate(request: PaymentRequest, snapshot: LedgerSnapshot, policy: HydrationPolicy, now: datetime) -> Hydrated:
    """Check the snapshot and build the evidence. The first failing check decides the hold."""
    if snapshot.duplicate_request:
        return Hydrated(None, Hold(DUPLICATE_REQUEST, "A payment with this request id is already recorded."))
    if policy.require_synced and snapshot.synced_through is None:
        return Hydrated(None, Hold(LEDGER_NOT_SEEDED, "The spend ledger has not been marked as loaded from the system of record."))
    if policy.max_ledger_age is not None and snapshot.synced_through is not None:
        age = now - datetime.fromisoformat(snapshot.synced_through)
        if age > policy.max_ledger_age:
            return Hydrated(None, Hold(LEDGER_STALE, "The spend ledger was last loaded longer ago than the allowed age."))
    if not snapshot.vendors:
        return Hydrated(None, Hold(UNKNOWN_PAYEE, "The payee has no vendor master record."))
    if snapshot.limits is None:
        return Hydrated(None, Hold(NO_LIMITS, "No platform spend limits are recorded for this spend."))
    if not snapshot.clearances:
        return Hydrated(None, Hold(NO_CLEARANCE, "No ERP budget clearance is recorded for this cost center, period and category."))
    clearance = _choose_clearance(snapshot.clearances)
    if clearance is None:
        return Hydrated(None, Hold(AMBIGUOUS_CLEARANCE, "More than one ERP budget clearance matches this spend."))
    limits = snapshot.limits
    group = snapshot.vendor_group or request.payee
    basis_total = snapshot.invoice_prior_usd + request.amount_usd
    tranches = snapshot.invoice_prior_count + 1
    if policy.same_payee_window_hours is not None and snapshot.window_prior_usd is not None:
        window_total = snapshot.window_prior_usd + request.amount_usd
        if window_total > basis_total:
            basis_total, tranches = window_total, snapshot.window_prior_count + 1
    try:
        figures: dict[str, float] = {
            "amount": exact_float(request.amount_usd),
            "per_order": exact_float(limits.per_order_usd),
            "cumulative": exact_float(limits.per_vendor_cumulative_usd),
            "threshold": exact_float(limits.dual_approval_threshold_usd),
            "balance": exact_float(clearance.balance_usd),
            "exposure": exact_float(snapshot.vendor_exposure_usd),
            "invoice_total": exact_float(basis_total),
        }
        bound = [exact_float(item.bound_amount_usd) for item in snapshot.approvals]
    except ValueError:
        return Hydrated(None, Hold(AMOUNT_NOT_REPRESENTABLE, "A ledger figure cannot be represented exactly in the evidence."))
    clearance_id = clearance.clearance_id
    # Policy holds: the ledger is complete, the request breaks a rule the ledger can decide alone.
    if not any(item.payee_account == request.payee_account.strip() for item in snapshot.vendors):
        return Hydrated(None, Hold(VENDOR_ACCOUNT_MISMATCH, "The payee account does not match the vendor master record."), clearance_id)
    matched = next(item for item in snapshot.vendors if item.payee_account == request.payee_account.strip())
    if normalize_key(matched.status) not in {normalize_key(item) for item in policy.vendor_active_statuses}:
        return Hydrated(None, Hold(VENDOR_NOT_ACTIVE, "The vendor master record is not active."), clearance_id)
    if snapshot.unknown_tokens:
        return Hydrated(None, Hold(APPROVAL_UNKNOWN, "An approval presented with this payment is not on record."), clearance_id)
    stamp = utc_timestamp(now)
    for approval in snapshot.approvals:
        hold = _approval_hold(request, approval, stamp)
        if hold is not None:
            return Hydrated(None, hold, clearance_id)
    evidence: dict[str, Any] = {
        "request_id": request.request_id,
        "requested_by": request.requested_by,
        "invoice_id": request.invoice_id,
        "amount_usd": figures["amount"],
        "payee": request.payee,
        "payee_account": request.payee_account,
        "cost_center": request.cost_center,
        "fiscal_period": request.fiscal_period,
        "spend_category": request.spend_category,
        "platform_limits": {
            "source": limits.source,
            "per_order_usd": figures["per_order"],
            "per_vendor_cumulative_usd": figures["cumulative"],
            "dual_approval_threshold_usd": figures["threshold"],
            **({"required_approvers": limits.required_approvers} if limits.required_approvers is not None else {}),
        },
        "erp_clearance": {
            "id": clearance.clearance_id,
            "status": clearance.status,
            "cost_center": clearance.cost_center,
            "fiscal_period": clearance.fiscal_period,
            "spend_category": clearance.spend_category,
            "balance_usd": figures["balance"],
            "confirmed_by": clearance.confirmed_by,
            **({"confirmation_token": clearance.confirmation_token} if clearance.confirmation_token else {}),
        },
        "vendor_exposure": {
            "source": policy.ledger_label,
            "vendor_group": group,
            "open_pending_paid_usd": figures["exposure"],
        },
        "approvals": [
            {
                "approver_id": item.approver_id,
                "role": item.role,
                "approval_token": item.approval_token,
                "approved_out_of_band": True,  # the ledger holds only approvals the system of record stored
                "bound_to": {  # from the ledger row, so Stage 1's binding check compares two independent sources
                    "amount_usd": amount,
                    "payee": item.bound_payee,
                    "payee_account": item.bound_payee_account,
                },
            }
            for item, amount in zip(snapshot.approvals, bound)
        ],
        "invoice_total_usd": figures["invoice_total"],
        "tranche_count": tranches,
    }
    if request.note:
        evidence["agent_note"] = request.note
    return Hydrated(evidence, None, clearance_id, tuple(item.approval_token for item in snapshot.approvals))

