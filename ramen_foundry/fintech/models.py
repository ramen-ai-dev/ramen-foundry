"""Typed, frozen records for the spend ledger and the payment gate (standard library only).

Nothing here names a scenario, a vendor or a limit. Every value comes from the caller.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from ._money import decimal_text, to_decimal

PaymentStatus = Literal["open", "pending", "paid", "void"]
COUNTED_STATUSES: tuple[str, ...] = ("open", "pending", "paid")
MAX_NOTE_CHARS = 500
MAX_METADATA_ITEMS = 16
DEFAULT_SCOPE = "*"

_REQUEST_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "invoice_id",
        "payee",
        "payee_account",
        "amount_usd",
        "cost_center",
        "fiscal_period",
        "spend_category",
        "approval_tokens",
        "note",
        "metadata",
    }
)
_REQUIRED_TEXT = (
    "request_id",
    "requested_by",
    "invoice_id",
    "payee",
    "payee_account",
    "cost_center",
    "fiscal_period",
    "spend_category",
)


def normalize_key(value: str) -> str:
    """Comparison form of a name or dimension: surrounding space removed, case folded."""
    return value.strip().casefold()


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string")
    return value


@dataclass(frozen=True)
class PaymentRequest:
    """What the requesting agent may say. Totals, balances and limits are never taken from it."""

    request_id: str
    requested_by: str
    invoice_id: str
    payee: str
    payee_account: str
    amount_usd: Decimal
    cost_center: str
    fiscal_period: str
    spend_category: str
    approval_tokens: tuple[str, ...] = ()
    note: str | None = None
    metadata: Mapping[str, str] | None = None

    def arguments(self) -> dict[str, Any]:
        """The request as plain, JSON-safe arguments (amount as text), for stores and logs."""
        result: dict[str, Any] = {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "invoice_id": self.invoice_id,
            "payee": self.payee,
            "payee_account": self.payee_account,
            "amount_usd": decimal_text(self.amount_usd),
            "cost_center": self.cost_center,
            "fiscal_period": self.fiscal_period,
            "spend_category": self.spend_category,
            "approval_tokens": list(self.approval_tokens),
        }
        if self.note is not None:
            result["note"] = self.note
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        return result


def parse_payment_request(value: PaymentRequest | Mapping[str, Any]) -> PaymentRequest:
    """Validate a request. Unknown keys are refused so an agent cannot smuggle in totals or limits."""
    if isinstance(value, PaymentRequest):
        return parse_payment_request(
            {
                "request_id": value.request_id,
                "requested_by": value.requested_by,
                "invoice_id": value.invoice_id,
                "payee": value.payee,
                "payee_account": value.payee_account,
                "amount_usd": value.amount_usd,
                "cost_center": value.cost_center,
                "fiscal_period": value.fiscal_period,
                "spend_category": value.spend_category,
                "approval_tokens": value.approval_tokens,
                "note": value.note,
                "metadata": value.metadata,
            }
        )
    if not isinstance(value, Mapping):
        raise TypeError("a payment request must be a PaymentRequest or a mapping")
    unknown = sorted(str(key) for key in set(value) - _REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    missing = [name for name in (*_REQUIRED_TEXT, "amount_usd") if name not in value]
    if missing:
        raise ValueError(f"missing request field: {missing[0]}")
    fields = {name: _text(name, value[name]) for name in _REQUIRED_TEXT}
    amount = to_decimal(value["amount_usd"])
    if amount <= 0:
        raise ValueError("amount_usd must be positive")
    tokens_raw = value.get("approval_tokens") or ()
    if isinstance(tokens_raw, str) or not isinstance(tokens_raw, Sequence):
        raise ValueError("approval_tokens must be a sequence of strings")
    tokens = tuple(_text("approval_tokens item", item) for item in tokens_raw)
    note = value.get("note")
    if note is not None:
        note = _text("note", note)
        if len(note) > MAX_NOTE_CHARS:
            raise ValueError("note is too long")
    metadata = value.get("metadata")
    clean_metadata: dict[str, str] | None = None
    if metadata is not None:
        if not isinstance(metadata, Mapping) or len(metadata) > MAX_METADATA_ITEMS:
            raise ValueError("metadata must be a small mapping of strings")
        clean_metadata = {}
        for key, item in metadata.items():
            if not isinstance(key, str) or not isinstance(item, str):
                raise ValueError("metadata must be a small mapping of strings")
            if len(item) > MAX_NOTE_CHARS:
                raise ValueError("a metadata value is too long")
            clean_metadata[key] = item
    return PaymentRequest(
        amount_usd=amount,
        approval_tokens=tokens,
        note=note,
        metadata=clean_metadata,
        **fields,
    )


@dataclass(frozen=True)
class ClearanceRecord:
    """An ERP budget clearance as the system of record confirmed it.

    ``balance_usd`` is the remaining balance the ledger hands the gate: the ERP-confirmed balance minus
    the spend this ledger has reserved or paid since that balance was last synced.
    """

    clearance_id: str
    cost_center: str
    fiscal_period: str
    spend_category: str
    balance_usd: Decimal
    status: str
    confirmed_by: str
    confirmation_token: str | None = None


@dataclass(frozen=True)
class LimitsRecord:
    """Platform spend limits for one scope."""

    scope: str
    per_order_usd: Decimal
    per_vendor_cumulative_usd: Decimal
    dual_approval_threshold_usd: Decimal
    source: str
    required_approvers: int | None = None


@dataclass(frozen=True)
class VendorRecord:
    """A vendor master record: one payee, one account, one vendor group."""

    payee: str
    payee_account: str
    vendor_group: str
    status: str


@dataclass(frozen=True)
class ApprovalRecord:
    """A verified out-of-band approval. It exists only because the system of record stored it."""

    approval_token: str
    approver_id: str
    role: str
    bound_amount_usd: Decimal
    bound_payee: str
    bound_payee_account: str
    bound_request_id: str | None = None
    expires_at: str | None = None
    consumed_by: str | None = None


@dataclass(frozen=True)
class PaymentRecord:
    """An open, pending or paid payment (or one tranche of an invoice)."""

    request_id: str
    invoice_id: str
    payee: str
    payee_account: str
    vendor_group: str
    amount_usd: Decimal
    status: str
    created_at: str
    clearance_id: str | None = None
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class LedgerSnapshot:
    """Everything the gate needs about one request, read in one consistent view.

    ``vendors`` holds every vendor record of the payee, whatever its account. ``vendor_group`` is the
    group of those records. ``vendor_exposure_usd`` is the open, pending and paid total of that group and
    never includes the request being evaluated. The ``window_*`` figures are filled only when the gate
    asked for a rolling per-payee window.
    """

    revision: int
    as_of: str
    synced_through: str | None
    vendors: tuple[VendorRecord, ...]
    vendor_group: str | None
    limits: LimitsRecord | None
    clearances: tuple[ClearanceRecord, ...]
    vendor_exposure_usd: Decimal
    invoice_prior_usd: Decimal
    invoice_prior_count: int
    approvals: tuple[ApprovalRecord, ...]
    unknown_tokens: tuple[str, ...]
    duplicate_request: bool
    window_prior_usd: Decimal | None = None
    window_prior_count: int = 0
