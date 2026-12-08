"""Typed, frozen records for the banking ledger and the wire and adverse-action gates (standard library only).

Nothing here names a scenario, a bank, an account or a limit. Every value comes from the caller.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from ._money import decimal_text, to_decimal
from ._sqlite import required_text

WireStatus = Literal["open", "pending", "paid", "void"]
NoticeStatus = Literal["pending", "issued", "void"]
WIRE_COUNTED_STATUSES: tuple[str, ...] = ("open", "pending", "paid")

# The two tools the 0.3.0 banking bundle evaluates. A test pins these names to ``COMMERCIAL_LENDING_TOOL_NAMES``;
# they are spelled out here so this module never imports LangGraph.
WIRE_TOOL = "dispatch_wire"
NOTICE_TOOL = "issue_credit_adverse_action"
BANKING_TOOLS: tuple[str, ...] = (WIRE_TOOL, NOTICE_TOOL)

# Request fields that carry a credential or a signature. They stay out of every digest the journal keeps.
SECRET_WIRE_FIELDS: tuple[str, ...] = ("sanction_clearance_token", "co_signer_signature", "callback_token")

MAX_REASON_CODES = 32
MAX_ATTRIBUTIONS = 64

_WIRE_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "account_id",
        "beneficiary_id",
        "amount_usd",
        "gl_offset",
        "sanction_clearance_token",
        "co_signer_public_key",
        "co_signer_signature",
        "callback_token",
    }
)
_WIRE_REQUIRED = ("request_id", "requested_by", "account_id", "beneficiary_id", "gl_offset", "sanction_clearance_token")
_WIRE_OPTIONAL = ("co_signer_public_key", "co_signer_signature", "callback_token")

_NOTICE_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "application_id",
        "decision",
        "reg_b_reason_codes",
        "model_hash",
        "shap_attribution_summary",
    }
)
_NOTICE_REQUIRED = ("request_id", "requested_by", "application_id", "decision", "model_hash")


# -- requests ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WireRequest:
    """What the requesting agent may say about a wire.

    The beneficiary's name, routing number and account number, the corridor limits and the rolling history
    are never taken from a request: they come from the ledger. ``callback_token`` names an out-of-band callback
    the ledger holds; the co-signer fields and the sanction token are passed to the bundle unchanged.
    """

    request_id: str
    requested_by: str
    account_id: str
    beneficiary_id: str
    amount_usd: Decimal
    gl_offset: str
    sanction_clearance_token: str
    co_signer_public_key: str | None = None
    co_signer_signature: str | None = None
    callback_token: str | None = None

    def arguments(self) -> dict[str, Any]:
        """The request as plain, JSON-safe arguments (amount as text). Stores scrub the credential fields by name."""
        result: dict[str, Any] = {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "account_id": self.account_id,
            "beneficiary_id": self.beneficiary_id,
            "amount_usd": decimal_text(self.amount_usd),
            "gl_offset": self.gl_offset,
            "sanction_clearance_token": self.sanction_clearance_token,
        }
        for name in _WIRE_OPTIONAL:
            value = getattr(self, name)
            if value is not None:
                result[name] = value
        return result

    def journal_view(self) -> dict[str, Any]:
        """:meth:`arguments` without any credential or signature, for digests."""
        return {key: value for key, value in self.arguments().items() if key not in SECRET_WIRE_FIELDS}


@dataclass(frozen=True)
class NoticeRequest:
    """What the requesting agent may say about an adverse-action notice.

    ``reg_b_reason_codes`` may be empty or hold anything here: the gate's Layer 1 decides whether the codes are
    acceptable, so a bad list is a hold with a finding code and not an invalid request.
    """

    request_id: str
    requested_by: str
    application_id: str
    decision: str
    reg_b_reason_codes: tuple[str, ...]
    model_hash: str
    shap_attribution_summary: Mapping[str, float]

    def arguments(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "application_id": self.application_id,
            "decision": self.decision,
            "reg_b_reason_codes": list(self.reg_b_reason_codes),
            "model_hash": self.model_hash,
            "shap_attribution_summary": dict(self.shap_attribution_summary),
        }


def _optional_text(name: str, value: object) -> str | None:
    return None if value is None else required_text(name, value)


def parse_wire_request(value: WireRequest | Mapping[str, Any]) -> WireRequest:
    """Validate a wire request. Unknown keys are refused so an agent cannot smuggle in beneficiary details or limits."""
    if isinstance(value, WireRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _WIRE_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a wire request must be a WireRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _WIRE_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    missing = [name for name in (*_WIRE_REQUIRED, "amount_usd") if name not in data]
    if missing:
        raise ValueError(f"missing request field: {missing[0]}")
    fields: dict[str, Any] = {name: required_text(name, data[name]) for name in _WIRE_REQUIRED}
    optional = {name: _optional_text(name, data.get(name)) for name in _WIRE_OPTIONAL}
    if (optional["co_signer_public_key"] is None) != (optional["co_signer_signature"] is None):
        raise ValueError("co_signer_public_key and co_signer_signature must be given together")
    amount = to_decimal(data["amount_usd"])
    if amount <= 0:
        raise ValueError("amount_usd must be positive")
    return WireRequest(
        amount_usd=amount,
        co_signer_public_key=optional["co_signer_public_key"],
        co_signer_signature=optional["co_signer_signature"],
        callback_token=optional["callback_token"],
        **fields,
    )


def parse_notice_request(value: NoticeRequest | Mapping[str, Any]) -> NoticeRequest:
    """Validate an adverse-action request. Unknown keys are refused."""
    if isinstance(value, NoticeRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _NOTICE_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a notice request must be a NoticeRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _NOTICE_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    missing = [name for name in (*_NOTICE_REQUIRED, "reg_b_reason_codes", "shap_attribution_summary") if name not in data]
    if missing:
        raise ValueError(f"missing request field: {missing[0]}")
    fields = {name: required_text(name, data[name]) for name in _NOTICE_REQUIRED}
    codes = data["reg_b_reason_codes"]
    if isinstance(codes, (str, bytes)) or not isinstance(codes, Sequence) or len(codes) > MAX_REASON_CODES:
        raise ValueError("reg_b_reason_codes must be a short list of strings")
    if not all(isinstance(code, str) for code in codes):
        raise ValueError("reg_b_reason_codes must be a short list of strings")
    attribution = data["shap_attribution_summary"]
    if not isinstance(attribution, Mapping) or not attribution or len(attribution) > MAX_ATTRIBUTIONS:
        raise ValueError("shap_attribution_summary must be a small, non-empty mapping of feature to weight")
    cleaned: dict[str, float] = {}
    for key, weight in attribution.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("shap_attribution_summary has an unusable feature name")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
            raise ValueError("shap_attribution_summary weights must be finite numbers")
        cleaned[key] = float(weight)
    return NoticeRequest(reg_b_reason_codes=tuple(codes), shap_attribution_summary=cleaned, **fields)


# -- ledger records ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class BeneficiaryRecord:
    """A beneficiary as the master record holds it. ``cooling_off_until`` is a UTC timestamp, or ``None``."""

    beneficiary_id: str
    account_id: str
    bank_code: str
    beneficiary_name: str
    routing_number: str
    account_number: str
    cooling_off_until: str | None = None


@dataclass(frozen=True)
class CorridorRecord:
    """The limits of one corridor: the originating account paying beneficiaries at one bank code."""

    account_id: str
    bank_code: str
    per_wire_limit_usd: Decimal
    daily_limit_usd: Decimal
    dual_control_threshold_usd: Decimal
    source: str


@dataclass(frozen=True)
class CallbackRecord:
    """A callback verified out of band. A token is bound to one beneficiary and one amount, and used once."""

    token: str
    beneficiary_id: str
    bound_amount_usd: Decimal
    verified_by: str
    verified_out_of_band: bool
    expires_at: str | None = None
    consumed_by: str | None = None


@dataclass(frozen=True)
class WireRecord:
    """An open, pending, paid or void wire against a corridor."""

    request_id: str
    account_id: str
    bank_code: str
    beneficiary_id: str
    amount_usd: Decimal
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class WireSnapshot:
    """Everything the gate needs about one wire, read in one consistent view.

    ``window_total_usd`` and ``window_count`` cover the open, pending and paid wires of the beneficiary's
    corridor inside the rolling window. They do not include the request being evaluated.
    """

    revision: int
    as_of: str
    synced_through: str | None
    beneficiary: BeneficiaryRecord | None
    corridor: CorridorRecord | None
    window_total_usd: Decimal
    window_count: int
    callback: CallbackRecord | None
    duplicate_request: bool


@dataclass(frozen=True)
class ModelRecord:
    """A model or scorecard registered in the ledger."""

    model_hash: str
    registered_by: str


@dataclass(frozen=True)
class NoticeRecord:
    """A pending, issued or void adverse-action notice."""

    request_id: str
    application_id: str
    model_hash: str
    reason_codes: tuple[str, ...]
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    notice_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class NoticeSnapshot:
    """What the gate needs about one notice: the model registration and whether the request id was used."""

    revision: int
    as_of: str
    synced_through: str | None
    model: ModelRecord | None
    duplicate_request: bool
