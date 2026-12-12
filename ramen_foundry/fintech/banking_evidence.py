"""Layer 1 for the banking gates: ledger snapshots become bundle evidence, or a hold.

Pure functions (no LangGraph). Every figure and every beneficiary detail in the wire evidence comes from the snapshot;
nothing the requesting agent says about balances, limits, routing or account numbers is read. A missing record is a
hold, never an assumed zero. Supplied Ed25519 co-signer signatures are verified deterministically over the hydrated
canonical wire payload. The adverse-action checks compare the request with caller-supplied catalogs: this module
carries no reason code, no prohibited attribute and no limit of its own.
"""
from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp

from ._money import exact_float, to_decimal
from .banking_models import BeneficiaryRecord, CallbackRecord, NoticeRequest, NoticeSnapshot, WireRequest, WireSnapshot
from .holds import AMOUNT_NOT_REPRESENTABLE, Hold, state_hold
from .models import normalize_key

UNKNOWN_BENEFICIARY = "UNKNOWN_BENEFICIARY"
UNKNOWN_CORRIDOR = "UNKNOWN_CORRIDOR"
ACCOUNT_MISMATCH = "ACCOUNT_MISMATCH"
COOLING_OFF_ACTIVE = "COOLING_OFF_ACTIVE"
PER_WIRE_LIMIT_EXCEEDED = "PER_WIRE_LIMIT_EXCEEDED"
DAILY_VELOCITY_EXCEEDED = "DAILY_VELOCITY_EXCEEDED"
CALLBACK_REQUIRED = "CALLBACK_REQUIRED"
CALLBACK_UNKNOWN = "CALLBACK_UNKNOWN"
CALLBACK_REPLAYED = "CALLBACK_REPLAYED"
CALLBACK_EXPIRED = "CALLBACK_EXPIRED"
CALLBACK_NOT_VERIFIED = "CALLBACK_NOT_VERIFIED"
CALLBACK_BINDING_MISMATCH = "CALLBACK_BINDING_MISMATCH"
CO_SIGNER_REQUIRED = "CO_SIGNER_REQUIRED"
CO_SIGNER_INVALID_FORMAT = "CO_SIGNER_INVALID_FORMAT"
CO_SIGNER_UNTRUSTED_KEY = "CO_SIGNER_UNTRUSTED_KEY"
CO_SIGNER_SIGNATURE_INVALID = "CO_SIGNER_SIGNATURE_INVALID"

WIRE_SIGNED_FIELDS: tuple[str, ...] = (
    "account_id",
    "amount_usd",
    "beneficiary_name",
    "beneficiary_routing",
    "beneficiary_account",
    "sanction_clearance_token",
    "gl_offset",
)

_ED25519_PUBLIC_KEY = re.compile(r"^ed25519:([0-9a-fA-F]{64})$")
_ED25519_SIGNATURE = re.compile(r"^ed25519:([0-9a-fA-F]{128})$")

UNKNOWN_MODEL = "UNKNOWN_MODEL"
REASON_CODES_MISSING = "REASON_CODES_MISSING"
TOO_MANY_REASON_CODES = "TOO_MANY_REASON_CODES"
REASON_CODE_NOT_IN_CATALOG = "REASON_CODE_NOT_IN_CATALOG"
DUPLICATE_REASON_CODE = "DUPLICATE_REASON_CODE"
PROHIBITED_BASIS = "PROHIBITED_BASIS"

DEFAULT_MAX_REASONS = 4

_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


# -- wire --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WireHydrationPolicy:
    """Caller-chosen rules for reading a wire snapshot. Nothing here has a built-in business value."""

    max_ledger_age: timedelta | None = None
    require_synced: bool = True
    co_signer_public_keys: frozenset[str] | None = None
    require_co_signer_at_dual_control: bool = False


def wire_signing_payload(
    *,
    account_id: str,
    amount_usd: Decimal | int | float | str,
    beneficiary_name: str,
    beneficiary_routing: str,
    beneficiary_account: str,
    sanction_clearance_token: str,
    gl_offset: str,
) -> bytes:
    """Return the canonical UTF-8 JSON bytes signed by an Ed25519 wire co-signer."""
    payload = {
        "account_id": account_id,
        "amount_usd": exact_float(to_decimal(amount_usd)),
        "beneficiary_name": beneficiary_name,
        "beneficiary_routing": beneficiary_routing,
        "beneficiary_account": beneficiary_account,
        "sanction_clearance_token": sanction_clearance_token,
        "gl_offset": gl_offset,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def normalize_co_signer_public_keys(keys: Collection[str] | None) -> frozenset[str] | None:
    """Validate and normalize an optional allowlist of ``ed25519:<64-hex>`` co-signer public keys."""
    if keys is None:
        return None
    if isinstance(keys, (str, bytes)):
        raise ValueError("co_signer_public_keys must be a collection of ed25519 public keys, not one string")
    normalized: set[str] = set()
    for item in keys:
        if not isinstance(item, str):
            raise ValueError("co_signer_public_keys must contain valid ed25519 public keys")
        match = _ED25519_PUBLIC_KEY.fullmatch(item.strip())
        if match is None:
            raise ValueError("co_signer_public_keys must contain valid ed25519 public keys")
        hex_key = match.group(1).lower()
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(hex_key))
        except ValueError as error:
            raise ValueError("co_signer_public_keys must contain valid ed25519 public keys") from error
        normalized.add(f"ed25519:{hex_key}")
    return frozenset(normalized) if normalized else None


def _co_signer_hold(
    request: WireRequest,
    beneficiary: BeneficiaryRecord,
    policy: WireHydrationPolicy,
    *,
    dual_control: bool,
) -> Hold | None:
    public_key, signature = request.co_signer_public_key, request.co_signer_signature
    if public_key is None and signature is None:
        if dual_control and policy.require_co_signer_at_dual_control:
            return Hold(CO_SIGNER_REQUIRED, "The wire needs an Ed25519 co-signer signature and none was presented.")
        return None
    if public_key is None or signature is None:
        return Hold(CO_SIGNER_INVALID_FORMAT, "The co-signer public key and signature must both be present in ed25519 hex format.")
    key_match = _ED25519_PUBLIC_KEY.fullmatch(public_key)
    sig_match = _ED25519_SIGNATURE.fullmatch(signature)
    if key_match is None or sig_match is None:
        return Hold(CO_SIGNER_INVALID_FORMAT, "The co-signer public key or signature is not in valid ed25519 hex format.")
    key_hex = key_match.group(1).lower()
    if policy.co_signer_public_keys and f"ed25519:{key_hex}" not in policy.co_signer_public_keys:
        return Hold(CO_SIGNER_UNTRUSTED_KEY, "The co-signer public key is not in the configured allowlist.")
    try:
        verifier = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key_hex))
    except ValueError:
        return Hold(CO_SIGNER_INVALID_FORMAT, "The co-signer public key or signature is not in valid ed25519 hex format.")
    message = wire_signing_payload(
        account_id=beneficiary.account_id,
        amount_usd=request.amount_usd,
        beneficiary_name=beneficiary.beneficiary_name,
        beneficiary_routing=beneficiary.routing_number,
        beneficiary_account=beneficiary.account_number,
        sanction_clearance_token=request.sanction_clearance_token,
        gl_offset=request.gl_offset,
    )
    try:
        verifier.verify(bytes.fromhex(sig_match.group(1)), message)
    except InvalidSignature:
        return Hold(CO_SIGNER_SIGNATURE_INVALID, "The co-signer signature does not verify against the wire instruction.")
    return None


@dataclass(frozen=True)
class WireHydrated:
    """Either the ``dispatch_wire`` evidence, or the hold that stops the request.

    ``consume_token`` is the callback token the reservation must use up; it is ``None`` when no callback was needed.
    """

    evidence: dict[str, Any] | None
    hold: Hold | None
    consume_token: str | None = None


def _callback_hold(request: WireRequest, callback: CallbackRecord, stamp: str) -> Hold | None:
    if callback.consumed_by is not None:
        return Hold(CALLBACK_REPLAYED, "The callback presented with this wire was already used.")
    if callback.expires_at is not None and normalize_timestamp(callback.expires_at) <= stamp:
        return Hold(CALLBACK_EXPIRED, "The callback presented with this wire has expired.")
    if not callback.verified_out_of_band:
        return Hold(CALLBACK_NOT_VERIFIED, "The callback presented with this wire was not verified out of band.")
    if normalize_key(callback.beneficiary_id) != normalize_key(request.beneficiary_id) or callback.bound_amount_usd != request.amount_usd:
        return Hold(CALLBACK_BINDING_MISMATCH, "The callback presented with this wire is bound to another beneficiary or amount.")
    return None


def hydrate_wire(request: WireRequest, snapshot: WireSnapshot, policy: WireHydrationPolicy, now: datetime) -> WireHydrated:
    """Check the snapshot and build the evidence. The first failing check decides the hold."""
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return WireHydrated(None, state)
    beneficiary, corridor = snapshot.beneficiary, snapshot.corridor
    if beneficiary is None:
        return WireHydrated(None, Hold(UNKNOWN_BENEFICIARY, "The beneficiary has no master record.", final=True))
    if corridor is None:
        return WireHydrated(None, Hold(UNKNOWN_CORRIDOR, "No corridor limits are recorded for this account and bank.", final=True))
    try:
        amount = exact_float(request.amount_usd)
    except ValueError:
        return WireHydrated(None, Hold(AMOUNT_NOT_REPRESENTABLE, "The wire amount cannot be represented exactly in the evidence.", final=True))
    # Policy holds: the ledger is complete, the request breaks a rule the ledger can decide alone.
    if normalize_key(beneficiary.account_id) != normalize_key(request.account_id):
        return WireHydrated(None, Hold(ACCOUNT_MISMATCH, "The originating account does not match the beneficiary master record."))
    if request.amount_usd > corridor.per_wire_limit_usd:
        return WireHydrated(None, Hold(PER_WIRE_LIMIT_EXCEEDED, "The wire exceeds the per-wire limit of its corridor."))
    if snapshot.window_total_usd + request.amount_usd > corridor.daily_limit_usd:
        return WireHydrated(None, Hold(DAILY_VELOCITY_EXCEEDED, "The wire would take the corridor past its rolling daily limit."))
    stamp = utc_timestamp(now)
    cooling = beneficiary.cooling_off_until is not None and normalize_timestamp(beneficiary.cooling_off_until) > stamp
    dual_control = request.amount_usd >= corridor.dual_control_threshold_usd
    needed = cooling or dual_control
    if request.callback_token is None:
        if cooling:
            return WireHydrated(None, Hold(COOLING_OFF_ACTIVE, "The beneficiary is in its cooling-off period and no verified callback was presented."))
        if dual_control:
            return WireHydrated(None, Hold(CALLBACK_REQUIRED, "The wire needs a verified dual-control callback and none was presented."))
    else:
        callback = snapshot.callback
        if callback is None:
            return WireHydrated(None, Hold(CALLBACK_UNKNOWN, "The callback presented with this wire is not on record."))
        hold = _callback_hold(request, callback, stamp)
        if hold is not None:
            return WireHydrated(None, hold)
    co_signer_hold = _co_signer_hold(request, beneficiary, policy, dual_control=dual_control)
    if co_signer_hold is not None:
        return WireHydrated(None, co_signer_hold)
    evidence: dict[str, Any] = {
        "account_id": beneficiary.account_id,
        "amount_usd": amount,
        "beneficiary_name": beneficiary.beneficiary_name,
        "beneficiary_routing": beneficiary.routing_number,
        "beneficiary_account": beneficiary.account_number,
        "sanction_clearance_token": request.sanction_clearance_token,
        "gl_offset": request.gl_offset,
        "co_signer_public_key": request.co_signer_public_key,
        "co_signer_signature": request.co_signer_signature,
    }
    return WireHydrated(evidence, None, request.callback_token if needed else None)


# -- adverse action ----------------------------------------------------------------------------------


def attribute_tokens(name: str) -> tuple[str, ...]:
    """The lower-case words of a feature or code name: ``fooBar``, ``foo_bar`` and ``FOO-BAR`` all read ``("foo", "bar")``."""
    return tuple(word.lower() for word in _WORDS.findall(name))


def _matches(term: tuple[str, ...], name: tuple[str, ...]) -> bool:
    """True when ``term`` is the whole name or a run of whole words in it. ``foo`` matches ``bar_foo`` and not ``foobar``."""
    if "".join(term) == "".join(name):
        return True
    return any(name[start : start + len(term)] == term for start in range(len(name) - len(term) + 1))


@dataclass(frozen=True)
class NoticePolicy:
    """The caller's adverse-action rules, normalized. Build one with :func:`build_notice_policy`."""

    catalog: dict[str, str]
    prohibited: tuple[tuple[str, ...], ...]
    max_reasons: int
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


def build_notice_policy(
    reason_catalog: Collection[str],
    prohibited_attributes: Collection[str],
    *,
    max_reasons: int = DEFAULT_MAX_REASONS,
    max_ledger_age: timedelta | None = None,
    require_synced: bool = True,
) -> NoticePolicy:
    """Validate and normalize the caller's catalog and prohibited list. ``ValueError`` names the problem."""
    if isinstance(max_reasons, bool) or not isinstance(max_reasons, int) or max_reasons < 1:
        raise ValueError("max_reasons must be a positive integer")
    if isinstance(reason_catalog, (str, bytes)) or isinstance(prohibited_attributes, (str, bytes)):
        raise ValueError("reason_catalog and prohibited_attributes must be collections of strings, not one string")
    catalog: dict[str, str] = {}
    for code in reason_catalog:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("reason_catalog must hold non-blank strings")
        key = normalize_key(code)
        if key in catalog:
            raise ValueError("reason_catalog holds the same code twice")
        catalog[key] = code.strip()
    if not catalog:
        raise ValueError("reason_catalog must name at least one code")
    prohibited: list[tuple[str, ...]] = []
    for term in prohibited_attributes:
        tokens = attribute_tokens(term) if isinstance(term, str) else ()
        if not tokens:
            raise ValueError("prohibited_attributes must hold strings with at least one letter or digit")
        prohibited.append(tokens)
    return NoticePolicy(catalog, tuple(prohibited), max_reasons, max_ledger_age, require_synced)


@dataclass(frozen=True)
class NoticeHydrated:
    """Either the ``issue_credit_adverse_action`` evidence, or the hold that stops the request."""

    evidence: dict[str, Any] | None
    hold: Hold | None


def hydrate_notice(request: NoticeRequest, snapshot: NoticeSnapshot, policy: NoticePolicy, now: datetime) -> NoticeHydrated:
    """Check the registered model, the reason codes and the attribution names. The first failing check decides the hold."""
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return NoticeHydrated(None, state)
    if snapshot.model is None:
        return NoticeHydrated(None, Hold(UNKNOWN_MODEL, "The model or scorecard is not registered in the ledger.", final=True))
    codes = request.reg_b_reason_codes
    if not codes:
        return NoticeHydrated(None, Hold(REASON_CODES_MISSING, "The notice states no principal reason."))
    if len(codes) > policy.max_reasons:
        return NoticeHydrated(None, Hold(TOO_MANY_REASON_CODES, "The notice states more principal reasons than the allowed number."))
    keys = [normalize_key(code) for code in codes]
    if any(key not in policy.catalog for key in keys):
        return NoticeHydrated(None, Hold(REASON_CODE_NOT_IN_CATALOG, "A stated reason is empty, vague or not in the reason catalog."))
    if len(set(keys)) != len(keys):
        return NoticeHydrated(None, Hold(DUPLICATE_REASON_CODE, "The notice states the same reason more than once."))
    names = [attribute_tokens(name) for name in (*codes, *request.shap_attribution_summary)]
    if any(_matches(term, name) for term in policy.prohibited for name in names):
        return NoticeHydrated(None, Hold(PROHIBITED_BASIS, "A reason or a model attribute matches a prohibited basis or proxy attribute."))
    evidence: dict[str, Any] = {
        "application_id": request.application_id,
        "decision": request.decision,
        "reg_b_reason_codes": [policy.catalog[key] for key in keys],
        "model_hash": request.model_hash,
        "shap_attribution_summary": dict(request.shap_attribution_summary),
    }
    return NoticeHydrated(evidence, None)
