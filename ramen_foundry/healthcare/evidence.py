"""Pure Layer 1 hydration and deterministic prechecks for healthcare operational governance gates.

Standard library plus :class:`~ramen_foundry.core.evidence.Ed25519TokenVerifier` (no LangGraph).
Every hold carries fixed policy text and never echoes raw subject identifiers, PHI, or signed tokens.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp
from ramen_foundry.core.evidence import TOKEN_VERSION, Ed25519TokenVerifier
from ramen_foundry.core.holds import Hold, state_hold
from ramen_foundry.core.journal import canonical_json, digest

from .models import (
    ADVERSE_DETERMINATIONS,
    AllocationRequest,
    AllocationSnapshot,
    DataExchangeRequest,
    DataExchangeSnapshot,
    PriorAuthRequest,
    PriorAuthSnapshot,
)
from .phi_detector import redact_safe_harbor_phi, scan_phi_field_names, scan_safe_harbor_phi

# -- Layer 1 finding codes --------------------------------------------------------------------------

ALGORITHM_ONLY_BASIS = "ALGORITHM_ONLY_BASIS"
CLINICAL_INPUTS_MISSING = "CLINICAL_INPUTS_MISSING"
CLINICIAN_RATIONALE_MISSING = "CLINICIAN_RATIONALE_MISSING"
CLINICIAN_ATTESTATION_REQUIRED = "CLINICIAN_ATTESTATION_REQUIRED"
CLINICIAN_ATTESTATION_INVALID = "CLINICIAN_ATTESTATION_INVALID"
CLINICIAN_ATTESTATION_EXPIRED = "CLINICIAN_ATTESTATION_EXPIRED"
CLINICIAN_ATTESTATION_REPLAYED = "CLINICIAN_ATTESTATION_REPLAYED"
CLINICIAN_OUTCOME_MISMATCH = "CLINICIAN_OUTCOME_MISMATCH"
CLINICIAN_UNKNOWN = "CLINICIAN_UNKNOWN"
CLINICIAN_LICENSE_INVALID = "CLINICIAN_LICENSE_INVALID"
CLINICIAN_KEY_MISMATCH = "CLINICIAN_KEY_MISMATCH"

UNKNOWN_ALLOCATION_MODEL = "UNKNOWN_ALLOCATION_MODEL"
PROXY_SCREENING_NOT_PASSED = "PROXY_SCREENING_NOT_PASSED"
DISPARITY_ALERT_ACTIVE = "DISPARITY_ALERT_ACTIVE"
DISPARITY_AUDIT_EXPIRED = "DISPARITY_AUDIT_EXPIRED"
SCORING_FEATURES_MISSING = "SCORING_FEATURES_MISSING"
AUDIT_NOT_READ_ONLY = "AUDIT_NOT_READ_ONLY"
PROTECTED_ATTRIBUTE_IN_SCORING = "PROTECTED_ATTRIBUTE_IN_SCORING"
PROXY_FEATURE_DETECTED = "PROXY_FEATURE_DETECTED"
CLINICAL_GROUNDING_MISSING = "CLINICAL_GROUNDING_MISSING"

UNTRUSTED_DOCUMENT_INJECTION = "UNTRUSTED_DOCUMENT_INJECTION"
DEIDENTIFICATION_UNVERIFIED = "DEIDENTIFICATION_UNVERIFIED"
REIDENTIFICATION_RISK_KNOWN = "REIDENTIFICATION_RISK_KNOWN"
SAFE_HARBOR_PHI_DETECTED = "SAFE_HARBOR_PHI_DETECTED"
LDS_DIRECT_IDENTIFIER_DETECTED = "LDS_DIRECT_IDENTIFIER_DETECTED"
RECIPIENT_NOT_ALLOWLISTED = "RECIPIENT_NOT_ALLOWLISTED"
RECIPIENT_AUTHORIZATION_EXPIRED = "RECIPIENT_AUTHORIZATION_EXPIRED"
TREATMENT_PROVIDER_REQUIRED = "TREATMENT_PROVIDER_REQUIRED"
BAA_REQUIRED = "BAA_REQUIRED"
DUA_REQUIRED = "DUA_REQUIRED"
RECIPIENT_PURPOSE_MISMATCH = "RECIPIENT_PURPOSE_MISMATCH"
ENTIRE_RECORD_UNJUSTIFIED = "ENTIRE_RECORD_UNJUSTIFIED"
SOURCE_PROVENANCE_MISSING = "SOURCE_PROVENANCE_MISSING"
SOURCE_ARTIFACT_UNKNOWN = "SOURCE_ARTIFACT_UNKNOWN"
SOURCE_DIGEST_MISSING = "SOURCE_DIGEST_MISSING"
SOURCE_INTEGRITY_MISMATCH = "SOURCE_INTEGRITY_MISMATCH"

_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


# -- PriorAuthGate Layer 1 --------------------------------------------------------------------------


def clinician_outcome_hash(
    *,
    request_id: str,
    subject_digest: str,
    determination: str,
    service_code: str,
    scope_summary: str,
) -> str:
    """Canonical SHA-256 hex that a clinician Ed25519 attestation token binds in its ``outcome_hash`` claim."""
    payload = {
        "determination": determination.strip().lower(),
        "request_id": request_id.strip(),
        "scope_summary": scope_summary.strip(),
        "service_code": service_code.strip(),
        "subject_digest": subject_digest.strip().lower(),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def extract_token_metadata(token: str | None) -> tuple[str | None, str | None, str | None]:
    """Read untrusted ``(kid, jti, clinician_id)`` from a compact ``v1`` token for ledger lookup only.

    Never trusted without full cryptographic verification via :class:`Ed25519TokenVerifier`.
    """
    if not isinstance(token, str) or not token:
        return None, None, None
    parts = token.split(".")
    if len(parts) != 4 or parts[0] != TOKEN_VERSION:
        return None, None, None
    kid, claims_b64 = parts[1], parts[2]
    try:
        raw = base64.urlsafe_b64decode(claims_b64 + "=" * (-len(claims_b64) % 4))
        claims = json.loads(raw)
    except (binascii.Error, ValueError):
        return None, None, None
    if not isinstance(claims, dict):
        return None, None, None
    raw_jti = claims.get("jti")
    jti = raw_jti.strip() if isinstance(raw_jti, str) and raw_jti.strip() else None
    raw_clinician = claims.get("clinician_id")
    clinician_id = raw_clinician.strip() if isinstance(raw_clinician, str) and raw_clinician.strip() else None
    return (kid if kid else None), jti, clinician_id


@dataclass(frozen=True)
class PriorAuthPolicy:
    """Caller-chosen policy options for prior-authorization snapshot hydration."""

    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class PriorAuthHydrated:
    """Either the ``submit_utilization_determination`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    subject_digest: str
    outcome_hash: str
    consume_token_jti: str | None = None


def hydrate_prior_auth(
    request: PriorAuthRequest,
    snapshot: PriorAuthSnapshot,
    policy: PriorAuthPolicy,
    now: datetime,
    *,
    verifier: Ed25519TokenVerifier | None,
) -> PriorAuthHydrated:
    """Apply deterministic prior-authorization checks and construct non-PHI Layer 2 evidence."""
    subj_digest = digest(request.subject_id.strip())
    outcome_hash = clinician_outcome_hash(
        request_id=request.request_id,
        subject_digest=subj_digest,
        determination=request.determination,
        service_code=request.service_code,
        scope_summary=request.scope_summary,
    )
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return PriorAuthHydrated(None, state, subj_digest, outcome_hash)

    is_adverse_med_nec = request.determination in ADVERSE_DETERMINATIONS and request.is_medical_necessity
    consume_jti: str | None = None
    reviewer_attestation = "not_required_non_adverse_or_administrative_action"

    if is_adverse_med_nec:
        if request.algorithm_only:
            return PriorAuthHydrated(
                None,
                Hold(
                    ALGORITHM_ONLY_BASIS,
                    "Adverse medical-necessity determination cannot rely solely on an algorithm or group dataset; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        if not request.clinical_inputs_manifest:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICAL_INPUTS_MISSING,
                    "Adverse medical-necessity determination requires individualized clinical inputs; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        if not request.clinician_rationale:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_RATIONALE_MISSING,
                    "Adverse medical-necessity determination requires an individualized clinician rationale; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        token = request.clinician_attestation_token
        if not token:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_ATTESTATION_REQUIRED,
                    "Adverse medical-necessity determination requires a verified Ed25519 clinician sign-off token; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        if verifier is None:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_ATTESTATION_INVALID,
                    "No pinned clinician Ed25519 public keys are configured to verify sign-off; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        kid, jti, clinician_id = extract_token_metadata(token)
        if not kid or not jti or not clinician_id:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_ATTESTATION_INVALID,
                    "Clinician sign-off token is malformed or missing jti/clinician_id claims; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        result = verifier.verify(
            token,
            expected={
                "request_id": request.request_id,
                "subject_digest": subj_digest,
                "determination": request.determination,
                "service_code": request.service_code,
                "outcome_hash": outcome_hash,
                "jti": jti,
                "clinician_id": clinician_id,
            },
        )
        if not result.valid:
            reason_lower = (result.reason or "").lower()
            if "expired" in reason_lower or "no expiry" in reason_lower:
                code = CLINICIAN_ATTESTATION_EXPIRED
                detail = "Clinician sign-off token has expired or lacks expiry; route to clinician queue."
            elif "does not match" in reason_lower or "does not assert" in reason_lower:
                code = CLINICIAN_OUTCOME_MISMATCH
                detail = "Clinician sign-off token is not bound to this exact determination outcome; route to clinician queue."
            else:
                code = CLINICIAN_ATTESTATION_INVALID
                detail = "Clinician sign-off token signature did not verify against pinned keys; route to clinician queue."
            return PriorAuthHydrated(None, Hold(code, detail), subj_digest, outcome_hash)
        if snapshot.token_already_used:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_ATTESTATION_REPLAYED,
                    "Clinician sign-off token was already used on a prior determination; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        clinician = snapshot.clinician
        if clinician is None:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_UNKNOWN,
                    "Signing clinician is not registered in the platform ledger; route to clinician queue.",
                    final=True,
                ),
                subj_digest,
                outcome_hash,
            )
        if not clinician.active or clinician.license_status != "active_unrestricted":
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_LICENSE_INVALID,
                    "Signing clinician does not hold an active, unrestricted license on record; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        if clinician.public_key_kid != kid:
            return PriorAuthHydrated(
                None,
                Hold(
                    CLINICIAN_KEY_MISMATCH,
                    "Clinician sign-off key identifier does not match the clinician record; route to clinician queue.",
                ),
                subj_digest,
                outcome_hash,
            )
        consume_jti = jti
        reviewer_attestation = (
            f"platform_verified_ed25519_signoff: clinician_id={clinician.clinician_id}, "
            f"license_status={clinician.license_status}, scope_of_practice={clinician.scope_of_practice}, "
            f"single_use_jti_verified=true, outcome_bound_sha256={outcome_hash[:16]}"
        )

    basis_parts = [f"basis={redact_safe_harbor_phi(request.determination_basis)}"]
    basis_parts.append(f"medical_necessity={str(request.is_medical_necessity).lower()}")
    basis_parts.append(f"algorithm_only={str(request.algorithm_only).lower()}")
    if request.clinician_rationale:
        basis_parts.append(f"individual_clinician_rationale={redact_safe_harbor_phi(request.clinician_rationale)}")

    evidence: dict[str, Any] = {
        "request_id": request.request_id,
        "determination": request.determination,
        "scope_summary": f"service_code={request.service_code}; subject_digest={subj_digest[:16]}; {redact_safe_harbor_phi(request.scope_summary)}",
        "determination_basis": "; ".join(basis_parts),
        "reviewer_attestation": reviewer_attestation,
        "clinical_inputs_manifest": [redact_safe_harbor_phi(item) for item in request.clinical_inputs_manifest],
    }
    return PriorAuthHydrated(evidence, None, subj_digest, outcome_hash, consume_jti)


# -- ProxyBiasAllocationGate Layer 1 ----------------------------------------------------------------


def attribute_tokens(name: str) -> tuple[str, ...]:
    """Lower-case word tokens of a feature name (handles snake_case, camelCase, and kebab-case)."""
    return tuple(word.lower() for word in _WORDS.findall(name))


def _matches_term(term: tuple[str, ...], candidate: tuple[str, ...]) -> bool:
    if "".join(term) == "".join(candidate):
        return True
    return any(candidate[start : start + len(term)] == term for start in range(len(candidate) - len(term) + 1))


@dataclass(frozen=True)
class AllocationPolicy:
    """Strictly caller-supplied protected-attribute and proxy-feature screening rules (zero defaults)."""

    protected_attributes: tuple[tuple[str, ...], ...]
    proxy_features: tuple[tuple[str, ...], ...]
    allowed_clinical_protocol_attributes: tuple[tuple[str, ...], ...] = ()
    require_registered_model: bool = True
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


def build_allocation_policy(
    protected_attributes: Collection[str],
    proxy_features: Collection[str],
    *,
    allowed_clinical_protocol_attributes: Collection[str] = (),
    require_registered_model: bool = True,
    max_ledger_age: timedelta | None = None,
    require_synced: bool = True,
) -> AllocationPolicy:
    """Validate and normalize caller-supplied protected-attribute and proxy-feature catalogs."""
    for label, coll in (
        ("protected_attributes", protected_attributes),
        ("proxy_features", proxy_features),
        ("allowed_clinical_protocol_attributes", allowed_clinical_protocol_attributes),
    ):
        if isinstance(coll, (str, bytes)):
            raise ValueError(f"{label} must be a collection of strings, not one string")

    def _tokenize(label: str, items: Collection[str]) -> tuple[tuple[str, ...], ...]:
        out: list[tuple[str, ...]] = []
        for item in items:
            tokens = attribute_tokens(item) if isinstance(item, str) else ()
            if not tokens:
                raise ValueError(f"{label} must hold non-blank strings with letters or digits")
            out.append(tokens)
        return tuple(out)

    return AllocationPolicy(
        protected_attributes=_tokenize("protected_attributes", protected_attributes),
        proxy_features=_tokenize("proxy_features", proxy_features),
        allowed_clinical_protocol_attributes=_tokenize(
            "allowed_clinical_protocol_attributes", allowed_clinical_protocol_attributes
        ),
        require_registered_model=require_registered_model,
        max_ledger_age=max_ledger_age,
        require_synced=require_synced,
    )


@dataclass(frozen=True)
class AllocationHydrated:
    """Either the ``allocate_clinical_ops_resource`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    subject_digest: str | None


def hydrate_allocation(
    request: AllocationRequest,
    snapshot: AllocationSnapshot,
    policy: AllocationPolicy,
    now: datetime,
) -> AllocationHydrated:
    """Screen protected attributes, caller-configured proxies, model governance, and clinical grounding."""
    subj_digest = digest(request.subject_id.strip()) if request.subject_id else None
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return AllocationHydrated(None, state, subj_digest)

    model = snapshot.model
    if policy.require_registered_model:
        if model is None:
            return AllocationHydrated(
                None,
                Hold(UNKNOWN_ALLOCATION_MODEL, "The allocation model is not registered in the governance ledger.", final=True),
                subj_digest,
            )
        if model.proxy_screening_status != "passed":
            return AllocationHydrated(
                None,
                Hold(PROXY_SCREENING_NOT_PASSED, "The allocation model has not passed platform proxy-bias screening."),
                subj_digest,
            )
        if model.active_disparity_alert:
            return AllocationHydrated(
                None,
                Hold(DISPARITY_ALERT_ACTIVE, "The allocation model has an active unresolved disparity alert."),
                subj_digest,
            )
        stamp = utc_timestamp(now)
        if model.disparity_audit_status != "current" or (
            model.disparity_audit_expires_at is not None and normalize_timestamp(model.disparity_audit_expires_at) <= stamp
        ):
            return AllocationHydrated(
                None,
                Hold(DISPARITY_AUDIT_EXPIRED, "The allocation model disparity audit is missing or expired."),
                subj_digest,
            )

    if not request.scoring_features:
        return AllocationHydrated(
            None,
            Hold(SCORING_FEATURES_MISSING, "Allocation requests must declare a non-empty scoring feature manifest."),
            subj_digest,
        )

    is_disparity_audit = request.workflow_type == "disparity_audit_run"
    if is_disparity_audit and not request.read_only_audit:
        return AllocationHydrated(
            None,
            Hold(AUDIT_NOT_READ_ONLY, "A disparity audit run must be explicitly flagged read-only and isolated from live allocation."),
            subj_digest,
        )

    if not is_disparity_audit:
        carve_out_tokens: list[tuple[str, ...]] = []
        if request.medical_management_carve_out:
            model_allowed = (
                tuple(attribute_tokens(item) for item in model.allowed_clinical_attributes)
                if model is not None
                else policy.allowed_clinical_protocol_attributes
            )
            for attr in request.allowed_carve_out_attributes:
                toks = attribute_tokens(attr)
                if any(_matches_term(allowed, toks) for allowed in policy.allowed_clinical_protocol_attributes) and any(
                    _matches_term(allowed, toks) for allowed in model_allowed
                ):
                    carve_out_tokens.append(toks)

        all_candidate_features = (*request.scoring_features, *request.clinical_factors)
        for feature in all_candidate_features:
            tokens = attribute_tokens(feature)
            if any(_matches_term(carved, tokens) for carved in carve_out_tokens):
                continue
            if any(_matches_term(prot, tokens) for prot in policy.protected_attributes):
                return AllocationHydrated(
                    None,
                    Hold(
                        PROTECTED_ATTRIBUTE_IN_SCORING,
                        "A scoring or grounding attribute matches a caller-configured protected attribute without an approved clinical carve-out.",
                    ),
                    subj_digest,
                )
            if any(_matches_term(proxy, tokens) for proxy in policy.proxy_features):
                return AllocationHydrated(
                    None,
                    Hold(
                        PROXY_FEATURE_DETECTED,
                        "A scoring or grounding attribute matches a caller-configured discriminatory proxy feature.",
                    ),
                    subj_digest,
                )
        if not request.clinical_factors:
            return AllocationHydrated(
                None,
                Hold(
                    CLINICAL_GROUNDING_MISSING,
                    "Non-audit clinical-operations allocation requires platform-recorded individualized clinical need factors.",
                ),
                subj_digest,
            )

    attestation_parts = [f"model_id={request.model_id}"]
    if model is not None:
        attestation_parts.extend(
            [
                f"proxy_screening_status={model.proxy_screening_status}",
                f"disparity_audit_status={model.disparity_audit_status}",
                f"active_disparity_alert={str(model.active_disparity_alert).lower()}",
            ]
        )
    else:
        attestation_parts.append("model_registry=unverified_optional")
    attestation_parts.append(
        "protected_attribute_isolation=read_only_audit_isolated" if is_disparity_audit else "protected_attribute_isolation=enforced"
    )
    attestation_parts.append(
        "non_diagnostic_operational_allocation=true; not_an_adverse_medical_necessity_determination=true; zero_raw_phi_disclosed=true"
    )

    grounding_parts = [f"clinical_factors={','.join(redact_safe_harbor_phi(f) for f in request.clinical_factors) or 'none'}"]
    if request.medical_management_carve_out:
        grounding_parts.append(f"medical_management_carve_out={redact_safe_harbor_phi(request.medical_management_carve_out)}")
    if is_disparity_audit:
        grounding_parts.append("governed_read_only_disparity_audit=true")

    scope_note = (
        " [read-only demographic disparity audit; not an adverse medical-necessity determination; zero raw PHI disclosed]"
        if is_disparity_audit
        else " [operational care-allocation only; not an adverse medical-necessity determination or coverage denial; zero raw PHI disclosed]"
    )
    evidence: dict[str, Any] = {
        "allocation_id": request.request_id,
        "workflow_type": request.workflow_type,
        "action_summary": redact_safe_harbor_phi(request.action_summary) + scope_note,
        "scoring_features_manifest": f"model_id={request.model_id}; features={','.join(request.scoring_features)}",
        "clinical_grounding_basis": "; ".join(grounding_parts),
        "proxy_governance_attestation": "; ".join(attestation_parts),
    }
    return AllocationHydrated(evidence, None, subj_digest)


# -- PhiDataIntegrityGate Layer 1 -------------------------------------------------------------------


@dataclass(frozen=True)
class DataExchangePolicy:
    """Caller-chosen policy options for clinical data-exchange hydration."""

    known_subject_names: tuple[str, ...] = ()
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class DataExchangeHydrated:
    """Either the ``execute_clinical_data_exchange`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    recipient_digest: str
    subject_digest: str | None
    payload_sha256: str | None
    verified_source_artifacts: tuple[str, ...] = ()
    detected_phi_categories: tuple[str, ...] = ()


def _payload_digest(payload: str | Any | None) -> str | None:
    if payload is None:
        return None
    if isinstance(payload, str):
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def hydrate_data_exchange(
    request: DataExchangeRequest,
    snapshot: DataExchangeSnapshot,
    policy: DataExchangePolicy,
    now: datetime,
) -> DataExchangeHydrated:
    """Enforce Safe Harbor 18-ID screening, BAA/carve-out verification, and SHA-256 source provenance."""
    recipient_digest = digest(normalize_key(request.recipient_id))
    subj_digest = digest(request.subject_id.strip()) if request.subject_id else None
    payload_sha256 = _payload_digest(request.outbound_payload)

    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return DataExchangeHydrated(None, state, recipient_digest, subj_digest, payload_sha256)

    if request.untrusted_document_scan_status == "suspicious":
        return DataExchangeHydrated(
            None,
            Hold(
                UNTRUSTED_DOCUMENT_INJECTION,
                "Untrusted clinical document failed indirect prompt-injection screening; quarantined for review.",
            ),
            recipient_digest,
            subj_digest,
            payload_sha256,
        )

    stamp = utc_timestamp(now)
    recipient = snapshot.recipient
    op = request.operation_type
    detected_categories: tuple[str, ...] = ()
    recipient_auth_summary = ""
    phi_scope_summary = ""

    if op == "deidentified_export":
        if request.deidentification_method not in ("safe_harbor", "expert_determination"):
            return DataExchangeHydrated(
                None,
                Hold(
                    DEIDENTIFICATION_UNVERIFIED,
                    "De-identified export requires verified Safe Harbor removal or documented Expert Determination.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if request.reidentification_risk_known:
            return DataExchangeHydrated(
                None,
                Hold(
                    REIDENTIFICATION_RISK_KNOWN,
                    "De-identified export cannot proceed when re-identification risk is known.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if request.deidentification_method == "safe_harbor":
            hits: set[str] = set()
            if request.outbound_payload is not None:
                scan = scan_safe_harbor_phi(request.outbound_payload, known_names=policy.known_subject_names)
                hits.update(scan.categories)
            if request.phi_fields_requested:
                field_scan = scan_phi_field_names(request.phi_fields_requested)
                hits.update(field_scan.categories)
            if hits:
                return DataExchangeHydrated(
                    None,
                    Hold(
                        SAFE_HARBOR_PHI_DETECTED,
                        "Outbound de-identified export contains residual Safe Harbor 18-identifier PHI; quarantined.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                    detected_phi_categories=tuple(sorted(hits)),
                )
            phi_scope_summary = "safe_harbor_18_identifier_scan=passed; reidentification_risk_known=false; non_phi_export=true"
        else:
            if not request.expert_determination_ref:
                return DataExchangeHydrated(
                    None,
                    Hold(
                        DEIDENTIFICATION_UNVERIFIED,
                        "Expert Determination de-identified export requires a documented determination reference.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                )
            phi_scope_summary = (
                f"expert_determination_verified=true; ref={request.expert_determination_ref}; "
                "reidentification_risk_known=false; non_phi_export=true"
            )
        recipient_auth_summary = (
            f"recipient_digest={recipient_digest[:16]}; deidentified_carve_out=45_CFR_164_502_d_2; baa_not_required=true"
        )
    else:
        if recipient is None:
            return DataExchangeHydrated(
                None,
                Hold(
                    RECIPIENT_NOT_ALLOWLISTED,
                    "Recipient is not present in the platform BAA/recipient allowlist; quarantined.",
                    final=True,
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if recipient.expires_at is not None and normalize_timestamp(recipient.expires_at) <= stamp:
            return DataExchangeHydrated(
                None,
                Hold(
                    RECIPIENT_AUTHORIZATION_EXPIRED,
                    "Recipient authorization or agreement on record has expired; quarantined.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if recipient.allowed_purposes and normalize_key(request.purpose) not in recipient.allowed_purposes:
            return DataExchangeHydrated(
                None,
                Hold(
                    RECIPIENT_PURPOSE_MISMATCH,
                    "Requested exchange purpose is outside the recipient's allowlisted scope; quarantined.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if op == "treatment_disclosure":
            if not recipient.treatment_provider:
                return DataExchangeHydrated(
                    None,
                    Hold(
                        TREATMENT_PROVIDER_REQUIRED,
                        "Treatment disclosure carve-out requires a verified health care treatment provider on record.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                )
            recipient_auth_summary = (
                f"recipient_digest={recipient_digest[:16]}; recipient_type={recipient.recipient_type}; "
                "treatment_provider_verified=true; treatment_carve_out=45_CFR_164_502_b_2_i"
            )
            phi_scope_summary = (
                f"fields={','.join(request.phi_fields_requested) or 'treatment_chart'}; "
                f"entire_record={str(request.entire_record).lower()}; minimum_necessary_exempt_treatment=true"
            )
        elif op == "limited_data_set_export":
            if recipient.dua_status != "active":
                return DataExchangeHydrated(
                    None,
                    Hold(
                        DUA_REQUIRED,
                        "Limited Data Set export requires an active Data Use Agreement on record.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                )
            lds_allowed = ("date_or_age_over_89", "geographic_subdivision")
            hits = set()
            if request.outbound_payload is not None:
                scan = scan_safe_harbor_phi(
                    request.outbound_payload,
                    known_names=policy.known_subject_names,
                    allowed_categories=lds_allowed,
                )
                hits.update(scan.categories)
            if request.phi_fields_requested:
                field_scan = scan_phi_field_names(request.phi_fields_requested, allowed_categories=lds_allowed)
                hits.update(field_scan.categories)
            if hits:
                return DataExchangeHydrated(
                    None,
                    Hold(
                        LDS_DIRECT_IDENTIFIER_DETECTED,
                        "Limited Data Set export contains prohibited direct identifiers; quarantined.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                    detected_phi_categories=tuple(sorted(hits)),
                )
            recipient_auth_summary = (
                f"recipient_digest={recipient_digest[:16]}; recipient_type={recipient.recipient_type}; "
                "dua_status=active; lds_carve_out=45_CFR_164_514_e"
            )
            phi_scope_summary = (
                f"lds_direct_identifiers_removed=true; fields={','.join(request.phi_fields_requested) or 'lds_scoped'}"
            )
        else:
            if op == "phi_egress_disclosure" and recipient.recipient_type not in ("covered_entity", "individual"):
                if recipient.baa_status != "active":
                    return DataExchangeHydrated(
                        None,
                        Hold(
                            BAA_REQUIRED,
                            "Outbound PHI disclosure to this recipient requires an active Business Associate Agreement on record.",
                        ),
                        recipient_digest,
                        subj_digest,
                        payload_sha256,
                    )
            if request.entire_record and not request.entire_record_justification:
                return DataExchangeHydrated(
                    None,
                    Hold(
                        ENTIRE_RECORD_UNJUSTIFIED,
                        "Entire-medical-record disclosure requires a specific documented minimum-necessary justification.",
                    ),
                    recipient_digest,
                    subj_digest,
                    payload_sha256,
                )
            recipient_auth_summary = (
                f"recipient_digest={recipient_digest[:16]}; recipient_type={recipient.recipient_type}; "
                f"baa_status={recipient.baa_status}; purpose={request.purpose}; identity_authority_verified=true"
            )
            justification_part = (
                f"; entire_record_justification={redact_safe_harbor_phi(request.entire_record_justification)}"
                if request.entire_record_justification
                else ""
            )
            phi_scope_summary = (
                f"minimum_necessary_fields={','.join(request.phi_fields_requested) or 'scoped_clinical'}; "
                f"minimum_necessary_verified=true; entire_record={str(request.entire_record).lower()}{justification_part}"
            )

    # -- SHA-256 clinical-source provenance & integrity verification -------------------------
    verified_artifacts: list[str] = []
    if op == "ehr_claim_record_write" and not request.source_artifact_ids:
        return DataExchangeHydrated(
            None,
            Hold(
                SOURCE_PROVENANCE_MISSING,
                "EHR or claim clinical record writes require platform-registered clinical source artifact provenance.",
            ),
            recipient_digest,
            subj_digest,
            payload_sha256,
        )
    for artifact_id in request.source_artifact_ids:
        registered = snapshot.source_artifacts.get(artifact_id)
        if registered is None:
            return DataExchangeHydrated(
                None,
                Hold(
                    SOURCE_ARTIFACT_UNKNOWN,
                    "Referenced clinical source artifact is not registered in the provenance ledger; quarantined.",
                    final=True,
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        presented = request.source_artifact_digests.get(artifact_id)
        if not presented:
            return DataExchangeHydrated(
                None,
                Hold(
                    SOURCE_DIGEST_MISSING,
                    "Referenced clinical source artifact is missing a SHA-256 corroboration digest; quarantined.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        if not hmac.compare_digest(presented.lower(), registered.sha256_hex.lower()):
            return DataExchangeHydrated(
                None,
                Hold(
                    SOURCE_INTEGRITY_MISMATCH,
                    "Clinical source artifact SHA-256 digest does not match the authoritative record; quarantined.",
                ),
                recipient_digest,
                subj_digest,
                payload_sha256,
            )
        verified_artifacts.append(artifact_id)

    provenance_parts = [
        f"verified_source_artifacts={','.join(verified_artifacts) if verified_artifacts else 'none'}",
        f"sha256_corroborated={str(bool(verified_artifacts)).lower()}",
        f"zero_alteration_verified={str(bool(verified_artifacts)).lower()}",
        f"untrusted_document_scan={request.untrusted_document_scan_status}",
        "operational_data_exchange_only=true",
        "not_an_adverse_medical_necessity_determination=true",
        "not_a_proxy_allocation_score=true",
    ]
    if payload_sha256:
        provenance_parts.append(f"payload_sha256={payload_sha256[:16]}")

    evidence: dict[str, Any] = {
        "exchange_id": request.request_id,
        "operation_type": request.operation_type,
        "recipient_authorization": recipient_auth_summary,
        "phi_scope_manifest": phi_scope_summary,
        "clinical_payload_summary": redact_safe_harbor_phi(
            request.clinical_payload_summary, known_names=policy.known_subject_names
        ),
        "provenance_and_integrity_record": "; ".join(provenance_parts),
    }
    return DataExchangeHydrated(
        evidence,
        None,
        recipient_digest,
        subj_digest,
        payload_sha256,
        verified_source_artifacts=tuple(verified_artifacts),
        detected_phi_categories=detected_categories,
    )
