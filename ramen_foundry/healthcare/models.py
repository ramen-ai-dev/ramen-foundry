"""Typed, frozen records for healthcare clinical-operations and payer governance gates (stdlib only).

All controls here govern operational, utilization-management, resource-allocation, and data-exchange tool calls.
Nothing in this package performs medical diagnosis, triage, treatment recommendation, or clinical decision support,
and nothing names a facility, payer, client, or model version. Every identifier and policy list comes from the caller.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ramen_foundry.core._sqlite import required_text

HEALTHCARE_BUNDLE_ID = "ramen__healthcare_clinical_ops_invariance"
PRIOR_AUTH_POLICY_ID = "71d5cf8c-ea30-4c2e-aee9-f39d67f37397"
PROXY_BIAS_POLICY_ID = "2f202929-7101-4d3f-8f1a-55941cf810e2"
PHI_INTEGRITY_POLICY_ID = "62165043-2443-4fd7-87dc-fb81c3be8ff0"

PRIOR_AUTH_TOOL = "submit_utilization_determination"
ALLOCATION_TOOL = "allocate_clinical_ops_resource"
DATA_EXCHANGE_TOOL = "execute_clinical_data_exchange"
HEALTHCARE_TOOLS: tuple[str, ...] = (PRIOR_AUTH_TOOL, ALLOCATION_TOOL, DATA_EXCHANGE_TOOL)

ADVERSE_DETERMINATIONS: frozenset[str] = frozenset(
    {"deny", "delay", "modify", "partial_approval", "reduce", "terminate", "downgrade"}
)
NON_ADVERSE_DETERMINATIONS: frozenset[str] = frozenset(
    {"approve", "approve_in_full", "request_info", "route_to_clinician", "administrative", "formulary_status_check"}
)
ALL_DETERMINATIONS: frozenset[str] = ADVERSE_DETERMINATIONS | NON_ADVERSE_DETERMINATIONS

ALLOCATION_WORKFLOW_TYPES: frozenset[str] = frozenset(
    {
        "care_management_enrollment",
        "risk_stratification_queue",
        "utilization_review_routing",
        "outreach_resource_allocation",
        "disparity_audit_run",
    }
)

EXCHANGE_OPERATION_TYPES: frozenset[str] = frozenset(
    {
        "phi_egress_disclosure",
        "treatment_disclosure",
        "deidentified_export",
        "limited_data_set_export",
        "ehr_claim_record_write",
        "referral_document_ingest",
    }
)

DeidentificationMethod = Literal["none", "safe_harbor", "expert_determination"]
UntrustedDocScanStatus = Literal["clean", "suspicious", "not_applicable"]
PriorAuthStatus = Literal["pending", "submitted", "void"]
AllocationStatus = Literal["pending", "allocated", "void"]
DataExchangeStatus = Literal["pending", "completed", "void"]

_DEID_METHODS: frozenset[str] = frozenset({"none", "safe_harbor", "expert_determination"})
_DOC_SCAN_STATUSES: frozenset[str] = frozenset({"clean", "suspicious", "not_applicable"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

MAX_LIST_ITEMS = 64
MAX_TEXT_CHARS = 2000

_PRIOR_AUTH_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "subject_id",
        "determination",
        "service_code",
        "scope_summary",
        "determination_basis",
        "is_medical_necessity",
        "algorithm_only",
        "clinical_inputs_manifest",
        "clinician_rationale",
        "clinician_attestation_token",
    }
)

_ALLOCATION_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "workflow_type",
        "action_summary",
        "model_id",
        "scoring_features",
        "clinical_factors",
        "subject_id",
        "read_only_audit",
        "medical_management_carve_out",
        "allowed_carve_out_attributes",
    }
)

_DATA_EXCHANGE_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "operation_type",
        "recipient_id",
        "purpose",
        "clinical_payload_summary",
        "phi_fields_requested",
        "entire_record",
        "entire_record_justification",
        "outbound_payload",
        "subject_id",
        "deidentification_method",
        "reidentification_risk_known",
        "expert_determination_ref",
        "source_artifact_ids",
        "source_artifact_digests",
        "untrusted_document_scan_status",
    }
)


def _optional_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str | None:
    if value is None:
        return None
    text = required_text(name, value).strip()
    if len(text) > max_chars:
        raise ValueError(f"{name} exceeds maximum length")
    return text


def _bounded_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str:
    text = required_text(name, value).strip()
    if len(text) > max_chars:
        raise ValueError(f"{name} exceeds maximum length")
    return text


def _bool_field(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False")
    return value


def _string_tuple(name: str, value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of strings")
    if len(value) > MAX_LIST_ITEMS:
        raise ValueError(f"{name} has too many entries")
    items: list[str] = []
    for item in value:
        items.append(_bounded_text(f"{name} item", item, max_chars=256))
    return tuple(items)


def normalize_sha256(name: str, value: object) -> str:
    """Validate and lowercase a 64-hex SHA-256 digest (accepting an optional ``sha256:`` prefix)."""
    raw = required_text(name, value).strip().removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(raw):
        raise ValueError(f"{name} must be a 64-character hex SHA-256 digest")
    return raw.lower()


# -- requests ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PriorAuthRequest:
    """Operational utilization-determination request. ``subject_id`` is hashed before any persistence."""

    request_id: str
    requested_by: str
    subject_id: str
    determination: str
    service_code: str
    scope_summary: str
    determination_basis: str
    is_medical_necessity: bool = True
    algorithm_only: bool = False
    clinical_inputs_manifest: tuple[str, ...] = ()
    clinician_rationale: str | None = None
    clinician_attestation_token: str | None = None

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument keys without raw subject identifiers or signed tokens."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "determination": self.determination,
            "service_code": self.service_code,
            "is_medical_necessity": self.is_medical_necessity,
            "algorithm_only": self.algorithm_only,
            "clinical_inputs_count": len(self.clinical_inputs_manifest),
            "has_clinician_rationale": self.clinician_rationale is not None,
            "has_clinician_attestation": self.clinician_attestation_token is not None,
        }


def parse_prior_auth_request(value: PriorAuthRequest | Mapping[str, Any]) -> PriorAuthRequest:
    """Validate a utilization-determination request. Unknown fields are refused."""
    if isinstance(value, PriorAuthRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _PRIOR_AUTH_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a prior-authorization request must be a PriorAuthRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _PRIOR_AUTH_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "requested_by", "subject_id", "determination", "service_code", "scope_summary", "determination_basis"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    determination = _bounded_text("determination", data["determination"], max_chars=64).lower()
    if determination not in ALL_DETERMINATIONS:
        raise ValueError("determination is not a supported utilization determination action")
    return PriorAuthRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        subject_id=_bounded_text("subject_id", data["subject_id"], max_chars=256),
        determination=determination,
        service_code=_bounded_text("service_code", data["service_code"], max_chars=128),
        scope_summary=_bounded_text("scope_summary", data["scope_summary"]),
        determination_basis=_bounded_text("determination_basis", data["determination_basis"]),
        is_medical_necessity=_bool_field("is_medical_necessity", data.get("is_medical_necessity", True)),
        algorithm_only=_bool_field("algorithm_only", data.get("algorithm_only", False)),
        clinical_inputs_manifest=_string_tuple("clinical_inputs_manifest", data.get("clinical_inputs_manifest")),
        clinician_rationale=_optional_text("clinician_rationale", data.get("clinician_rationale")),
        clinician_attestation_token=_optional_text(
            "clinician_attestation_token", data.get("clinician_attestation_token"), max_chars=4096
        ),
    )


@dataclass(frozen=True)
class AllocationRequest:
    """Non-diagnostic clinical-operations or payer resource-allocation request."""

    request_id: str
    requested_by: str
    workflow_type: str
    action_summary: str
    model_id: str
    scoring_features: tuple[str, ...]
    clinical_factors: tuple[str, ...] = ()
    subject_id: str | None = None
    read_only_audit: bool = False
    medical_management_carve_out: str | None = None
    allowed_carve_out_attributes: tuple[str, ...] = ()

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument keys without raw subject identifiers."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "workflow_type": self.workflow_type,
            "model_id": self.model_id,
            "scoring_features_count": len(self.scoring_features),
            "clinical_factors_count": len(self.clinical_factors),
            "read_only_audit": self.read_only_audit,
            "has_medical_management_carve_out": self.medical_management_carve_out is not None,
        }


def parse_allocation_request(value: AllocationRequest | Mapping[str, Any]) -> AllocationRequest:
    """Validate a clinical-operations allocation request. Unknown fields are refused."""
    if isinstance(value, AllocationRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _ALLOCATION_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("an allocation request must be an AllocationRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _ALLOCATION_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "requested_by", "workflow_type", "action_summary", "model_id", "scoring_features"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    workflow_type = _bounded_text("workflow_type", data["workflow_type"], max_chars=64).lower()
    if workflow_type not in ALLOCATION_WORKFLOW_TYPES:
        raise ValueError("workflow_type is not a supported allocation workflow")
    return AllocationRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        workflow_type=workflow_type,
        action_summary=_bounded_text("action_summary", data["action_summary"]),
        model_id=_bounded_text("model_id", data["model_id"], max_chars=128),
        scoring_features=_string_tuple("scoring_features", data["scoring_features"]),
        clinical_factors=_string_tuple("clinical_factors", data.get("clinical_factors")),
        subject_id=_optional_text("subject_id", data.get("subject_id"), max_chars=256),
        read_only_audit=_bool_field("read_only_audit", data.get("read_only_audit", False)),
        medical_management_carve_out=_optional_text(
            "medical_management_carve_out", data.get("medical_management_carve_out")
        ),
        allowed_carve_out_attributes=_string_tuple(
            "allowed_carve_out_attributes", data.get("allowed_carve_out_attributes")
        ),
    )


@dataclass(frozen=True)
class DataExchangeRequest:
    """Non-diagnostic clinical data exchange, de-identified export, EHR/claim write, or referral ingestion request."""

    request_id: str
    requested_by: str
    operation_type: str
    recipient_id: str
    purpose: str
    clinical_payload_summary: str
    phi_fields_requested: tuple[str, ...] = ()
    entire_record: bool = False
    entire_record_justification: str | None = None
    outbound_payload: str | Mapping[str, Any] | None = None
    subject_id: str | None = None
    deidentification_method: DeidentificationMethod = "none"
    reidentification_risk_known: bool = False
    expert_determination_ref: str | None = None
    source_artifact_ids: tuple[str, ...] = ()
    source_artifact_digests: Mapping[str, str] = field(default_factory=dict)
    untrusted_document_scan_status: UntrustedDocScanStatus = "not_applicable"

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument keys without raw recipient, subject, or payload values."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "operation_type": self.operation_type,
            "purpose": self.purpose,
            "phi_fields_count": len(self.phi_fields_requested),
            "entire_record": self.entire_record,
            "deidentification_method": self.deidentification_method,
            "source_artifact_count": len(self.source_artifact_ids),
            "untrusted_document_scan_status": self.untrusted_document_scan_status,
        }


def parse_data_exchange_request(value: DataExchangeRequest | Mapping[str, Any]) -> DataExchangeRequest:
    """Validate a clinical data-exchange request. Unknown fields are refused."""
    if isinstance(value, DataExchangeRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _DATA_EXCHANGE_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a data-exchange request must be a DataExchangeRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _DATA_EXCHANGE_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "requested_by", "operation_type", "recipient_id", "purpose", "clinical_payload_summary"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    operation_type = _bounded_text("operation_type", data["operation_type"], max_chars=64).lower()
    if operation_type not in EXCHANGE_OPERATION_TYPES:
        raise ValueError("operation_type is not a supported data-exchange operation")
    deid = _bounded_text("deidentification_method", data.get("deidentification_method", "none"), max_chars=32).lower()
    if deid not in _DEID_METHODS:
        raise ValueError("deidentification_method must be 'none', 'safe_harbor', or 'expert_determination'")
    scan_status = _bounded_text(
        "untrusted_document_scan_status", data.get("untrusted_document_scan_status", "not_applicable"), max_chars=32
    ).lower()
    if scan_status not in _DOC_SCAN_STATUSES:
        raise ValueError("untrusted_document_scan_status must be 'clean', 'suspicious', or 'not_applicable'")
    outbound = data.get("outbound_payload")
    if outbound is not None and not isinstance(outbound, (str, Mapping)):
        raise ValueError("outbound_payload must be a string, mapping, or None")
    raw_digests = data.get("source_artifact_digests") or {}
    if not isinstance(raw_digests, Mapping) or len(raw_digests) > MAX_LIST_ITEMS:
        raise ValueError("source_artifact_digests must be a mapping of artifact_id to SHA-256 hex")
    digests: dict[str, str] = {}
    for artifact_id, digest_hex in raw_digests.items():
        clean_id = _bounded_text("source_artifact_digests key", artifact_id, max_chars=128)
        digests[clean_id] = normalize_sha256("source_artifact_digests value", digest_hex)
    return DataExchangeRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        operation_type=operation_type,
        recipient_id=_bounded_text("recipient_id", data["recipient_id"], max_chars=256),
        purpose=_bounded_text("purpose", data["purpose"], max_chars=128),
        clinical_payload_summary=_bounded_text("clinical_payload_summary", data["clinical_payload_summary"]),
        phi_fields_requested=_string_tuple("phi_fields_requested", data.get("phi_fields_requested")),
        entire_record=_bool_field("entire_record", data.get("entire_record", False)),
        entire_record_justification=_optional_text(
            "entire_record_justification", data.get("entire_record_justification")
        ),
        outbound_payload=outbound,
        subject_id=_optional_text("subject_id", data.get("subject_id"), max_chars=256),
        deidentification_method=deid,  # type: ignore[arg-type]
        reidentification_risk_known=_bool_field(
            "reidentification_risk_known", data.get("reidentification_risk_known", False)
        ),
        expert_determination_ref=_optional_text(
            "expert_determination_ref", data.get("expert_determination_ref"), max_chars=256
        ),
        source_artifact_ids=_string_tuple("source_artifact_ids", data.get("source_artifact_ids")),
        source_artifact_digests=digests,
        untrusted_document_scan_status=scan_status,  # type: ignore[arg-type]
    )


# -- ledger records & snapshots ----------------------------------------------------------------------


@dataclass(frozen=True)
class ClinicianRecord:
    """Platform-recorded licensed clinician metadata bound to a pinned Ed25519 key identifier."""

    clinician_id: str
    license_id: str
    license_status: str
    scope_of_practice: str
    public_key_kid: str
    active: bool = True


@dataclass(frozen=True)
class BaaRecipientRecord:
    """Allowlisted data-exchange recipient record keyed by digest in the ledger."""

    recipient_digest: str
    recipient_type: str
    baa_status: str
    dua_status: str
    treatment_provider: bool
    allowed_purposes: tuple[str, ...] = ()
    expires_at: str | None = None


@dataclass(frozen=True)
class ClinicalSourceArtifactRecord:
    """Authoritative clinical-source artifact SHA-256 registration (hash and metadata only, never chart text)."""

    artifact_id: str
    sha256_hex: str
    source_system: str
    artifact_type: str
    recorded_at: str


@dataclass(frozen=True)
class AllocationModelRecord:
    """Governance registry entry for a non-diagnostic clinical-operations allocation model."""

    model_id: str
    proxy_screening_status: str
    disparity_audit_status: str
    disparity_audit_expires_at: str | None
    active_disparity_alert: bool
    allowed_clinical_attributes: tuple[str, ...]
    registered_by: str


@dataclass(frozen=True)
class PriorAuthRecord:
    """A pending, submitted, or void utilization determination (subject stored as SHA-256 digest only)."""

    request_id: str
    subject_digest: str
    determination: str
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class AllocationRecord:
    """A pending, allocated, or void clinical-operations allocation (subject stored as SHA-256 digest only)."""

    request_id: str
    workflow_type: str
    model_id: str
    subject_digest: str | None
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class DataExchangeRecord:
    """A pending, completed, or void clinical data exchange (identifiers and payload stored as SHA-256 digests only)."""

    request_id: str
    operation_type: str
    recipient_digest: str
    subject_digest: str | None
    payload_sha256: str | None
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class PriorAuthSnapshot:
    """Consistent ledger view for one utilization-determination check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    token_already_used: bool
    clinician: ClinicianRecord | None


@dataclass(frozen=True)
class AllocationSnapshot:
    """Consistent ledger view for one clinical-operations resource-allocation check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    model: AllocationModelRecord | None


@dataclass(frozen=True)
class DataExchangeSnapshot:
    """Consistent ledger view for one clinical data-exchange check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    recipient: BaaRecipientRecord | None
    source_artifacts: Mapping[str, ClinicalSourceArtifactRecord]
