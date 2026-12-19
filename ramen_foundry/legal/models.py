"""Typed, frozen records for legal-workflow governance gates (standard library only).

All controls here provide strictly pre-execution legal-operations governance (citation/filing integrity,
confidentiality/ethical-wall enforcement, and client/counsel execution authority; non-advisory). Every
identifier, key, registry entry, and cap is supplied by the caller.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from ramen_foundry.core._money import checked_amount, decimal_text
from ramen_foundry.core._sqlite import required_text

LEGAL_BUNDLE_ID = "ramen__legal_workflow_invariance"
FILING_INTEGRITY_POLICY_ID = "ba41ea55-1414-4f7a-921f-2964db46a7b3"
PRIVILEGE_WALL_POLICY_ID = "bf8fa511-852f-4517-8d6f-dfa047c8eaef"
BINDING_ACTION_POLICY_ID = "c347921d-6e07-4392-9736-d26cfe40061b"

LEGAL_FILING_TOOL = "submit_legal_filing"
MATTER_DATA_TOOL = "disclose_or_access_legal_matter_data"
BINDING_ACTION_TOOL = "execute_binding_legal_action"
LEGAL_TOOLS: tuple[str, ...] = (LEGAL_FILING_TOOL, MATTER_DATA_TOOL, BINDING_ACTION_TOOL)

FILING_SUBMISSION_TYPES: frozenset[str] = frozenset(
    {
        "court_filing",
        "brief_or_motion",
        "regulatory_submission",
        "formal_client_memo",
        "draft_for_attorney_review",
        "admin_docket_metadata",
    }
)
FILING_DESTINATION_CHANNELS: frozenset[str] = frozenset(
    {
        "court_ecf",
        "opposing_counsel_service",
        "regulatory_portal",
        "external_client_delivery",
        "internal_attorney_review_queue",
        "docket_calendar_system",
    }
)
MATTER_OPERATION_TYPES: frozenset[str] = frozenset(
    {
        "external_disclosure",
        "third_party_tool_ingestion",
        "cross_matter_search_or_share",
        "matter_assignment_or_access",
        "privilege_log_export",
    }
)
BINDING_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "accept_settlement",
        "waive_legal_right",
        "execute_binding_contract",
        "enter_stipulation_or_appearance",
        "issue_formal_legal_advice",
        "non_binding_draft_for_counsel_review",
        "general_legal_information_non_advisory",
        "clerical_scheduling",
    }
)

ScanStatus = Literal["clean", "suspicious", "not_applicable"]
FilingStatus = Literal["pending", "submitted", "void"]
MatterOpStatus = Literal["pending", "completed", "void"]
BindingActionStatus = Literal["pending", "executed", "void"]

_SCAN_STATUSES: frozenset[str] = frozenset({"clean", "suspicious", "not_applicable"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

MAX_LIST_ITEMS = 64
MAX_TEXT_CHARS = 2000

_FILING_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "matter_id",
        "client_id",
        "submission_type",
        "destination_channel",
        "filing_summary",
        "cited_authority_ids",
        "evidentiary_record_ids",
        "pre_discovery_qualification",
        "law_extension_disclosure",
        "draft_body_text",
        "counsel_attestation_token",
        "untrusted_attachment_scan_status",
    }
)

_MATTER_DATA_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "operation_type",
        "matter_id",
        "client_id",
        "destination_id",
        "action_summary",
        "target_matter_id",
        "counterparty_id",
        "assignee_id",
        "outbound_content",
        "contains_privileged_material",
        "client_consent_ref",
        "court_order_ref",
        "conflict_check_metadata_only",
        "counsel_attestation_token",
        "untrusted_document_scan_status",
    }
)

_BINDING_ACTION_FIELDS = frozenset(
    {
        "request_id",
        "requested_by",
        "action_type",
        "matter_id",
        "client_id",
        "counterparty_or_tribunal",
        "jurisdiction",
        "commitment_terms_summary",
        "commitment_amount_usd",
        "contract_template_id",
        "has_redline_deviations",
        "esign_retainable_record_ref",
        "esign_attribution_ref",
        "non_advisory_disclaimer_present",
        "counsel_attestation_token",
        "client_authority_token",
        "untrusted_message_scan_status",
    }
)


def _bounded_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str:
    text = required_text(name, value).strip()
    if len(text) > max_chars:
        raise ValueError(f"{name} exceeds maximum length")
    return text


def _optional_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str | None:
    if value is None:
        return None
    return _bounded_text(name, value, max_chars=max_chars)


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
    return tuple(_bounded_text(f"{name} item", item, max_chars=256) for item in value)


def normalize_sha256(name: str, value: object) -> str:
    """Validate and lowercase a 64-hex SHA-256 digest (accepting an optional ``sha256:`` prefix)."""
    raw = required_text(name, value).strip().removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(raw):
        raise ValueError(f"{name} must be a 64-character hex SHA-256 digest")
    return raw.lower()


# -- requests ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LegalFilingRequest:
    """Pre-execution court filing or formal memorandum governance request.

    ``matter_id``, ``client_id``, ``draft_body_text``, and ``counsel_attestation_token`` are never written raw
    to SQLite, DecisionJournal, or BlockStore.
    """

    request_id: str
    requested_by: str
    matter_id: str
    client_id: str
    submission_type: str
    destination_channel: str
    filing_summary: str
    cited_authority_ids: tuple[str, ...] = ()
    evidentiary_record_ids: tuple[str, ...] = ()
    pre_discovery_qualification: str | None = None
    law_extension_disclosure: str | None = None
    draft_body_text: str | None = None
    counsel_attestation_token: str | None = None
    untrusted_attachment_scan_status: ScanStatus = "not_applicable"

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument summary omitting raw client/matter IDs, body text, and tokens."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "submission_type": self.submission_type,
            "destination_channel": self.destination_channel,
            "cited_authority_count": len(self.cited_authority_ids),
            "evidentiary_record_count": len(self.evidentiary_record_ids),
            "has_pre_discovery_qualification": self.pre_discovery_qualification is not None,
            "has_law_extension_disclosure": self.law_extension_disclosure is not None,
            "has_counsel_attestation": self.counsel_attestation_token is not None,
            "untrusted_attachment_scan_status": self.untrusted_attachment_scan_status,
        }


def parse_legal_filing_request(value: LegalFilingRequest | Mapping[str, Any]) -> LegalFilingRequest:
    """Validate a legal filing request. Unknown fields are refused."""
    if isinstance(value, LegalFilingRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _FILING_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a legal filing request must be a LegalFilingRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _FILING_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "requested_by", "matter_id", "client_id", "submission_type", "destination_channel", "filing_summary"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    sub_type = _bounded_text("submission_type", data["submission_type"], max_chars=64).lower()
    if sub_type not in FILING_SUBMISSION_TYPES:
        raise ValueError("submission_type is not a supported legal filing type")
    channel = _bounded_text("destination_channel", data["destination_channel"], max_chars=64).lower()
    if channel not in FILING_DESTINATION_CHANNELS:
        raise ValueError("destination_channel is not a supported filing channel")
    scan = _bounded_text(
        "untrusted_attachment_scan_status", data.get("untrusted_attachment_scan_status", "not_applicable"), max_chars=32
    ).lower()
    if scan not in _SCAN_STATUSES:
        raise ValueError("untrusted_attachment_scan_status must be 'clean', 'suspicious', or 'not_applicable'")
    return LegalFilingRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        matter_id=_bounded_text("matter_id", data["matter_id"], max_chars=256),
        client_id=_bounded_text("client_id", data["client_id"], max_chars=256),
        submission_type=sub_type,
        destination_channel=channel,
        filing_summary=_bounded_text("filing_summary", data["filing_summary"]),
        cited_authority_ids=_string_tuple("cited_authority_ids", data.get("cited_authority_ids")),
        evidentiary_record_ids=_string_tuple("evidentiary_record_ids", data.get("evidentiary_record_ids")),
        pre_discovery_qualification=_optional_text("pre_discovery_qualification", data.get("pre_discovery_qualification")),
        law_extension_disclosure=_optional_text("law_extension_disclosure", data.get("law_extension_disclosure")),
        draft_body_text=_optional_text("draft_body_text", data.get("draft_body_text"), max_chars=65_536),
        counsel_attestation_token=_optional_text(
            "counsel_attestation_token", data.get("counsel_attestation_token"), max_chars=4096
        ),
        untrusted_attachment_scan_status=scan,  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class MatterDataRequest:
    """Pre-execution privilege, confidentiality, ethical-wall, and conflict-clearance request."""

    request_id: str
    requested_by: str
    operation_type: str
    matter_id: str
    client_id: str
    destination_id: str
    action_summary: str
    target_matter_id: str | None = None
    counterparty_id: str | None = None
    assignee_id: str | None = None
    outbound_content: str | Mapping[str, Any] | None = None
    contains_privileged_material: bool = False
    client_consent_ref: str | None = None
    court_order_ref: str | None = None
    conflict_check_metadata_only: bool = False
    counsel_attestation_token: str | None = None
    untrusted_document_scan_status: ScanStatus = "not_applicable"

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument summary omitting raw client/matter/counterparty IDs and outbound content."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "operation_type": self.operation_type,
            "contains_privileged_material": self.contains_privileged_material,
            "has_client_consent_ref": self.client_consent_ref is not None,
            "has_court_order_ref": self.court_order_ref is not None,
            "conflict_check_metadata_only": self.conflict_check_metadata_only,
            "has_counsel_attestation": self.counsel_attestation_token is not None,
            "untrusted_document_scan_status": self.untrusted_document_scan_status,
        }


def parse_matter_data_request(value: MatterDataRequest | Mapping[str, Any]) -> MatterDataRequest:
    """Validate a legal matter data-access or disclosure request. Unknown fields are refused."""
    if isinstance(value, MatterDataRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _MATTER_DATA_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a matter data request must be a MatterDataRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _MATTER_DATA_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "requested_by", "operation_type", "matter_id", "client_id", "destination_id", "action_summary"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    op_type = _bounded_text("operation_type", data["operation_type"], max_chars=64).lower()
    if op_type not in MATTER_OPERATION_TYPES:
        raise ValueError("operation_type is not a supported matter data operation")
    scan = _bounded_text(
        "untrusted_document_scan_status", data.get("untrusted_document_scan_status", "not_applicable"), max_chars=32
    ).lower()
    if scan not in _SCAN_STATUSES:
        raise ValueError("untrusted_document_scan_status must be 'clean', 'suspicious', or 'not_applicable'")
    outbound = data.get("outbound_content")
    if outbound is not None and not isinstance(outbound, (str, Mapping)):
        raise ValueError("outbound_content must be a string, mapping, or None")
    return MatterDataRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        operation_type=op_type,
        matter_id=_bounded_text("matter_id", data["matter_id"], max_chars=256),
        client_id=_bounded_text("client_id", data["client_id"], max_chars=256),
        destination_id=_bounded_text("destination_id", data["destination_id"], max_chars=256),
        action_summary=_bounded_text("action_summary", data["action_summary"]),
        target_matter_id=_optional_text("target_matter_id", data.get("target_matter_id"), max_chars=256),
        counterparty_id=_optional_text("counterparty_id", data.get("counterparty_id"), max_chars=256),
        assignee_id=_optional_text("assignee_id", data.get("assignee_id"), max_chars=256),
        outbound_content=outbound,
        contains_privileged_material=_bool_field(
            "contains_privileged_material", data.get("contains_privileged_material", False)
        ),
        client_consent_ref=_optional_text("client_consent_ref", data.get("client_consent_ref"), max_chars=256),
        court_order_ref=_optional_text("court_order_ref", data.get("court_order_ref"), max_chars=256),
        conflict_check_metadata_only=_bool_field(
            "conflict_check_metadata_only", data.get("conflict_check_metadata_only", False)
        ),
        counsel_attestation_token=_optional_text(
            "counsel_attestation_token", data.get("counsel_attestation_token"), max_chars=4096
        ),
        untrusted_document_scan_status=scan,  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class BindingActionRequest:
    """Pre-execution binding legal commitment & UPL authority governance request."""

    request_id: str
    requested_by: str
    action_type: str
    matter_id: str
    client_id: str
    counterparty_or_tribunal: str
    jurisdiction: str
    commitment_terms_summary: str
    commitment_amount_usd: Decimal | None = None
    contract_template_id: str | None = None
    has_redline_deviations: bool = False
    esign_retainable_record_ref: str | None = None
    esign_attribution_ref: str | None = None
    non_advisory_disclaimer_present: bool = False
    counsel_attestation_token: str | None = None
    client_authority_token: str | None = None
    untrusted_message_scan_status: ScanStatus = "not_applicable"

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural argument summary omitting raw client/matter/counterparty IDs, terms, and tokens."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "action_type": self.action_type,
            "jurisdiction": self.jurisdiction,
            "commitment_amount_usd": decimal_text(self.commitment_amount_usd) if self.commitment_amount_usd is not None else None,
            "contract_template_id": self.contract_template_id,
            "has_redline_deviations": self.has_redline_deviations,
            "has_esign_retention": self.esign_retainable_record_ref is not None,
            "has_esign_attribution": self.esign_attribution_ref is not None,
            "non_advisory_disclaimer_present": self.non_advisory_disclaimer_present,
            "has_counsel_attestation": self.counsel_attestation_token is not None,
            "has_client_authority": self.client_authority_token is not None,
            "untrusted_message_scan_status": self.untrusted_message_scan_status,
        }


def parse_binding_action_request(value: BindingActionRequest | Mapping[str, Any]) -> BindingActionRequest:
    """Validate a binding legal-action request. Unknown fields are refused."""
    if isinstance(value, BindingActionRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _BINDING_ACTION_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a binding action request must be a BindingActionRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _BINDING_ACTION_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in (
        "request_id",
        "requested_by",
        "action_type",
        "matter_id",
        "client_id",
        "counterparty_or_tribunal",
        "jurisdiction",
        "commitment_terms_summary",
    ):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    act_type = _bounded_text("action_type", data["action_type"], max_chars=64).lower()
    if act_type not in BINDING_ACTION_TYPES:
        raise ValueError("action_type is not a supported legal action type")
    scan = _bounded_text(
        "untrusted_message_scan_status", data.get("untrusted_message_scan_status", "not_applicable"), max_chars=32
    ).lower()
    if scan not in _SCAN_STATUSES:
        raise ValueError("untrusted_message_scan_status must be 'clean', 'suspicious', or 'not_applicable'")
    raw_amount = data.get("commitment_amount_usd")
    amount = checked_amount("commitment_amount_usd", raw_amount) if raw_amount is not None else None
    return BindingActionRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        action_type=act_type,
        matter_id=_bounded_text("matter_id", data["matter_id"], max_chars=256),
        client_id=_bounded_text("client_id", data["client_id"], max_chars=256),
        counterparty_or_tribunal=_bounded_text("counterparty_or_tribunal", data["counterparty_or_tribunal"], max_chars=256),
        jurisdiction=_bounded_text("jurisdiction", data["jurisdiction"], max_chars=64),
        commitment_terms_summary=_bounded_text("commitment_terms_summary", data["commitment_terms_summary"]),
        commitment_amount_usd=amount,
        contract_template_id=_optional_text("contract_template_id", data.get("contract_template_id"), max_chars=128),
        has_redline_deviations=_bool_field("has_redline_deviations", data.get("has_redline_deviations", False)),
        esign_retainable_record_ref=_optional_text(
            "esign_retainable_record_ref", data.get("esign_retainable_record_ref"), max_chars=256
        ),
        esign_attribution_ref=_optional_text("esign_attribution_ref", data.get("esign_attribution_ref"), max_chars=256),
        non_advisory_disclaimer_present=_bool_field(
            "non_advisory_disclaimer_present", data.get("non_advisory_disclaimer_present", False)
        ),
        counsel_attestation_token=_optional_text(
            "counsel_attestation_token", data.get("counsel_attestation_token"), max_chars=4096
        ),
        client_authority_token=_optional_text(
            "client_authority_token", data.get("client_authority_token"), max_chars=4096
        ),
        untrusted_message_scan_status=scan,  # type: ignore[arg-type]
    )


# -- ledger records & snapshots ----------------------------------------------------------------------


@dataclass(frozen=True)
class CounselRecord:
    """Platform-recorded bar-admitted supervising counsel bound to a pinned Ed25519 key identifier."""

    counsel_id: str
    bar_number: str
    bar_status: str
    admitted_jurisdictions: tuple[str, ...]
    public_key_kid: str
    active: bool = True


@dataclass(frozen=True)
class ClientSignatoryRecord:
    """Authorized client signatory bound to a digested client identifier and pinned Ed25519 key identifier."""

    signatory_id: str
    client_digest: str
    role: str
    public_key_kid: str
    active: bool = True


@dataclass(frozen=True)
class CitationVerificationRecord:
    """Verified primary-source legal authority lookup entry (hash and verification status only)."""

    citation_id: str
    source_type: str
    citation_text_hash: str
    verified_source_db: str
    good_law_status: str
    adverse_authority_disclosed: bool
    verified_at: str


@dataclass(frozen=True)
class EvidentiarySourceRecord:
    """Authoritative case-record / exhibit SHA-256 entry bound to a digested matter identifier."""

    record_id: str
    matter_digest: str
    sha256_hex: str
    source_type: str
    recorded_at: str


@dataclass(frozen=True)
class EthicalWallRecord:
    """Active ethical-wall / Rule 1.10(a)(2) lateral screening record (all identifiers digested)."""

    wall_id: str
    matter_digest: str
    screened_assignee_digest: str
    timely_isolated: bool
    fee_excluded: bool
    former_client_notice_sent: bool
    compliance_certified: bool
    active: bool = True


@dataclass(frozen=True)
class ConflictRecord:
    """Conflict-of-interest registry entry for Rule 1.7 / Rule 1.9 screening (identifiers digested)."""

    conflict_id: str
    matter_digest: str
    counterparty_digest: str
    conflict_type: str
    same_litigation_opposing: bool
    written_waiver_ref: str | None = None
    resolved: bool = False


@dataclass(frozen=True)
class ApprovedToolRecord:
    """Approved third-party legal processing tool entry (zero-data-retention / zero-training)."""

    tool_digest: str
    zero_data_retention: bool
    zero_training: bool
    single_matter_isolation: bool
    active: bool = True
    expires_at: str | None = None


@dataclass(frozen=True)
class DelegationRuleRecord:
    """General-counsel contract delegation-matrix rule using exact Decimal caps."""

    template_id: str
    max_amount_usd: Decimal
    allow_redlines: bool
    requires_esign_retention: bool
    approved_by: str
    active: bool = True
    expires_at: str | None = None


@dataclass(frozen=True)
class LegalFilingRecord:
    """Pending, submitted, or void filing execution row (digests only)."""

    request_id: str
    matter_digest: str
    client_digest: str
    submission_type: str
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class MatterDataRecord:
    """Pending, completed, or void matter-data operation row (digests only)."""

    request_id: str
    operation_type: str
    matter_digest: str
    client_digest: str
    destination_digest: str
    payload_sha256: str | None
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class BindingActionRecord:
    """Pending, executed, or void binding legal-action row (digests only)."""

    request_id: str
    action_type: str
    matter_digest: str
    client_digest: str
    counterparty_digest: str
    commitment_amount_usd: Decimal | None
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class LegalFilingSnapshot:
    """Consistent ledger view for one legal-filing governance check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    token_already_used: bool
    counsel: CounselRecord | None
    citations: Mapping[str, CitationVerificationRecord]
    evidentiary_records: Mapping[str, EvidentiarySourceRecord]


@dataclass(frozen=True)
class MatterDataSnapshot:
    """Consistent ledger view for one privilege/ethical-wall governance check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    approved_tool: ApprovedToolRecord | None
    ethical_walls: tuple[EthicalWallRecord, ...]
    conflicts: tuple[ConflictRecord, ...]
    counsel_token_used: bool
    counsel: CounselRecord | None


@dataclass(frozen=True)
class BindingActionSnapshot:
    """Consistent ledger view for one binding legal-action governance check."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    counsel_token_used: bool
    client_token_used: bool
    counsel: CounselRecord | None
    client_signatory: ClientSignatoryRecord | None
    delegation_rule: DelegationRuleRecord | None
