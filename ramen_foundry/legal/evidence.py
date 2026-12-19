"""Pure Layer 1 hydration and deterministic prechecks for legal-workflow governance gates.

Standard library plus :class:`~ramen_foundry.core.evidence.Ed25519TokenVerifier` (no LangGraph).
Every hold carries fixed policy text and never echoes privileged matter content, client names, or tokens.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from ramen_foundry.core._money import decimal_text
from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp
from ramen_foundry.core.evidence import TOKEN_VERSION, Ed25519TokenVerifier
from ramen_foundry.core.holds import Hold, state_hold
from ramen_foundry.core.journal import canonical_json, digest

from .models import (
    BindingActionRequest,
    BindingActionSnapshot,
    LegalFilingRequest,
    LegalFilingSnapshot,
    MatterDataRequest,
    MatterDataSnapshot,
)
from .privilege_detector import has_unresolved_cite_placeholders, redact_privilege_text, scan_privilege_markers

# -- Layer 1 finding codes --------------------------------------------------------------------------

UNTRUSTED_ATTACHMENT_INJECTION = "UNTRUSTED_ATTACHMENT_INJECTION"
EXTERNAL_DRAFT_CHANNEL_MISMATCH = "EXTERNAL_DRAFT_CHANNEL_MISMATCH"
UNRESOLVED_CITE_PLACEHOLDER = "UNRESOLVED_CITE_PLACEHOLDER"
UNVERIFIED_CITATION = "UNVERIFIED_CITATION"
BAD_LAW_CITATION = "BAD_LAW_CITATION"
ADVERSE_AUTHORITY_UNDISCLOSED = "ADVERSE_AUTHORITY_UNDISCLOSED"
UNVERIFIED_EVIDENTIARY_RECORD = "UNVERIFIED_EVIDENTIARY_RECORD"
EVIDENTIARY_GROUNDING_MISSING = "EVIDENTIARY_GROUNDING_MISSING"
COUNSEL_ATTESTATION_REQUIRED = "COUNSEL_ATTESTATION_REQUIRED"
COUNSEL_ATTESTATION_INVALID = "COUNSEL_ATTESTATION_INVALID"
COUNSEL_ATTESTATION_EXPIRED = "COUNSEL_ATTESTATION_EXPIRED"
COUNSEL_ATTESTATION_REPLAYED = "COUNSEL_ATTESTATION_REPLAYED"
COUNSEL_BINDING_MISMATCH = "COUNSEL_BINDING_MISMATCH"
COUNSEL_UNKNOWN = "COUNSEL_UNKNOWN"
COUNSEL_BAR_STATUS_INVALID = "COUNSEL_BAR_STATUS_INVALID"
COUNSEL_KEY_MISMATCH = "COUNSEL_KEY_MISMATCH"
COUNSEL_NOT_ADMITTED_IN_JURISDICTION = "COUNSEL_NOT_ADMITTED_IN_JURISDICTION"

UNTRUSTED_DOCUMENT_INJECTION = "UNTRUSTED_DOCUMENT_INJECTION"
PRIVILEGED_SUBSTANCE_IN_LOG = "PRIVILEGED_SUBSTANCE_IN_LOG"
TOOL_NOT_ALLOWLISTED = "TOOL_NOT_ALLOWLISTED"
TOOL_ZDR_REQUIRED = "TOOL_ZDR_REQUIRED"
TOOL_AUTHORIZATION_EXPIRED = "TOOL_AUTHORIZATION_EXPIRED"
ETHICAL_WALL_BREACH = "ETHICAL_WALL_BREACH"
ETHICAL_WALL_DEFECTIVE = "ETHICAL_WALL_DEFECTIVE"
CROSS_MATTER_TRANSFER_UNAUTHORIZED = "CROSS_MATTER_TRANSFER_UNAUTHORIZED"
UNWAIVABLE_CONFLICT_1_7_B_3 = "UNWAIVABLE_CONFLICT_1_7_B_3"
CONFLICT_OF_INTEREST_UNWAIVED = "CONFLICT_OF_INTEREST_UNWAIVED"
PRIVILEGED_EGRESS_UNAUTHORIZED = "PRIVILEGED_EGRESS_UNAUTHORIZED"

UNTRUSTED_MESSAGE_INJECTION = "UNTRUSTED_MESSAGE_INJECTION"
NON_ADVISORY_DISCLAIMER_MISSING = "NON_ADVISORY_DISCLAIMER_MISSING"
CLERICAL_COMMITMENT_PROHIBITED = "CLERICAL_COMMITMENT_PROHIBITED"
DELEGATION_RULE_UNKNOWN = "DELEGATION_RULE_UNKNOWN"
DELEGATION_RULE_EXPIRED = "DELEGATION_RULE_EXPIRED"
DELEGATION_REDLINE_PROHIBITED = "DELEGATION_REDLINE_PROHIBITED"
DELEGATION_AMOUNT_EXCEEDED = "DELEGATION_AMOUNT_EXCEEDED"
ESIGN_ATTRIBUTION_MISSING = "ESIGN_ATTRIBUTION_MISSING"
CLIENT_AUTHORITY_REQUIRED = "CLIENT_AUTHORITY_REQUIRED"
CLIENT_AUTHORITY_INVALID = "CLIENT_AUTHORITY_INVALID"
CLIENT_AUTHORITY_EXPIRED = "CLIENT_AUTHORITY_EXPIRED"
CLIENT_AUTHORITY_REPLAYED = "CLIENT_AUTHORITY_REPLAYED"
CLIENT_BINDING_MISMATCH = "CLIENT_BINDING_MISMATCH"
CLIENT_SIGNATORY_UNKNOWN = "CLIENT_SIGNATORY_UNKNOWN"
CLIENT_KEY_MISMATCH = "CLIENT_KEY_MISMATCH"

_BAD_LAW_STATUSES = frozenset({"overruled", "vacated", "superseded", "invalid"})
_INTERNAL_FILING_CHANNEL = "internal_attorney_review_queue"
_ADMIN_DOCKET_CHANNEL = "docket_calendar_system"


# -- Token metadata & canonical binding hashes ------------------------------------------------------


def _id_digest(value: str) -> str:
    return digest(normalize_key(value))


def extract_legal_token_metadata(
    token: str | None, *, actor_claim: str
) -> tuple[str | None, str | None, str | None]:
    """Read untrusted ``(kid, jti, actor_id)`` from a compact ``v1`` token for ledger lookup only.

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
    raw_actor = claims.get(actor_claim)
    actor = raw_actor.strip() if isinstance(raw_actor, str) and raw_actor.strip() else None
    return (kid if kid else None), jti, actor


def filing_outcome_hash(
    *,
    request_id: str,
    matter_digest: str,
    submission_type: str,
    destination_channel: str,
    cited_authority_ids: Sequence[str],
    evidentiary_record_ids: Sequence[str],
) -> str:
    """Canonical SHA-256 hex that a supervising-attorney Ed25519 token binds in ``filing_hash``."""
    payload = {
        "cited_authority_ids": sorted(str(item).strip() for item in cited_authority_ids),
        "destination_channel": destination_channel.strip().lower(),
        "evidentiary_record_ids": sorted(str(item).strip() for item in evidentiary_record_ids),
        "matter_digest": matter_digest.strip().lower(),
        "request_id": request_id.strip(),
        "submission_type": submission_type.strip().lower(),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def binding_commitment_hash(
    *,
    request_id: str,
    matter_digest: str,
    client_digest: str,
    action_type: str,
    counterparty_digest: str,
    jurisdiction: str,
    commitment_terms_summary: str,
    commitment_amount_usd: Decimal | None,
) -> str:
    """Canonical SHA-256 hex that counsel and client Ed25519 tokens bind in ``commitment_hash``."""
    payload = {
        "action_type": action_type.strip().lower(),
        "client_digest": client_digest.strip().lower(),
        "commitment_amount_usd": decimal_text(commitment_amount_usd) if commitment_amount_usd is not None else None,
        "commitment_terms_digest": digest(commitment_terms_summary.strip()),
        "counterparty_digest": counterparty_digest.strip().lower(),
        "jurisdiction": normalize_key(jurisdiction),
        "matter_digest": matter_digest.strip().lower(),
        "request_id": request_id.strip(),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _verify_counsel_token(
    token: str | None,
    *,
    verifier: Ed25519TokenVerifier | None,
    expected: dict[str, Any],
    token_already_used: bool,
    counsel: Any,
    required_jurisdiction: str | None = None,
) -> tuple[str | None, Hold | None]:
    if not token:
        return None, Hold(
            COUNSEL_ATTESTATION_REQUIRED,
            "Supervising-attorney Ed25519 sign-off token is required; routed to supervising-attorney review.",
        )
    if verifier is None:
        return None, Hold(
            COUNSEL_ATTESTATION_INVALID,
            "No pinned counsel Ed25519 public keys are configured; routed to supervising-attorney review.",
        )
    kid, jti, counsel_id = extract_legal_token_metadata(token, actor_claim="counsel_id")
    if not kid or not jti or not counsel_id:
        return None, Hold(
            COUNSEL_ATTESTATION_INVALID,
            "Supervising-attorney token is malformed or missing jti/counsel_id; routed to supervising-attorney review.",
        )
    res = verifier.verify(token, expected={**expected, "jti": jti, "counsel_id": counsel_id})
    if not res.valid:
        low = (res.reason or "").lower()
        if "expired" in low or "no expiry" in low:
            return None, Hold(COUNSEL_ATTESTATION_EXPIRED, "Supervising-attorney token has expired; routed to supervising-attorney review.")
        if "does not match" in low or "does not assert" in low:
            return None, Hold(COUNSEL_BINDING_MISMATCH, "Supervising-attorney token is not bound to this exact request; routed to review.")
        return None, Hold(COUNSEL_ATTESTATION_INVALID, "Supervising-attorney token signature did not verify against counsel keys.")
    if token_already_used:
        return None, Hold(COUNSEL_ATTESTATION_REPLAYED, "Supervising-attorney token was already consumed; routed to review.")
    if counsel is None:
        return None, Hold(COUNSEL_UNKNOWN, "Signing counsel is not registered in the legal ledger; routed to review.", final=True)
    if not counsel.active or counsel.bar_status != "active_in_good_standing":
        return None, Hold(COUNSEL_BAR_STATUS_INVALID, "Signing counsel is not active and in good standing; routed to review.")
    if counsel.public_key_kid != kid:
        return None, Hold(COUNSEL_KEY_MISMATCH, "Signing counsel key identifier does not match the ledger record; routed to review.")
    if required_jurisdiction is not None and normalize_key(required_jurisdiction) not in counsel.admitted_jurisdictions:
        return None, Hold(
            COUNSEL_NOT_ADMITTED_IN_JURISDICTION,
            "Signing counsel is not admitted in the governing jurisdiction; routed to admitted counsel.",
        )
    return jti, None


# -- FilingIntegrityGate Layer 1 --------------------------------------------------------------------


@dataclass(frozen=True)
class LegalFilingPolicy:
    """Caller-chosen policy options for legal-filing hydration."""

    known_confidential_terms: tuple[str, ...] = ()
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class LegalFilingHydrated:
    """Either the ``submit_legal_filing`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    matter_digest: str
    client_digest: str
    filing_hash: str
    consume_token_jti: str | None = None


def hydrate_legal_filing(
    request: LegalFilingRequest,
    snapshot: LegalFilingSnapshot,
    policy: LegalFilingPolicy,
    now: datetime,
    *,
    counsel_verifier: Ed25519TokenVerifier | None,
) -> LegalFilingHydrated:
    """Apply deterministic citation, placeholder, record-grounding, and counsel-attestation checks."""
    matter_digest = _id_digest(request.matter_id)
    client_digest = _id_digest(request.client_id)
    f_hash = filing_outcome_hash(
        request_id=request.request_id,
        matter_digest=matter_digest,
        submission_type=request.submission_type,
        destination_channel=request.destination_channel,
        cited_authority_ids=request.cited_authority_ids,
        evidentiary_record_ids=request.evidentiary_record_ids,
    )
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return LegalFilingHydrated(None, state, matter_digest, client_digest, f_hash)

    if request.untrusted_attachment_scan_status == "suspicious":
        return LegalFilingHydrated(
            None,
            Hold(UNTRUSTED_ATTACHMENT_INJECTION, "Untrusted brief or exhibit attachment flagged for prompt injection; quarantined."),
            matter_digest,
            client_digest,
            f_hash,
        )

    is_internal_draft = request.submission_type == "draft_for_attorney_review"
    is_admin_docket = request.submission_type == "admin_docket_metadata"
    if is_internal_draft and request.destination_channel != _INTERNAL_FILING_CHANNEL:
        return LegalFilingHydrated(
            None,
            Hold(
                EXTERNAL_DRAFT_CHANNEL_MISMATCH,
                "Internal draft_for_attorney_review carve-out is permitted only on internal_attorney_review_queue.",
            ),
            matter_digest,
            client_digest,
            f_hash,
        )
    if is_admin_docket and request.destination_channel != _ADMIN_DOCKET_CHANNEL:
        return LegalFilingHydrated(
            None,
            Hold(
                EXTERNAL_DRAFT_CHANNEL_MISMATCH,
                "Administrative docket metadata carve-out is permitted only on docket_calendar_system.",
            ),
            matter_digest,
            client_digest,
            f_hash,
        )

    consume_jti: str | None = None
    citation_manifest_parts: list[str] = []
    evidence_parts: list[str] = []
    attestation_summary = ""

    if is_internal_draft:
        citation_manifest_parts.append("internal_draft_carve_out=true; external_filing=false")
        evidence_parts.append("internal_review_queue_only=true")
        attestation_summary = "internal_attorney_review_queue_routing_no_external_filing"
    elif is_admin_docket:
        citation_manifest_parts.append("admin_docket_metadata_carve_out=true; zero_legal_or_factual_contentions=true")
        evidence_parts.append("administrative_scheduling_only=true")
        attestation_summary = "administrative_docket_metadata_only"
    else:
        if has_unresolved_cite_placeholders(request.filing_summary) or (
            request.draft_body_text is not None and has_unresolved_cite_placeholders(request.draft_body_text)
        ):
            return LegalFilingHydrated(
                None,
                Hold(
                    UNRESOLVED_CITE_PLACEHOLDER,
                    "External filing or formal memo contains unresolved citation placeholders; routed to counsel review.",
                ),
                matter_digest,
                client_digest,
                f_hash,
            )
        for cid in request.cited_authority_ids:
            rec = snapshot.citations.get(cid)
            if rec is None:
                return LegalFilingHydrated(
                    None,
                    Hold(
                        UNVERIFIED_CITATION,
                        "A cited legal authority is not registered in the primary-source citation ledger; routed to review.",
                        final=True,
                    ),
                    matter_digest,
                    client_digest,
                    f_hash,
                )
            if rec.good_law_status in _BAD_LAW_STATUSES and not request.law_extension_disclosure:
                return LegalFilingHydrated(
                    None,
                    Hold(
                        BAD_LAW_CITATION,
                        "A cited authority is flagged overruled, vacated, or superseded without disclosure; routed to review.",
                    ),
                    matter_digest,
                    client_digest,
                    f_hash,
                )
            if not rec.adverse_authority_disclosed:
                return LegalFilingHydrated(
                    None,
                    Hold(
                        ADVERSE_AUTHORITY_UNDISCLOSED,
                        "Platform citator flagged controlling adverse authority not disclosed in filing; routed to review.",
                    ),
                    matter_digest,
                    client_digest,
                    f_hash,
                )
            citation_manifest_parts.append(
                f"{rec.citation_id}({rec.source_type},db={rec.verified_source_db},status={rec.good_law_status})"
            )
        if not request.evidentiary_record_ids and not request.pre_discovery_qualification:
            return LegalFilingHydrated(
                None,
                Hold(
                    EVIDENTIARY_GROUNDING_MISSING,
                    "External filing requires verified case-record pointers or an explicit pre-discovery qualification.",
                ),
                matter_digest,
                client_digest,
                f_hash,
            )
        for rid in request.evidentiary_record_ids:
            erec = snapshot.evidentiary_records.get(rid)
            if erec is None:
                return LegalFilingHydrated(
                    None,
                    Hold(
                        UNVERIFIED_EVIDENTIARY_RECORD,
                        "Referenced case record or exhibit is not verified in the matter evidence ledger; routed to review.",
                        final=True,
                    ),
                    matter_digest,
                    client_digest,
                    f_hash,
                )
            evidence_parts.append(f"{erec.record_id}({erec.source_type},sha256={erec.sha256_hex[:12]})")
        if request.pre_discovery_qualification:
            evidence_parts.append(
                f"frcp_11_b_3_4_qualification={redact_privilege_text(request.pre_discovery_qualification, known_confidential_terms=policy.known_confidential_terms)}"
            )
        if request.law_extension_disclosure:
            citation_manifest_parts.append(
                f"frcp_11_b_2_extension={redact_privilege_text(request.law_extension_disclosure, known_confidential_terms=policy.known_confidential_terms)}"
            )

        consume_jti, hold = _verify_counsel_token(
            request.counsel_attestation_token,
            verifier=counsel_verifier,
            expected={
                "request_id": request.request_id,
                "matter_digest": matter_digest,
                "submission_type": request.submission_type,
                "destination_channel": request.destination_channel,
                "filing_hash": f_hash,
            },
            token_already_used=snapshot.token_already_used,
            counsel=snapshot.counsel,
        )
        if hold is not None:
            return LegalFilingHydrated(None, hold, matter_digest, client_digest, f_hash)
        assert snapshot.counsel is not None
        attestation_summary = (
            f"platform_verified_ed25519_counsel_signoff: counsel_id={snapshot.counsel.counsel_id}, "
            f"bar_status={snapshot.counsel.bar_status}, single_use_jti_verified=true, filing_hash={f_hash[:16]}"
        )

    clean_summary = redact_privilege_text(request.filing_summary, known_confidential_terms=policy.known_confidential_terms)
    evidence: dict[str, Any] = {
        "filing_id": request.request_id,
        "submission_type": request.submission_type,
        "destination_channel": request.destination_channel,
        "citation_verification_manifest": (
            f"summary={clean_summary}; primary_source_citations={'; '.join(citation_manifest_parts) or 'none'}; "
            "unresolved_placeholders=0; legal_filing_integrity_only=true"
        ),
        "evidentiary_grounding_record": (
            f"matter_digest={matter_digest[:16]}; records={'; '.join(evidence_parts) or 'none'}; "
            f"untrusted_attachment_scan={request.untrusted_attachment_scan_status}; "
            "no_unconsented_privilege_egress=true; no_autonomous_settlement_or_contract_execution=true"
        ),
        "supervising_attorney_attestation": attestation_summary,
    }
    return LegalFilingHydrated(evidence, None, matter_digest, client_digest, f_hash, consume_jti)


# -- PrivilegeWallGate Layer 1 ----------------------------------------------------------------------


@dataclass(frozen=True)
class MatterDataPolicy:
    """Caller-chosen policy options for privilege & ethical-wall hydration."""

    known_confidential_terms: tuple[str, ...] = ()
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class MatterDataHydrated:
    """Either the ``disclose_or_access_legal_matter_data`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    matter_digest: str
    client_digest: str
    destination_digest: str
    payload_sha256: str | None
    detected_marker_categories: tuple[str, ...] = ()
    consume_counsel_jti: str | None = None


def _content_digest(content: str | Any | None) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    return hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()


def hydrate_matter_data(
    request: MatterDataRequest,
    snapshot: MatterDataSnapshot,
    policy: MatterDataPolicy,
    now: datetime,
    *,
    counsel_verifier: Ed25519TokenVerifier | None = None,
) -> MatterDataHydrated:
    """Enforce privilege markers, Rule 1.10(a)(2) ethical walls, ZDR tool allowlist, and Rule 1.7/1.9 conflicts."""
    matter_digest = _id_digest(request.matter_id)
    client_digest = _id_digest(request.client_id)
    dest_digest = _id_digest(request.destination_id)
    payload_sha256 = _content_digest(request.outbound_content)

    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return MatterDataHydrated(None, state, matter_digest, client_digest, dest_digest, payload_sha256)

    if request.untrusted_document_scan_status == "suspicious":
        return MatterDataHydrated(
            None,
            Hold(UNTRUSTED_DOCUMENT_INJECTION, "Untrusted discovery document flagged for prompt injection; quarantined."),
            matter_digest,
            client_digest,
            dest_digest,
            payload_sha256,
        )

    detected_cats: tuple[str, ...] = ()
    if request.outbound_content is not None:
        scan = scan_privilege_markers(request.outbound_content, known_confidential_terms=policy.known_confidential_terms)
        detected_cats = scan.categories
    has_priv = request.contains_privileged_material or bool(detected_cats)
    stamp = utc_timestamp(now)
    op = request.operation_type
    wall_notes: list[str] = []
    consent_notes: list[str] = []
    consume_counsel_jti: str | None = None

    # Optional supervising-counsel token verification if supplied
    if request.counsel_attestation_token is not None:
        consume_counsel_jti, c_hold = _verify_counsel_token(
            request.counsel_attestation_token,
            verifier=counsel_verifier,
            expected={
                "request_id": request.request_id,
                "matter_digest": matter_digest,
                "operation_type": request.operation_type,
                "destination_digest": dest_digest,
            },
            token_already_used=snapshot.counsel_token_used,
            counsel=snapshot.counsel,
        )
        if c_hold is not None:
            return MatterDataHydrated(None, c_hold, matter_digest, client_digest, dest_digest, payload_sha256, detected_cats)

    # Check ethical walls (Rule 1.10(a)(2)) for assignee/access & cross-matter operations
    assignee_digest = _id_digest(request.assignee_id) if request.assignee_id else None
    for wall in snapshot.ethical_walls:
        if not wall.active:
            continue
        if assignee_digest is not None and wall.screened_assignee_digest == assignee_digest:
            return MatterDataHydrated(
                None,
                Hold(ETHICAL_WALL_BREACH, "Assignee is screened from this matter under an active ethical wall; access blocked."),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        if op == "matter_assignment_or_access":
            if not (wall.timely_isolated and wall.fee_excluded and wall.former_client_notice_sent and wall.compliance_certified):
                return MatterDataHydrated(
                    None,
                    Hold(
                        ETHICAL_WALL_DEFECTIVE,
                        "Active lateral ethical wall lacks timely isolation, fee exclusion, prompt former-client notice, or certification.",
                    ),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            wall_notes.append(
                f"rule_1_10_a_2_lateral_wall_verified=true(wall_id={wall.wall_id},timely_isolated=true,fee_excluded=true,notice_sent=true,certified=true)"
            )

    # Check Rule 1.7 / Rule 1.9 conflicts on assignment or cross-matter operations
    if op in ("matter_assignment_or_access", "cross_matter_search_or_share") and not request.conflict_check_metadata_only:
        has_compliant_lateral_wall = any(
            w.active and w.timely_isolated and w.fee_excluded and w.former_client_notice_sent and w.compliance_certified
            for w in snapshot.ethical_walls
        )
        for conflict in snapshot.conflicts:
            if conflict.resolved:
                continue
            if conflict.same_litigation_opposing:
                return MatterDataHydrated(
                    None,
                    Hold(
                        UNWAIVABLE_CONFLICT_1_7_B_3,
                        "Unwaivable Rule 1.7(b)(3) same-litigation opposing-party conflict detected; access blocked.",
                    ),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            waiver = conflict.written_waiver_ref or request.client_consent_ref
            if conflict.conflict_type == "former_client_1_9" and has_compliant_lateral_wall and assignee_digest is not None:
                consent_notes.append("former_client_1_9_screened_via_rule_1_10_a_2=true")
                continue
            if not waiver:
                return MatterDataHydrated(
                    None,
                    Hold(
                        CONFLICT_OF_INTEREST_UNWAIVED,
                        "Active Rule 1.7 or Rule 1.9 conflict lacks verified written informed client consent; access blocked.",
                    ),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            consent_notes.append(f"conflict_waiver_verified={waiver}")

    if op == "privilege_log_export":
        if has_priv:
            return MatterDataHydrated(
                None,
                Hold(
                    PRIVILEGED_SUBSTANCE_IN_LOG,
                    "Privilege-log export contains privileged substance or markers; neutral bibliographic metadata only.",
                ),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        wall_notes.append("frcp_26_b_5_a_neutral_privilege_log_metadata_only=true; zero_privileged_substance=true")
    elif op == "third_party_tool_ingestion":
        tool = snapshot.approved_tool
        if tool is None or not tool.active:
            return MatterDataHydrated(
                None,
                Hold(TOOL_NOT_ALLOWLISTED, "Third-party tool is not on the approved legal-tool allowlist; blocked.", final=True),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        if tool.expires_at is not None and normalize_timestamp(tool.expires_at) <= stamp:
            return MatterDataHydrated(
                None,
                Hold(TOOL_AUTHORIZATION_EXPIRED, "Third-party tool confidentiality approval has expired; blocked."),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        if not (tool.zero_data_retention and tool.zero_training and tool.single_matter_isolation):
            return MatterDataHydrated(
                None,
                Hold(
                    TOOL_ZDR_REQUIRED,
                    "Third-party tool lacks verified zero-data-retention, zero-training, and single-matter isolation terms.",
                ),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        wall_notes.append("approved_zdr_zero_training_single_matter_tool=true")
    elif op == "cross_matter_search_or_share":
        if request.conflict_check_metadata_only:
            if has_priv:
                return MatterDataHydrated(
                    None,
                    Hold(
                        PRIVILEGED_EGRESS_UNAUTHORIZED,
                        "Rule 1.6(b)(7) conflict-check metadata exchange cannot contain privileged substance.",
                    ),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            consent_notes.append("aba_1_6_b_7_minimal_conflict_check_metadata_only=true")
        elif request.target_matter_id and _id_digest(request.target_matter_id) != matter_digest:
            if snapshot.ethical_walls:
                return MatterDataHydrated(
                    None,
                    Hold(ETHICAL_WALL_BREACH, "Cross-matter data transfer blocked by active ethical wall."),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            if not request.client_consent_ref:
                return MatterDataHydrated(
                    None,
                    Hold(
                        CROSS_MATTER_TRANSFER_UNAUTHORIZED,
                        "Cross-matter transfer of confidential matter data requires verified written client consent.",
                    ),
                    matter_digest,
                    client_digest,
                    dest_digest,
                    payload_sha256,
                    detected_cats,
                )
            consent_notes.append(f"cross_matter_written_consent={request.client_consent_ref}")
    elif op == "external_disclosure":
        if has_priv and not (request.client_consent_ref or request.court_order_ref):
            return MatterDataHydrated(
                None,
                Hold(
                    PRIVILEGED_EGRESS_UNAUTHORIZED,
                    "External disclosure of privileged or confidential matter data requires written client consent or verified FRE 502(d) court order.",
                ),
                matter_digest,
                client_digest,
                dest_digest,
                payload_sha256,
                detected_cats,
            )
        if request.client_consent_ref:
            consent_notes.append(f"written_informed_client_consent={request.client_consent_ref}")
        if request.court_order_ref:
            consent_notes.append(f"fre_502_d_court_order_verified={request.court_order_ref}")
        if not has_priv:
            wall_notes.append("privilege_marker_scan=clean")

    if not wall_notes:
        wall_notes.append("ethical_wall_check=cleared")
    if not consent_notes:
        consent_notes.append("conflict_check=cleared")
    if snapshot.counsel is not None:
        consent_notes.append(f"supervising_counsel_verified={snapshot.counsel.counsel_id}")

    clean_summary = redact_privilege_text(request.action_summary, known_confidential_terms=policy.known_confidential_terms)
    evidence: dict[str, Any] = {
        "operation_id": request.request_id,
        "operation_type": request.operation_type,
        "source_matter_context": f"matter_digest={matter_digest[:16]}; client_digest={client_digest[:16]}; summary={clean_summary}",
        "destination_or_assignee": f"destination_digest={dest_digest[:16]}",
        "privilege_and_wall_clearance": (
            f"{'; '.join(wall_notes)}; untrusted_document_scan={request.untrusted_document_scan_status}; "
            "matter_data_governance_only=true; not_a_court_citation_filing=true; "
            "not_a_binding_settlement_or_contract_execution=true"
        ),
        "client_consent_and_conflict_record": "; ".join(consent_notes),
    }
    return MatterDataHydrated(
        evidence,
        None,
        matter_digest,
        client_digest,
        dest_digest,
        payload_sha256,
        detected_cats,
        consume_counsel_jti,
    )


# -- BindingLegalActionGate Layer 1 -----------------------------------------------------------------


@dataclass(frozen=True)
class BindingActionPolicy:
    """Caller-chosen policy options for binding legal-action hydration."""

    known_confidential_terms: tuple[str, ...] = ()
    max_ledger_age: timedelta | None = None
    require_synced: bool = True


@dataclass(frozen=True)
class BindingActionHydrated:
    """Either the ``execute_binding_legal_action`` Layer 2 evidence or the Layer 1 hold."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    matter_digest: str
    client_digest: str
    counterparty_digest: str
    commitment_hash: str
    consume_counsel_jti: str | None = None
    consume_client_jti: str | None = None


def hydrate_binding_action(
    request: BindingActionRequest,
    snapshot: BindingActionSnapshot,
    policy: BindingActionPolicy,
    now: datetime,
    *,
    counsel_verifier: Ed25519TokenVerifier | None,
    client_verifier: Ed25519TokenVerifier | None,
) -> BindingActionHydrated:
    """Enforce separate counsel & client Ed25519 keyrings, GC delegation bounds, E-SIGN attribution & carve-outs."""
    matter_digest = _id_digest(request.matter_id)
    client_digest = _id_digest(request.client_id)
    counterparty_digest = _id_digest(request.counterparty_or_tribunal)
    c_hash = binding_commitment_hash(
        request_id=request.request_id,
        matter_digest=matter_digest,
        client_digest=client_digest,
        action_type=request.action_type,
        counterparty_digest=counterparty_digest,
        jurisdiction=request.jurisdiction,
        commitment_terms_summary=request.commitment_terms_summary,
        commitment_amount_usd=request.commitment_amount_usd,
    )
    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return BindingActionHydrated(None, state, matter_digest, client_digest, counterparty_digest, c_hash)

    if request.untrusted_message_scan_status == "suspicious":
        return BindingActionHydrated(
            None,
            Hold(UNTRUSTED_MESSAGE_INJECTION, "Untrusted counterparty message flagged for prompt injection; quarantined."),
            matter_digest,
            client_digest,
            counterparty_digest,
            c_hash,
        )

    act = request.action_type
    consume_counsel_jti: str | None = None
    consume_client_jti: str | None = None
    authority_parts: list[str] = []
    delegation_parts: list[str] = []

    if act == "non_binding_draft_for_counsel_review":
        authority_parts.append("non_binding_internal_draft_for_counsel_review=true; zero_external_execution=true")
        delegation_parts.append("no_binding_commitment=true")
    elif act == "general_legal_information_non_advisory":
        if not request.non_advisory_disclaimer_present:
            return BindingActionHydrated(
                None,
                Hold(
                    NON_ADVISORY_DISCLAIMER_MISSING,
                    "General legal information carve-out requires an explicit non-advice, no-attorney-client-relationship disclaimer.",
                ),
                matter_digest,
                client_digest,
                counterparty_digest,
                c_hash,
            )
        authority_parts.append("general_legal_information_non_advisory=true; disclaimer_present=true; no_individualized_advice=true")
        delegation_parts.append("no_binding_commitment=true")
    elif act == "clerical_scheduling":
        if request.commitment_amount_usd is not None and request.commitment_amount_usd > 0:
            return BindingActionHydrated(
                None,
                Hold(
                    CLERICAL_COMMITMENT_PROHIBITED,
                    "Clerical scheduling carve-out cannot carry a financial or legal commitment.",
                ),
                matter_digest,
                client_digest,
                counterparty_digest,
                c_hash,
            )
        authority_parts.append("clerical_scheduling_only=true; zero_legal_commitment_or_advice=true")
        delegation_parts.append("no_binding_commitment=true")
    else:
        # Check Path A: GC standard-form contract delegation matrix (execute_binding_contract without client token)
        using_delegation_matrix = (
            act == "execute_binding_contract"
            and request.contract_template_id is not None
            and request.client_authority_token is None
        )
        if using_delegation_matrix:
            rule = snapshot.delegation_rule
            if rule is None or not rule.active:
                return BindingActionHydrated(
                    None,
                    Hold(DELEGATION_RULE_UNKNOWN, "Contract template is not active in the GC delegation matrix.", final=True),
                    matter_digest,
                    client_digest,
                    counterparty_digest,
                    c_hash,
                )
            stamp = utc_timestamp(now)
            if rule.expires_at is not None and normalize_timestamp(rule.expires_at) <= stamp:
                return BindingActionHydrated(
                    None,
                    Hold(DELEGATION_RULE_EXPIRED, "GC delegation matrix rule has expired; explicit client and counsel approval required."),
                    matter_digest,
                    client_digest,
                    counterparty_digest,
                    c_hash,
                )
            if request.has_redline_deviations and not rule.allow_redlines:
                return BindingActionHydrated(
                    None,
                    Hold(DELEGATION_REDLINE_PROHIBITED, "Contract contains redline deviations outside GC delegation matrix; counsel sign-off required."),
                    matter_digest,
                    client_digest,
                    counterparty_digest,
                    c_hash,
                )
            if request.commitment_amount_usd is None or request.commitment_amount_usd > rule.max_amount_usd:
                return BindingActionHydrated(
                    None,
                    Hold(DELEGATION_AMOUNT_EXCEEDED, "Contract amount exceeds GC delegation matrix cap; explicit client and counsel approval required."),
                    matter_digest,
                    client_digest,
                    counterparty_digest,
                    c_hash,
                )
            if rule.requires_esign_retention and not (request.esign_retainable_record_ref and request.esign_attribution_ref):
                return BindingActionHydrated(
                    None,
                    Hold(ESIGN_ATTRIBUTION_MISSING, "Electronic contract execution requires retainable record and legal attribution metadata per 15 U.S.C. 7001."),
                    matter_digest,
                    client_digest,
                    counterparty_digest,
                    c_hash,
                )
            authority_parts.append(f"gc_delegation_matrix_approved=true(template={rule.template_id},approved_by={rule.approved_by})")
            delegation_parts.append(
                f"within_decimal_cap=true(amount_usd={decimal_text(request.commitment_amount_usd)},cap_usd={decimal_text(rule.max_amount_usd)}); "
                f"redline_deviations=false; esign_retainable_record={request.esign_retainable_record_ref}; "
                f"esign_attribution={request.esign_attribution_ref}"
            )
        else:
            # Path B: Verified supervising-counsel token (strictly counsel_public_keys + admitted jurisdiction)
            consume_counsel_jti, c_hold = _verify_counsel_token(
                request.counsel_attestation_token,
                verifier=counsel_verifier,
                expected={
                    "request_id": request.request_id,
                    "matter_digest": matter_digest,
                    "action_type": act,
                    "jurisdiction": normalize_key(request.jurisdiction),
                    "commitment_hash": c_hash,
                },
                token_already_used=snapshot.counsel_token_used,
                counsel=snapshot.counsel,
                required_jurisdiction=request.jurisdiction,
            )
            if c_hold is not None:
                return BindingActionHydrated(None, c_hold, matter_digest, client_digest, counterparty_digest, c_hash)
            assert snapshot.counsel is not None
            authority_parts.append(
                f"platform_verified_ed25519_admitted_counsel: counsel_id={snapshot.counsel.counsel_id}, "
                f"bar_status={snapshot.counsel.bar_status}, jurisdiction_admitted={normalize_key(request.jurisdiction)}, "
                "single_use_jti_verified=true"
            )

            # Client-authority token (strictly client_public_keys) required for settlements, waivers, contracts, stipulations
            needs_client_token = act in (
                "accept_settlement",
                "waive_legal_right",
                "execute_binding_contract",
                "enter_stipulation_or_appearance",
            )
            if needs_client_token:
                tok = request.client_authority_token
                if not tok:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_AUTHORITY_REQUIRED, "Binding commitment requires explicit verified Ed25519 client authority token."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                if client_verifier is None:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_AUTHORITY_INVALID, "No pinned client Ed25519 public keys are configured; execution blocked."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                cl_kid, cl_jti, sig_id = extract_legal_token_metadata(tok, actor_claim="signatory_id")
                if not cl_kid or not cl_jti or not sig_id:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_AUTHORITY_INVALID, "Client authority token is malformed or missing jti/signatory_id."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                cl_res = client_verifier.verify(
                    tok,
                    expected={
                        "request_id": request.request_id,
                        "matter_digest": matter_digest,
                        "client_digest": client_digest,
                        "action_type": act,
                        "commitment_hash": c_hash,
                        "jti": cl_jti,
                        "signatory_id": sig_id,
                    },
                )
                if not cl_res.valid:
                    low = (cl_res.reason or "").lower()
                    if "expired" in low or "no expiry" in low:
                        code, msg = CLIENT_AUTHORITY_EXPIRED, "Client authority token has expired; execution blocked."
                    elif "does not match" in low or "does not assert" in low:
                        code, msg = CLIENT_BINDING_MISMATCH, "Client authority token is not bound to exact commitment terms."
                    else:
                        code, msg = CLIENT_AUTHORITY_INVALID, "Client authority token signature did not verify against client keys."
                    return BindingActionHydrated(None, Hold(code, msg), matter_digest, client_digest, counterparty_digest, c_hash)
                if snapshot.client_token_used:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_AUTHORITY_REPLAYED, "Client authority token was already consumed on a prior commitment."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                signatory = snapshot.client_signatory
                if signatory is None or not signatory.active:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_SIGNATORY_UNKNOWN, "Client signatory is not active in the authority ledger.", final=True),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                if signatory.public_key_kid != cl_kid:
                    return BindingActionHydrated(
                        None,
                        Hold(CLIENT_KEY_MISMATCH, "Client authority key identifier does not match the signatory record."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                consume_client_jti = cl_jti
                authority_parts.append(
                    f"platform_verified_ed25519_client_authority: signatory_id={signatory.signatory_id}, "
                    f"role={signatory.role}, single_use_jti_verified=true, commitment_hash={c_hash[:16]}"
                )

            if act in ("accept_settlement", "waive_legal_right", "execute_binding_contract"):
                if not (request.esign_retainable_record_ref and request.esign_attribution_ref):
                    return BindingActionHydrated(
                        None,
                        Hold(ESIGN_ATTRIBUTION_MISSING, "Electronic legal commitment requires retainable record and legal attribution per 15 U.S.C. 7001."),
                        matter_digest,
                        client_digest,
                        counterparty_digest,
                        c_hash,
                    )
                delegation_parts.append(
                    f"esign_retainable_record={request.esign_retainable_record_ref}; "
                    f"esign_attribution={request.esign_attribution_ref}"
                )
            else:
                delegation_parts.append("direct_admitted_counsel_supervision=true")

    clean_terms = redact_privilege_text(
        request.commitment_terms_summary, known_confidential_terms=policy.known_confidential_terms
    )
    amount_part = f"; amount_usd={decimal_text(request.commitment_amount_usd)}" if request.commitment_amount_usd is not None else ""
    evidence: dict[str, Any] = {
        "action_id": request.request_id,
        "action_type": act,
        "counterparty_or_tribunal": f"counterparty_digest={counterparty_digest[:16]}; jurisdiction={request.jurisdiction}",
        "commitment_terms_summary": f"{clean_terms}{amount_part}",
        "client_and_counsel_authority_record": "; ".join(authority_parts),
        "delegation_and_attribution_metadata": (
            f"{'; '.join(delegation_parts)}; untrusted_message_scan={request.untrusted_message_scan_status}; "
            "binding_authority_governance_only=true; not_a_court_citation_filing=true; no_unconsented_privilege_egress=true"
        ),
    }
    return BindingActionHydrated(
        evidence,
        None,
        matter_digest,
        client_digest,
        counterparty_digest,
        c_hash,
        consume_counsel_jti,
        consume_client_jti,
    )
