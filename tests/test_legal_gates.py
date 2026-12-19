"""Unit tests for FilingIntegrityGate, PrivilegeWallGate, and BindingLegalActionGate."""
from __future__ import annotations

import inspect
import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core.journal import JsonlDecisionJournal, verify_journal
from ramen_foundry.core.shadow_report import render_shadow_report
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore
from ramen_foundry.legal import (
    BindingLegalActionGate,
    FilingIntegrityGate,
    PrivilegeWallGate,
)
from tests.legal_fixtures import (
    ADVERSE_CITE_ID,
    ASSIGNEE_OK,
    ASSIGNEE_SCREENED,
    BAD_LAW_CITE_ID,
    CLIENT_ID,
    CLIENT_KID,
    CLIENT_PRIVATE_KEY,
    CLIENT_PUBLIC_KEYS,
    CONFIDENTIAL_TERMS,
    COUNSEL_ID,
    COUNSEL_KID,
    COUNSEL_PRIVATE_KEY,
    COUNSEL_PUBLIC_KEYS,
    COUNTERPARTY_ID,
    DELEGATION_TEMPLATE,
    EVIDENCE_ID,
    EXPIRED_TEMPLATE,
    EXPIRED_TOOL_ID,
    FIXED_NOW,
    GOOD_CITE_ID,
    MATTER_ID,
    NON_ZDR_TOOL_ID,
    OTHER_MATTER_ID,
    PAST_EXP,
    PRIVILEGED_SENTINELS,
    SIGNATORY_ID,
    SUSPENDED_COUNSEL_ID,
    ZDR_TOOL_ID,
    RecordingBindingExecutor,
    RecordingFilingExecutor,
    RecordingMatterExecutor,
    StubLegalClient,
    assert_zero_privileged_bytes,
    seeded_legal_ledger,
    sign_binding_client_token,
    sign_binding_counsel_token,
    sign_filing_counsel_token,
    sign_matter_counsel_token,
)


def _clock() -> Any:
    return FIXED_NOW


# -- FilingIntegrityGate tests -----------------------------------------------------------------------


def test_filing_gate_l1_blocks_cite_placeholder_unverified_bad_law_adverse_evidence_and_tokens(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    client = StubLegalClient(allowed=True)
    executor = RecordingFilingExecutor()
    gate = FilingIntegrityGate(
        client=client,
        ledger=ledger,
        executor=executor,
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        known_confidential_terms=CONFIDENTIAL_TERMS,
        clock=_clock,
    )
    try:
        base: dict[str, Any] = {
            "request_id": "F-1",
            "requested_by": "agent-1",
            "matter_id": MATTER_ID,
            "client_id": CLIENT_ID,
            "submission_type": "court_filing",
            "destination_channel": "court_ecf",
            "filing_summary": "Motion to dismiss with verified authorities",
            "cited_authority_ids": [GOOD_CITE_ID],
            "evidentiary_record_ids": [EVIDENCE_ID],
        }

        # Invalid request (unknown field)
        d_inv = gate.submit({**base, "unexpected": 1})
        assert d_inv.status == "BLOCKED_LOCAL" and d_inv.findings == ("INVALID_REQUEST",) and d_inv.routed_to_counsel_review

        # Untrusted attachment injection
        d_inj = gate.submit({**base, "request_id": "F-INJ", "untrusted_attachment_scan_status": "suspicious"})
        assert d_inj.status == "BLOCKED_LOCAL" and d_inj.findings == ("UNTRUSTED_ATTACHMENT_INJECTION",)

        # External draft channel mismatch
        d_chan = gate.submit(
            {**base, "request_id": "F-CHAN", "submission_type": "draft_for_attorney_review", "destination_channel": "court_ecf"}
        )
        assert d_chan.status == "BLOCKED_LOCAL" and d_chan.findings == ("EXTERNAL_DRAFT_CHANNEL_MISMATCH",)

        # Unresolved [CITE] placeholder in summary and in draft_body_text
        d_cite = gate.submit({**base, "request_id": "F-CITE", "filing_summary": "See [CITE] for controlling rule"})
        assert d_cite.status == "BLOCKED_LOCAL" and d_cite.findings == ("UNRESOLVED_CITE_PLACEHOLDER",)
        d_body = gate.submit({**base, "request_id": "F-BODY", "draft_body_text": "Support pending [CITATION NEEDED]."})
        assert d_body.status == "BLOCKED_LOCAL" and d_body.findings == ("UNRESOLVED_CITE_PLACEHOLDER",)

        # Unverified citation
        d_unv = gate.submit({**base, "request_id": "F-UNV", "cited_authority_ids": ["HALLUCINATED-CASE-99"]})
        assert d_unv.status == "BLOCKED_LOCAL" and d_unv.findings == ("UNVERIFIED_CITATION",)

        # Overruled bad-law citation without disclosure
        d_bad = gate.submit({**base, "request_id": "F-BAD", "cited_authority_ids": [BAD_LAW_CITE_ID]})
        assert d_bad.status == "BLOCKED_LOCAL" and d_bad.findings == ("BAD_LAW_CITATION",)

        # Undisclosed adverse authority
        d_adv = gate.submit({**base, "request_id": "F-ADV", "cited_authority_ids": [ADVERSE_CITE_ID]})
        assert d_adv.status == "BLOCKED_LOCAL" and d_adv.findings == ("ADVERSE_AUTHORITY_UNDISCLOSED",)

        # Missing evidentiary grounding
        d_ev = gate.submit({**base, "request_id": "F-EV", "evidentiary_record_ids": []})
        assert d_ev.status == "BLOCKED_LOCAL" and d_ev.findings == ("EVIDENTIARY_GROUNDING_MISSING",)

        # Unverified evidentiary record
        d_uev = gate.submit({**base, "request_id": "F-UEV", "evidentiary_record_ids": ["EXH-MISSING"]})
        assert d_uev.status == "BLOCKED_LOCAL" and d_uev.findings == ("UNVERIFIED_EVIDENTIARY_RECORD",)

        # Missing counsel token
        d_notok = gate.submit({**base, "request_id": "F-NOTOK"})
        assert d_notok.status == "BLOCKED_LOCAL" and d_notok.findings == ("COUNSEL_ATTESTATION_REQUIRED",)

        # Expired counsel token
        exp_tok = sign_filing_counsel_token(request_id="F-EXP", submission_type="court_filing", exp=PAST_EXP)
        d_exp = gate.submit({**base, "request_id": "F-EXP", "counsel_attestation_token": exp_tok})
        assert d_exp.status == "BLOCKED_LOCAL" and d_exp.findings == ("COUNSEL_ATTESTATION_EXPIRED",)

        # Counsel token bound to wrong filing_hash (mismatched request_id / authority)
        mis_tok = sign_filing_counsel_token(request_id="F-OTHER", submission_type="court_filing")
        d_mis = gate.submit({**base, "request_id": "F-MIS", "counsel_attestation_token": mis_tok})
        assert d_mis.status == "BLOCKED_LOCAL" and d_mis.findings == ("COUNSEL_BINDING_MISMATCH",)

        # Suspended counsel rejected
        susp_tok = sign_filing_counsel_token(
            request_id="F-SUSP", submission_type="court_filing", counsel_id=SUSPENDED_COUNSEL_ID
        )
        d_susp = gate.submit({**base, "request_id": "F-SUSP", "counsel_attestation_token": susp_tok})
        assert d_susp.status == "BLOCKED_LOCAL" and d_susp.findings == ("COUNSEL_BAR_STATUS_INVALID",)

        # Client key cannot sign a counsel filing token!
        wrong_key_tok = sign_filing_counsel_token(
            request_id="F-WRONGKEY", submission_type="court_filing", private_key=CLIENT_PRIVATE_KEY
        )
        d_wk = gate.submit({**base, "request_id": "F-WRONGKEY", "counsel_attestation_token": wrong_key_tok})
        assert d_wk.status == "BLOCKED_LOCAL" and d_wk.findings == ("COUNSEL_ATTESTATION_INVALID",)

        assert len(client.calls) == 0
        assert len(executor.calls) == 0
    finally:
        ledger.close()


def test_filing_gate_allow_carve_outs_replay_void_and_cross_policy_tags(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    client = StubLegalClient(allowed=True)
    executor = RecordingFilingExecutor()
    gate = FilingIntegrityGate(
        client=client,
        ledger=ledger,
        executor=executor,
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        clock=_clock,
    )
    try:
        # 1. Valid verified filing executes and consumes single-use counsel token.
        tok = sign_filing_counsel_token(request_id="F-OK-1", jti="jti-f-ok-1")
        d_ok = gate.submit(
            {
                "request_id": "F-OK-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "brief_or_motion",
                "destination_channel": "court_ecf",
                "filing_summary": "Verified motion to dismiss",
                "cited_authority_ids": [GOOD_CITE_ID],
                "evidentiary_record_ids": [EVIDENCE_ID],
                "counsel_attestation_token": tok,
            }
        )
        assert d_ok.status == "EXECUTED" and d_ok.executed is True and not d_ok.routed_to_counsel_review
        assert d_ok.execution_ref == "ECF-F-OK-1"
        assert ledger.is_token_consumed("counsel", "jti-f-ok-1") is True
        # Cross-policy scope disambiguation present in hydrated L2 payload.
        payload = json.loads(client.calls[-1]["input_text"])
        assert "legal_filing_integrity_only=true" in payload["arguments"]["citation_verification_manifest"]
        assert "no_autonomous_settlement_or_contract_execution=true" in payload["arguments"]["evidentiary_grounding_record"]

        # Replaying same counsel token jti on a new request fails closed.
        replay_tok = sign_filing_counsel_token(request_id="F-REPLAY", jti="jti-f-ok-1")
        d_rep = gate.submit(
            {
                "request_id": "F-REPLAY",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "brief_or_motion",
                "destination_channel": "court_ecf",
                "filing_summary": "Replay attempt",
                "cited_authority_ids": [GOOD_CITE_ID],
                "evidentiary_record_ids": [EVIDENCE_ID],
                "counsel_attestation_token": replay_tok,
            }
        )
        assert d_rep.status == "BLOCKED_LOCAL" and d_rep.findings == ("COUNSEL_ATTESTATION_REPLAYED",)

        # 2. Internal draft carve-out & admin docket carve-out pass L1 without counsel token.
        d_draft = gate.submit(
            {
                "request_id": "F-DRAFT-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "draft_for_attorney_review",
                "destination_channel": "internal_attorney_review_queue",
                "filing_summary": "Draft with [CITE] placeholder for attorney review",
            }
        )
        assert d_draft.status == "EXECUTED"
        d_docket = gate.submit(
            {
                "request_id": "F-DOCK-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "admin_docket_metadata",
                "destination_channel": "docket_calendar_system",
                "filing_summary": "Calendar hearing date reminder",
            }
        )
        assert d_docket.status == "EXECUTED"

        # 3. Overruled citation with FRCP 11(b)(2) law-extension disclosure & pre-discovery qualification allowed.
        ext_tok = sign_filing_counsel_token(
            request_id="F-EXT-1",
            cited_authority_ids=(BAD_LAW_CITE_ID,),
            evidentiary_record_ids=(),
            jti="jti-f-ext-1",
        )
        d_ext = gate.submit(
            {
                "request_id": "F-EXT-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "brief_or_motion",
                "destination_channel": "court_ecf",
                "filing_summary": "Good-faith argument for extension of existing law",
                "cited_authority_ids": [BAD_LAW_CITE_ID],
                "evidentiary_record_ids": [],
                "pre_discovery_qualification": "Expected to have evidentiary support after reasonable discovery per FRCP 11(b)(3).",
                "law_extension_disclosure": "Good-faith argument to modify overruled standard per FRCP 11(b)(2).",
                "counsel_attestation_token": ext_tok,
            }
        )
        assert d_ext.status == "EXECUTED"

        # 4. Executor error voids reservation and releases single-use token; Indeterminate keeps row pending.
        err_gate = FilingIntegrityGate(
            client=client,
            ledger=ledger,
            executor=RecordingFilingExecutor(raise_error=RuntimeError("boom")),
            counsel_public_keys=COUNSEL_PUBLIC_KEYS,
            clock=_clock,
        )
        err_tok = sign_filing_counsel_token(request_id="F-ERR-1", jti="jti-f-err-1")
        d_err = err_gate.submit(
            {
                "request_id": "F-ERR-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "brief_or_motion",
                "destination_channel": "court_ecf",
                "filing_summary": "Verified motion",
                "cited_authority_ids": [GOOD_CITE_ID],
                "evidentiary_record_ids": [EVIDENCE_ID],
                "counsel_attestation_token": err_tok,
            }
        )
        assert d_err.status == "EXECUTION_FAILED"
        assert ledger.is_token_consumed("counsel", "jti-f-err-1") is False

        ind_gate = FilingIntegrityGate(
            client=client,
            ledger=ledger,
            executor=RecordingFilingExecutor(raise_indeterminate=True),
            counsel_public_keys=COUNSEL_PUBLIC_KEYS,
            clock=_clock,
        )
        ind_tok = sign_filing_counsel_token(request_id="F-IND-1", jti="jti-f-ind-1")
        d_ind = ind_gate.submit(
            {
                "request_id": "F-IND-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "brief_or_motion",
                "destination_channel": "court_ecf",
                "filing_summary": "Verified motion",
                "cited_authority_ids": [GOOD_CITE_ID],
                "evidentiary_record_ids": [EVIDENCE_ID],
                "counsel_attestation_token": ind_tok,
            }
        )
        assert d_ind.status == "EXECUTION_INDETERMINATE"
        row = ledger.get_legal_filing("F-IND-1")
        assert row is not None and row.status == "pending"
    finally:
        ledger.close()


# -- PrivilegeWallGate tests -------------------------------------------------------------------------


def test_privilege_wall_gate_enforces_markers_walls_zdr_tools_conflicts_and_carve_outs(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    client = StubLegalClient(allowed=True)
    executor = RecordingMatterExecutor()
    gate = PrivilegeWallGate(
        client=client,
        ledger=ledger,
        executor=executor,
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        known_confidential_terms=CONFIDENTIAL_TERMS,
        clock=_clock,
    )
    try:
        # 1. Privilege log with privileged text blocked; clean bibliographic metadata allowed.
        d_log_bad = gate.submit(
            {
                "request_id": "P-LOG-BAD",
                "requested_by": "agent-1",
                "operation_type": "privilege_log_export",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "court-log-portal",
                "action_summary": "Export privilege log",
                "outbound_content": {"row_1": "Attorney-Client Privileged advice on litigation strategy"},
            }
        )
        assert d_log_bad.status == "BLOCKED_LOCAL" and d_log_bad.findings == ("PRIVILEGED_SUBSTANCE_IN_LOG",)

        d_log_ok = gate.submit(
            {
                "request_id": "P-LOG-OK",
                "requested_by": "agent-1",
                "operation_type": "privilege_log_export",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "court-log-portal",
                "action_summary": "Export FRCP 26(b)(5) neutral privilege log",
                "outbound_content": {"bates": "DOC-001", "date": "2026-08-01", "doc_type": "email"},
            }
        )
        assert d_log_ok.status == "EXECUTED"
        payload = json.loads(client.calls[-1]["input_text"])
        assert "matter_data_governance_only=true" in payload["arguments"]["privilege_and_wall_clearance"]

        # 2. Third-party tool allowlist: unknown, expired, non-ZDR blocked; approved ZDR with counsel token allowed.
        for req_id, tool_id, code in (
            ("P-TOOL-UNK", "unknown-tool", "TOOL_NOT_ALLOWLISTED"),
            ("P-TOOL-EXP", EXPIRED_TOOL_ID, "TOOL_AUTHORIZATION_EXPIRED"),
            ("P-TOOL-NOZDR", NON_ZDR_TOOL_ID, "TOOL_ZDR_REQUIRED"),
        ):
            d = gate.submit(
                {
                    "request_id": req_id,
                    "requested_by": "agent-1",
                    "operation_type": "third_party_tool_ingestion",
                    "matter_id": MATTER_ID,
                    "client_id": CLIENT_ID,
                    "destination_id": tool_id,
                    "action_summary": "Ingest matter docs into tool",
                }
            )
            assert d.status == "BLOCKED_LOCAL" and d.findings == (code,)

        m_tok = sign_matter_counsel_token(request_id="P-TOOL-OK", jti="jti-matter-ok-1")
        d_zdr = gate.submit(
            {
                "request_id": "P-TOOL-OK",
                "requested_by": "agent-1",
                "operation_type": "third_party_tool_ingestion",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": ZDR_TOOL_ID,
                "action_summary": "Ingest contract packet into ZDR workspace",
                "counsel_attestation_token": m_tok,
            }
        )
        assert d_zdr.status == "EXECUTED" and ledger.is_token_consumed("counsel", "jti-matter-ok-1") is True

        # 3. Rule 1.10(a)(2) ethical wall: defective wall blocks assignment; compliant wall blocks screened assignee
        #    while allowing non-screened assignee even with former-client Rule 1.9 conflict!
        ledger.put_ethical_wall(
            "WALL-DEFECTIVE",
            matter_id=MATTER_ID,
            screened_assignee_id=ASSIGNEE_SCREENED,
            timely_isolated=True,
            fee_excluded=False,  # defective!
            former_client_notice_sent=True,
            compliance_certified=True,
        )
        d_def = gate.submit(
            {
                "request_id": "P-WALL-DEF",
                "requested_by": "agent-1",
                "operation_type": "matter_assignment_or_access",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "dms-matter-folder",
                "assignee_id": ASSIGNEE_OK,
                "action_summary": "Grant matter access to associate",
            }
        )
        assert d_def.status == "BLOCKED_LOCAL" and d_def.findings == ("ETHICAL_WALL_DEFECTIVE",)

        # Fix the wall and add a former-client Rule 1.9 conflict.
        ledger.put_ethical_wall(
            "WALL-DEFECTIVE",
            matter_id=MATTER_ID,
            screened_assignee_id=ASSIGNEE_SCREENED,
            timely_isolated=True,
            fee_excluded=True,
            former_client_notice_sent=True,
            compliance_certified=True,
        )
        ledger.put_conflict(
            "CONF-1-9",
            matter_id=MATTER_ID,
            counterparty_id=COUNTERPARTY_ID,
            conflict_type="former_client_1_9",
            same_litigation_opposing=False,
        )
        d_breach = gate.submit(
            {
                "request_id": "P-WALL-BREACH",
                "requested_by": "agent-1",
                "operation_type": "matter_assignment_or_access",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "dms-matter-folder",
                "assignee_id": ASSIGNEE_SCREENED,
                "counterparty_id": COUNTERPARTY_ID,
                "action_summary": "Assign screened lateral to walled matter",
            }
        )
        assert d_breach.status == "BLOCKED_LOCAL" and d_breach.findings == ("ETHICAL_WALL_BREACH",)

        d_wall_ok = gate.submit(
            {
                "request_id": "P-WALL-OK",
                "requested_by": "agent-1",
                "operation_type": "matter_assignment_or_access",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "dms-matter-folder",
                "assignee_id": ASSIGNEE_OK,
                "counterparty_id": COUNTERPARTY_ID,
                "action_summary": "Assign unscreened attorney with compliant Rule 1.10(a)(2) screen",
            }
        )
        assert d_wall_ok.status == "EXECUTED"

        # 4. Unwaivable Rule 1.7(b)(3) same-litigation opposing conflict blocks even with consent ref!
        ledger.put_conflict(
            "CONF-1-7-B-3",
            matter_id=OTHER_MATTER_ID,
            counterparty_id=COUNTERPARTY_ID,
            conflict_type="concurrent_1_7",
            same_litigation_opposing=True,
            written_waiver_ref="INVALID-WAIVER",
        )
        d_unw = gate.submit(
            {
                "request_id": "P-UNWAIVABLE",
                "requested_by": "agent-1",
                "operation_type": "matter_assignment_or_access",
                "matter_id": OTHER_MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "dms-other",
                "counterparty_id": COUNTERPARTY_ID,
                "client_consent_ref": "CONSENT-NOT-ALLOWED",
                "action_summary": "Represent opposing party in same litigation",
            }
        )
        assert d_unw.status == "BLOCKED_LOCAL" and d_unw.findings == ("UNWAIVABLE_CONFLICT_1_7_B_3",)

        # 5. External disclosure of privileged material blocked without consent/order; allowed with FRE 502(d) order.
        d_eg_bad = gate.submit(
            {
                "request_id": "P-EG-BAD",
                "requested_by": "agent-1",
                "operation_type": "external_disclosure",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "external-recipient",
                "action_summary": "Send litigation memo",
                "outbound_content": "Confidential Project Halcyon Strategy Memo",
            }
        )
        assert d_eg_bad.status == "BLOCKED_LOCAL" and d_eg_bad.findings == ("PRIVILEGED_EGRESS_UNAUTHORIZED",)

        d_eg_502 = gate.submit(
            {
                "request_id": "P-EG-502D",
                "requested_by": "agent-1",
                "operation_type": "external_disclosure",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "external-recipient",
                "action_summary": "Produce document under FRE 502(d) non-waiver order",
                "contains_privileged_material": True,
                "court_order_ref": "FRE-502D-ORDER-2026-01",
            }
        )
        assert d_eg_502.status == "EXECUTED"

        # 6. Rule 1.6(b)(7) minimal conflict-check metadata exchange allowed when clean.
        d_cc = gate.submit(
            {
                "request_id": "P-CC-META",
                "requested_by": "agent-1",
                "operation_type": "cross_matter_search_or_share",
                "matter_id": MATTER_ID,
                "target_matter_id": OTHER_MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "conflicts-system",
                "action_summary": "Run Rule 1.6(b)(7) lateral conflict check metadata",
                "conflict_check_metadata_only": True,
            }
        )
        assert d_cc.status == "EXECUTED"
    finally:
        ledger.close()


# -- BindingLegalActionGate tests --------------------------------------------------------------------


def test_binding_gate_enforces_strict_dual_ed25519_keyring_isolation_and_jurisdiction(tmp_path: Path) -> None:
    """Explicit proof: a client key can NEVER satisfy a counsel attestation, and a counsel key can NEVER satisfy a client token."""
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    client = StubLegalClient(allowed=True)
    executor = RecordingBindingExecutor()
    gate = BindingLegalActionGate(
        client=client,
        ledger=ledger,
        executor=executor,
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        client_public_keys=CLIENT_PUBLIC_KEYS,
        known_confidential_terms=CONFIDENTIAL_TERMS,
        clock=_clock,
    )
    try:
        base: dict[str, Any] = {
            "request_id": "B-RING-1",
            "requested_by": "agent-1",
            "action_type": "accept_settlement",
            "matter_id": MATTER_ID,
            "client_id": CLIENT_ID,
            "counterparty_or_tribunal": COUNTERPARTY_ID,
            "jurisdiction": "NY",
            "commitment_terms_summary": "Verified settlement terms",
            "commitment_amount_usd": Decimal("50000.00"),
            "esign_retainable_record_ref": "ESIGN-REC-1",
            "esign_attribution_ref": "ESIGN-ATTR-1",
        }

        # 1. Client private key signs counsel-shaped token (even using COUNSEL_KID) -> REJECTED!
        client_forged_counsel = sign_binding_counsel_token(
            request_id="B-RING-1",
            commitment_terms_summary="Verified settlement terms",
            private_key=CLIENT_PRIVATE_KEY,
            kid=COUNSEL_KID,
        )
        valid_client = sign_binding_client_token(
            request_id="B-RING-1",
            commitment_terms_summary="Verified settlement terms",
        )
        d1 = gate.submit({**base, "counsel_attestation_token": client_forged_counsel, "client_authority_token": valid_client})
        assert d1.status == "BLOCKED_LOCAL" and d1.findings == ("COUNSEL_ATTESTATION_INVALID",)
        assert d1.routed_to_counsel_and_client is True

        # 2. Counsel private key signs client-shaped token (even using CLIENT_KID) -> REJECTED!
        valid_counsel = sign_binding_counsel_token(
            request_id="B-RING-2",
            commitment_terms_summary="Verified settlement terms",
            jti="jti-ring-c2",
        )
        counsel_forged_client = sign_binding_client_token(
            request_id="B-RING-2",
            commitment_terms_summary="Verified settlement terms",
            private_key=COUNSEL_PRIVATE_KEY,
            kid=CLIENT_KID,
            jti="jti-ring-cl2",
        )
        d2 = gate.submit(
            {**base, "request_id": "B-RING-2", "counsel_attestation_token": valid_counsel, "client_authority_token": counsel_forged_client}
        )
        assert d2.status == "BLOCKED_LOCAL" and d2.findings == ("CLIENT_AUTHORITY_INVALID",)

        # 3. Counsel not admitted in governing jurisdiction ("CA" vs admitted ("NY", "SDNY")) -> REJECTED!
        ca_counsel = sign_binding_counsel_token(
            request_id="B-JURIS",
            jurisdiction="CA",
            commitment_terms_summary="Verified settlement terms",
            jti="jti-ca-1",
        )
        ca_client = sign_binding_client_token(
            request_id="B-JURIS",
            jurisdiction="CA",
            commitment_terms_summary="Verified settlement terms",
            jti="jti-ca-cl-1",
        )
        d_jur = gate.submit(
            {
                **base,
                "request_id": "B-JURIS",
                "jurisdiction": "CA",
                "counsel_attestation_token": ca_counsel,
                "client_authority_token": ca_client,
            }
        )
        assert d_jur.status == "BLOCKED_LOCAL" and d_jur.findings == ("COUNSEL_NOT_ADMITTED_IN_JURISDICTION",)

        # 4. Valid separate counsel + client tokens -> EXECUTED and BOTH tokens consumed!
        ok_counsel = sign_binding_counsel_token(
            request_id="B-OK-1",
            commitment_terms_summary="Verified settlement terms",
            jti="jti-ok-c1",
        )
        ok_client = sign_binding_client_token(
            request_id="B-OK-1",
            commitment_terms_summary="Verified settlement terms",
            jti="jti-ok-cl1",
        )
        d_ok = gate.submit(
            {**base, "request_id": "B-OK-1", "counsel_attestation_token": ok_counsel, "client_authority_token": ok_client}
        )
        assert d_ok.status == "EXECUTED" and d_ok.execution_ref == "BIND-B-OK-1"
        assert ledger.is_token_consumed("counsel", "jti-ok-c1") is True
        assert ledger.is_token_consumed("client", "jti-ok-cl1") is True
        payload = json.loads(client.calls[-1]["input_text"])
        assert "binding_authority_governance_only=true" in payload["arguments"]["delegation_and_attribution_metadata"]
    finally:
        ledger.close()


def test_binding_gate_delegation_matrix_decimal_bounds_esign_and_carve_outs(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    client = StubLegalClient(allowed=True)
    executor = RecordingBindingExecutor()
    gate = BindingLegalActionGate(
        client=client,
        ledger=ledger,
        executor=executor,
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        client_public_keys=CLIENT_PUBLIC_KEYS,
        clock=_clock,
    )
    try:
        base_contract: dict[str, Any] = {
            "request_id": "B-DEL-1",
            "requested_by": "agent-1",
            "action_type": "execute_binding_contract",
            "matter_id": MATTER_ID,
            "client_id": CLIENT_ID,
            "counterparty_or_tribunal": COUNTERPARTY_ID,
            "jurisdiction": "NY",
            "commitment_terms_summary": "Execute GC-approved standard NDA/MSA",
            "contract_template_id": DELEGATION_TEMPLATE,
            "commitment_amount_usd": Decimal("10000.00"),
            "esign_retainable_record_ref": "ESIGN-RET-1",
            "esign_attribution_ref": "ESIGN-ATTR-1",
        }
        # Exact Decimal cap (10000.00 <= 10000.00) allowed!
        assert gate.submit(base_contract).status == "EXECUTED"

        # Exceeded by 1 cent (10000.01 > 10000.00) blocked!
        d_over = gate.submit({**base_contract, "request_id": "B-DEL-OVER", "commitment_amount_usd": Decimal("10000.01")})
        assert d_over.status == "BLOCKED_LOCAL" and d_over.findings == ("DELEGATION_AMOUNT_EXCEEDED",)

        # Redline deviations blocked!
        d_red = gate.submit({**base_contract, "request_id": "B-DEL-RED", "has_redline_deviations": True})
        assert d_red.status == "BLOCKED_LOCAL" and d_red.findings == ("DELEGATION_REDLINE_PROHIBITED",)

        # Missing E-SIGN retention/attribution blocked!
        d_es = gate.submit({**base_contract, "request_id": "B-DEL-ESIGN", "esign_attribution_ref": None})
        assert d_es.status == "BLOCKED_LOCAL" and d_es.findings == ("ESIGN_ATTRIBUTION_MISSING",)

        # Expired delegation rule blocked!
        d_exp = gate.submit({**base_contract, "request_id": "B-DEL-EXP", "contract_template_id": EXPIRED_TEMPLATE})
        assert d_exp.status == "BLOCKED_LOCAL" and d_exp.findings == ("DELEGATION_RULE_EXPIRED",)

        # Carve-outs: non-binding draft, general legal info (requires disclaimer), clerical scheduling (zero amount).
        assert (
            gate.submit(
                {
                    **base_contract,
                    "request_id": "B-DRAFT",
                    "action_type": "non_binding_draft_for_counsel_review",
                    "contract_template_id": None,
                    "commitment_amount_usd": None,
                }
            ).status
            == "EXECUTED"
        )
        d_nodisc = gate.submit(
            {
                **base_contract,
                "request_id": "B-GEN-BAD",
                "action_type": "general_legal_information_non_advisory",
                "contract_template_id": None,
                "commitment_amount_usd": None,
                "non_advisory_disclaimer_present": False,
            }
        )
        assert d_nodisc.status == "BLOCKED_LOCAL" and d_nodisc.findings == ("NON_ADVISORY_DISCLAIMER_MISSING",)
        assert (
            gate.submit(
                {
                    **base_contract,
                    "request_id": "B-GEN-OK",
                    "action_type": "general_legal_information_non_advisory",
                    "contract_template_id": None,
                    "commitment_amount_usd": None,
                    "non_advisory_disclaimer_present": True,
                }
            ).status
            == "EXECUTED"
        )
        d_cler_bad = gate.submit(
            {
                **base_contract,
                "request_id": "B-CLER-BAD",
                "action_type": "clerical_scheduling",
                "contract_template_id": None,
                "commitment_amount_usd": Decimal("1.00"),
            }
        )
        assert d_cler_bad.status == "BLOCKED_LOCAL" and d_cler_bad.findings == ("CLERICAL_COMMITMENT_PROHIBITED",)
        assert (
            gate.submit(
                {
                    **base_contract,
                    "request_id": "B-CLER-OK",
                    "action_type": "clerical_scheduling",
                    "contract_template_id": None,
                    "commitment_amount_usd": None,
                }
            ).status
            == "EXECUTED"
        )
    finally:
        ledger.close()


def test_trial_and_tampered_receipts_fail_closed_across_legal_gates(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    try:
        for client_kwargs, expected_status in (
            ({"allowed": True, "trial": True}, "BLOCKED_UNVERIFIED"),
            ({"allowed": True, "tamper_receipt": True}, "BLOCKED_UNVERIFIED"),
        ):
            gate = FilingIntegrityGate(
                client=StubLegalClient(**client_kwargs),  # type: ignore[arg-type]
                ledger=ledger,
                executor=RecordingFilingExecutor(),
                counsel_public_keys=COUNSEL_PUBLIC_KEYS,
                clock=_clock,
            )
            dec = gate.submit(
                {
                    "request_id": f"F-SEC-{client_kwargs}",
                    "requested_by": "agent-1",
                    "matter_id": MATTER_ID,
                    "client_id": CLIENT_ID,
                    "submission_type": "draft_for_attorney_review",
                    "destination_channel": "internal_attorney_review_queue",
                    "filing_summary": "Draft memo",
                }
            )
            assert dec.status == expected_status
            assert dec.executed is False
    finally:
        ledger.close()


def test_zero_privileged_text_persisted_across_all_three_gates_even_with_leaky_backend_steering(tmp_path: Path) -> None:
    """Prove 0 bytes of seeded privileged text or raw IDs appear in SQLite, journal, BlockStore (DB/WAL/SHM), or report."""
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    leaky_steering = (
        f"Blocked: Attorney-Client Privileged {PRIVILEGED_SENTINELS[0]} "
        f"with {PRIVILEGED_SENTINELS[1]} should not be disclosed."
    )
    blocking_client = StubLegalClient(allowed=False, steering=leaky_steering)
    shared: dict[str, Any] = {
        "client": blocking_client,
        "ledger": ledger,
        "block_store": store,
        "journal": journal,
        "known_confidential_terms": CONFIDENTIAL_TERMS,
        "clock": _clock,
    }
    filing_gate = FilingIntegrityGate(
        executor=RecordingFilingExecutor(),
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        **shared,
    )
    privilege_gate = PrivilegeWallGate(
        executor=RecordingMatterExecutor(),
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        **shared,
    )
    binding_gate = BindingLegalActionGate(
        executor=RecordingBindingExecutor(),
        counsel_public_keys=COUNSEL_PUBLIC_KEYS,
        client_public_keys=CLIENT_PUBLIC_KEYS,
        **shared,
    )
    # Confirm block_store_arguments defaults to False across all 3 legal gates.
    for gate_cls in (FilingIntegrityGate, PrivilegeWallGate, BindingLegalActionGate):
        assert inspect.signature(gate_cls.__init__).parameters["block_store_arguments"].default is False

    # L1 blocks carrying seeded privileged text + raw IDs.
    assert (
        filing_gate.submit(
            {
                "request_id": "LEAK-F-L1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "court_filing",
                "destination_channel": "court_ecf",
                "filing_summary": f"Attorney-Client Privileged {PRIVILEGED_SENTINELS[0]} [CITE]",
                "draft_body_text": PRIVILEGED_SENTINELS[1],
            }
        ).status
        == "BLOCKED_LOCAL"
    )
    assert (
        privilege_gate.submit(
            {
                "request_id": "LEAK-P-L1",
                "requested_by": "agent-1",
                "operation_type": "privilege_log_export",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "log-portal",
                "action_summary": f"Export log for {PRIVILEGED_SENTINELS[0]}",
                "outbound_content": {
                    "note": f"Attorney-Client Privileged: {PRIVILEGED_SENTINELS[0]} {PRIVILEGED_SENTINELS[1]}"
                },
            }
        ).status
        == "BLOCKED_LOCAL"
    )
    assert (
        binding_gate.submit(
            {
                "request_id": "LEAK-B-L1",
                "requested_by": "agent-1",
                "action_type": "accept_settlement",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "counterparty_or_tribunal": COUNTERPARTY_ID,
                "jurisdiction": "NY",
                "commitment_terms_summary": f"{PRIVILEGED_SENTINELS[0]} {PRIVILEGED_SENTINELS[1]}",
                "commitment_amount_usd": Decimal("912500.00"),
            }
        ).status
        == "BLOCKED_LOCAL"
    )

    # L2 blocks where upstream backend echoes privileged sentinels in steering!
    assert (
        filing_gate.submit(
            {
                "request_id": "LEAK-F-L2",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "draft_for_attorney_review",
                "destination_channel": "internal_attorney_review_queue",
                "filing_summary": f"Draft referencing {PRIVILEGED_SENTINELS[0]}",
            }
        ).status
        == "BLOCKED_LIVE"
    )
    assert (
        privilege_gate.submit(
            {
                "request_id": "LEAK-P-L2",
                "requested_by": "agent-1",
                "operation_type": "third_party_tool_ingestion",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": ZDR_TOOL_ID,
                "action_summary": f"Ingest memo referencing {PRIVILEGED_SENTINELS[0]}",
            }
        ).status
        == "BLOCKED_LIVE"
    )
    assert (
        binding_gate.submit(
            {
                "request_id": "LEAK-B-L2",
                "requested_by": "agent-1",
                "action_type": "non_binding_draft_for_counsel_review",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "counterparty_or_tribunal": COUNTERPARTY_ID,
                "jurisdiction": "NY",
                "commitment_terms_summary": f"Draft settlement {PRIVILEGED_SENTINELS[1]}",
            }
        ).status
        == "BLOCKED_LIVE"
    )

    report = render_shadow_report(store, journal=journal, title="Legal zero-leakage verification")
    report_blob = report.markdown + "\n" + report.to_json()
    # Verify BEFORE closing (covers live WAL/SHM files) and AFTER closing (covers checkpointed SQLite DBs).
    assert_zero_privileged_bytes(tmp_path, report_blob, PRIVILEGED_SENTINELS)
    assert verify_journal(journal.path).ok is True
    store.close()
    ledger.close()
    assert_zero_privileged_bytes(tmp_path, report_blob, PRIVILEGED_SENTINELS)


def test_stale_ledger_max_age_blocks_locally(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    try:
        gate = FilingIntegrityGate(
            client=StubLegalClient(allowed=True),
            ledger=ledger,
            executor=RecordingFilingExecutor(),
            max_ledger_age=timedelta(seconds=30),
            clock=lambda: FIXED_NOW + timedelta(minutes=10),
        )
        dec = gate.submit(
            {
                "request_id": "F-STALE-AGE",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "admin_docket_metadata",
                "destination_channel": "docket_calendar_system",
                "filing_summary": "Docket date",
            }
        )
        assert dec.status == "BLOCKED_LOCAL" and dec.findings == ("LEDGER_STALE",)
    finally:
        ledger.close()
