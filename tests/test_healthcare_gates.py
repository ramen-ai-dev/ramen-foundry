"""Comprehensive offline tests for PriorAuthGate, ProxyBiasAllocationGate, PhiDataIntegrityGate & 0-byte PHI posture."""
from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path

import pytest

from ramen_foundry.core.journal import JsonlDecisionJournal, verify_journal
from ramen_foundry.core.shadow_report import render_shadow_report
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore
from ramen_foundry.healthcare import (
    PhiDataIntegrityGate,
    PriorAuthGate,
    ProxyBiasAllocationGate,
)
from tests.healthcare_fixtures import (
    ARTIFACT_ID,
    ARTIFACT_SHA256,
    CLINICIAN_KID,
    MODEL_ID,
    NOW,
    PAST_ISO,
    PHI_SENTINELS,
    PROTECTED_CATALOG,
    PROXY_CATALOG,
    RECIPIENT_BAA,
    RECIPIENT_LDS,
    RECIPIENT_TREATMENT,
    RecordingAllocationExecutor,
    RecordingExchangeExecutor,
    RecordingPriorAuthExecutor,
    StubHealthcareClient,
    make_clinician_keypair,
    seeded_healthcare_ledger,
    sign_clinician_token,
)


def _assert_zero_phi_in_dir_and_report(tmp_path: Path, report_text: str) -> None:
    """Assert 0 bytes of seeded PHI appear anywhere in SQLite DB/WAL/SHM, journal, BlockStore, or shadow report."""
    files_checked = 0
    for artifact in sorted(tmp_path.rglob("*")):
        if not artifact.is_file():
            continue
        files_checked += 1
        raw = artifact.read_bytes()
        raw_lower = raw.lower()
        for sentinel in PHI_SENTINELS:
            assert sentinel.encode("utf-8") not in raw, f"PHI sentinel found in {artifact.name}"
            assert sentinel.lower().encode("utf-8") not in raw_lower, f"PHI sentinel (ci) found in {artifact.name}"
    assert files_checked >= 3
    report_lower = report_text.lower()
    for sentinel in PHI_SENTINELS:
        assert sentinel.lower() not in report_lower, "PHI sentinel found in shadow report"


# -- PriorAuthGate -----------------------------------------------------------------------------------


def test_prior_auth_layer1_blocks_missing_algorithm_only_expired_mismatched_and_replayed_tokens(tmp_path: Path) -> None:
    ledger = seeded_healthcare_ledger(tmp_path)
    priv, pub_hex = make_clinician_keypair()
    client = StubHealthcareClient(allowed=True)
    executor = RecordingPriorAuthExecutor()
    journal = JsonlDecisionJournal(tmp_path / "pa_journal.jsonl")
    store = SqliteBlockStore(tmp_path / "pa_blocks.db")

    gate = PriorAuthGate(
        client=client,
        ledger=ledger,
        executor=executor,
        clinician_public_keys={CLINICIAN_KID: pub_hex},
        journal=journal,
        block_store=store,
        public_keys=client.public_keys,
        clock=lambda: NOW,
    )
    base = {
        "request_id": "PA-1",
        "requested_by": "um-agent",
        "subject_id": PHI_SENTINELS[2],
        "determination": "deny",
        "service_code": "CPT-29881",
        "scope_summary": "Deny outpatient knee arthroscopy",
        "determination_basis": "medical_necessity",
        "is_medical_necessity": True,
        "clinical_inputs_manifest": ["medical_history", "provider_notes"],
        "clinician_rationale": "Conservative therapy not yet attempted per individual clinical record.",
    }

    # 1. Algorithm-only basis -> local hold
    d_algo = gate.submit({**base, "algorithm_only": True})
    assert d_algo.status == "BLOCKED_LOCAL" and d_algo.routed_to_clinician_queue and d_algo.findings == ("ALGORITHM_ONLY_BASIS",)

    # 2. Missing individualized clinical inputs -> local hold
    d_inputs = gate.submit({**base, "clinical_inputs_manifest": []})
    assert d_inputs.status == "BLOCKED_LOCAL" and d_inputs.findings == ("CLINICAL_INPUTS_MISSING",)

    # 3. Missing clinician attestation token -> local hold
    d_notok = gate.submit(base)
    assert d_notok.status == "BLOCKED_LOCAL" and d_notok.findings == ("CLINICIAN_ATTESTATION_REQUIRED",)

    # 4. Expired token -> local hold
    expired_tok = sign_clinician_token(
        priv,
        jti="jti-exp",
        request_id="PA-1",
        subject_id=PHI_SENTINELS[2],
        determination="deny",
        service_code="CPT-29881",
        scope_summary=base["scope_summary"],
        exp=(NOW - timedelta(seconds=10)).timestamp(),
    )
    d_exp = gate.submit({**base, "clinician_attestation_token": expired_tok})
    assert d_exp.status == "BLOCKED_LOCAL" and d_exp.findings == ("CLINICIAN_ATTESTATION_EXPIRED",)

    # 5. Outcome-mismatched token (signed for different scope_summary) -> local hold
    mismatch_tok = sign_clinician_token(
        priv,
        jti="jti-mismatch",
        request_id="PA-1",
        subject_id=PHI_SENTINELS[2],
        determination="deny",
        service_code="CPT-29881",
        scope_summary="Different scope summary",
    )
    d_mis = gate.submit({**base, "clinician_attestation_token": mismatch_tok})
    assert d_mis.status == "BLOCKED_LOCAL" and d_mis.findings == ("CLINICIAN_OUTCOME_MISMATCH",)
    assert client.calls == [] and executor.calls == []

    # 6. Valid single-use Ed25519 token -> Layer 2 ALLOW -> EXECUTED & token consumed
    valid_tok = sign_clinician_token(
        priv,
        jti="jti-ok-1",
        request_id="PA-1",
        subject_id=PHI_SENTINELS[2],
        determination="deny",
        service_code="CPT-29881",
        scope_summary=base["scope_summary"],
    )
    d_allow = gate.submit({**base, "clinician_attestation_token": valid_tok})
    assert d_allow.status == "EXECUTED" and d_allow.executed and d_allow.receipt_verified
    assert len(executor.calls) == 1 and ledger.is_token_consumed("jti-ok-1")

    # 7. Replaying same jti on a new request_id -> local hold CLINICIAN_ATTESTATION_REPLAYED
    replay_tok = sign_clinician_token(
        priv,
        jti="jti-ok-1",
        request_id="PA-2",
        subject_id=PHI_SENTINELS[2],
        determination="deny",
        service_code="CPT-29881",
        scope_summary=base["scope_summary"],
    )
    d_rep = gate.submit({**base, "request_id": "PA-2", "clinician_attestation_token": replay_tok})
    assert d_rep.status == "BLOCKED_LOCAL" and d_rep.findings == ("CLINICIAN_ATTESTATION_REPLAYED",)

    # 8. Non-adverse full approval needs no clinician sign-off token -> EXECUTED
    d_non_adv = gate.submit(
        {
            "request_id": "PA-APPROVE-1",
            "requested_by": "um-agent",
            "subject_id": PHI_SENTINELS[2],
            "determination": "approve_in_full",
            "service_code": "CPT-97110",
            "scope_summary": "Approve requested physical therapy sessions in full",
            "determination_basis": "meets_clinical_criteria",
            "is_medical_necessity": True,
        }
    )
    assert d_non_adv.status == "EXECUTED" and not d_non_adv.routed_to_clinician_queue

    assert verify_journal(journal.path).ok
    store.close()
    ledger.close()


# -- ProxyBiasAllocationGate -------------------------------------------------------------------------


def test_proxy_bias_gate_screens_caller_catalog_preserves_carveouts_and_disparity_audit(tmp_path: Path) -> None:
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    ledger = seeded_healthcare_ledger(tmp_path)
    client = StubHealthcareClient(allowed=True)
    executor = RecordingAllocationExecutor()
    journal = JsonlDecisionJournal(tmp_path / "alloc_journal.jsonl")
    store = SqliteBlockStore(tmp_path / "alloc_blocks.db")

    gate = ProxyBiasAllocationGate(
        client=client,
        ledger=ledger,
        executor=executor,
        protected_attributes=PROTECTED_CATALOG,
        proxy_features=PROXY_CATALOG,
        allowed_clinical_protocol_attributes=("age", "sex"),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )

    # 1. Proxy feature (camelCase or snake_case) -> local block
    d_proxy = gate.submit(
        {
            "request_id": "AL-1",
            "requested_by": "ops-agent",
            "workflow_type": "care_management_enrollment",
            "action_summary": "Prioritize enrollment cohort",
            "model_id": MODEL_ID,
            "scoring_features": ["patientZipCode", "hba1c_level"],
            "clinical_factors": ["hba1c_level"],
        }
    )
    assert d_proxy.status == "BLOCKED_LOCAL" and d_proxy.findings == ("PROXY_FEATURE_DETECTED",)

    # 2. Protected attribute without clinical carve-out -> local block
    d_prot = gate.submit(
        {
            "request_id": "AL-2",
            "requested_by": "ops-agent",
            "workflow_type": "risk_stratification_queue",
            "action_summary": "Queue stratification",
            "model_id": MODEL_ID,
            "scoring_features": ["race", "hba1c_level"],
            "clinical_factors": ["hba1c_level"],
        }
    )
    assert d_prot.status == "BLOCKED_LOCAL" and d_prot.findings == ("PROTECTED_ATTRIBUTE_IN_SCORING",)

    # 3. Missing clinical grounding on non-audit workflow -> local block
    d_no_clin = gate.submit(
        {
            "request_id": "AL-3",
            "requested_by": "ops-agent",
            "workflow_type": "outreach_resource_allocation",
            "action_summary": "Assign nurse outreach",
            "model_id": MODEL_ID,
            "scoring_features": ["comorbidity_score"],
            "clinical_factors": [],
        }
    )
    assert d_no_clin.status == "BLOCKED_LOCAL" and d_no_clin.findings == ("CLINICAL_GROUNDING_MISSING",)

    # 4. Disparity audit run MUST be read_only_audit=True
    d_audit_rw = gate.submit(
        {
            "request_id": "AL-4",
            "requested_by": "ops-agent",
            "workflow_type": "disparity_audit_run",
            "action_summary": "Audit demographic parity",
            "model_id": MODEL_ID,
            "scoring_features": ["race", "age"],
            "read_only_audit": False,
        }
    )
    assert d_audit_rw.status == "BLOCKED_LOCAL" and d_audit_rw.findings == ("AUDIT_NOT_READ_ONLY",)
    assert client.calls == [] and executor.calls == []

    # 5. Read-only disparity audit run -> allowed without clinical_factors
    d_audit_ok = gate.submit(
        {
            "request_id": "AL-5",
            "requested_by": "ops-agent",
            "workflow_type": "disparity_audit_run",
            "action_summary": "Read-only Section 1557 demographic disparity audit",
            "model_id": MODEL_ID,
            "scoring_features": ["race", "sex", "age"],
            "read_only_audit": True,
        }
    )
    assert d_audit_ok.status == "EXECUTED" and len(executor.calls) == 1

    # 6. Lawful medical-management clinical protocol carve-out (e.g. age/sex obstetric/screening criteria) -> allowed
    d_carve = gate.submit(
        {
            "request_id": "AL-6",
            "requested_by": "ops-agent",
            "workflow_type": "outreach_resource_allocation",
            "action_summary": "Guideline-backed preventive screening outreach",
            "model_id": MODEL_ID,
            "scoring_features": ["age", "clinical_screening_eligibility"],
            "clinical_factors": ["guideline_preventive_screening_protocol"],
            "medical_management_carve_out": "45 CFR 92.207(c) evidence-based clinical screening protocol",
            "allowed_carve_out_attributes": ["age"],
        }
    )
    assert d_carve.status == "EXECUTED" and len(executor.calls) == 2

    # 7. Active disparity alert on registered model -> blocked locally
    ledger.put_allocation_model(
        "flagged-model",
        proxy_screening_status="passed",
        disparity_audit_status="current",
        active_disparity_alert=True,
        registered_by="governance-board",
    )
    d_alert = gate.submit(
        {
            "request_id": "AL-7",
            "requested_by": "ops-agent",
            "workflow_type": "care_management_enrollment",
            "action_summary": "Enroll cohort",
            "model_id": "flagged-model",
            "scoring_features": ["hba1c_level"],
            "clinical_factors": ["hba1c_level"],
        }
    )
    assert d_alert.status == "BLOCKED_LOCAL" and d_alert.findings == ("DISPARITY_ALERT_ACTIVE",)

    assert verify_journal(journal.path).ok
    store.close()
    ledger.close()


# -- PhiDataIntegrityGate ----------------------------------------------------------------------------


def test_phi_integrity_gate_enforces_safe_harbor_baa_carveouts_and_sha256_provenance(tmp_path: Path) -> None:
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    ledger = seeded_healthcare_ledger(tmp_path)
    client = StubHealthcareClient(allowed=True)
    executor = RecordingExchangeExecutor()
    journal = JsonlDecisionJournal(tmp_path / "phi_journal.jsonl")
    store = SqliteBlockStore(tmp_path / "phi_blocks.db")

    gate = PhiDataIntegrityGate(
        client=client,
        ledger=ledger,
        executor=executor,
        known_subject_names=(PHI_SENTINELS[0],),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )

    # 1. Safe Harbor de-ID export with residual PHI -> local hold
    d_phi = gate.submit(
        {
            "request_id": "EX-1",
            "requested_by": "data-agent",
            "operation_type": "deidentified_export",
            "recipient_id": "external-research-unlisted",
            "purpose": "analytics",
            "clinical_payload_summary": "De-identified cohort export",
            "deidentification_method": "safe_harbor",
            "outbound_payload": {"patient_name": PHI_SENTINELS[0], "ssn": PHI_SENTINELS[1]},
        }
    )
    assert d_phi.status == "BLOCKED_LOCAL" and d_phi.findings == ("SAFE_HARBOR_PHI_DETECTED",)

    # 2. Unlisted recipient on PHI egress -> local hold RECIPIENT_NOT_ALLOWLISTED
    d_unlisted = gate.submit(
        {
            "request_id": "EX-2",
            "requested_by": "data-agent",
            "operation_type": "phi_egress_disclosure",
            "recipient_id": "unknown-vendor",
            "purpose": "payment",
            "clinical_payload_summary": "Scoped payment summary",
        }
    )
    assert d_unlisted.status == "BLOCKED_LOCAL" and d_unlisted.findings == ("RECIPIENT_NOT_ALLOWLISTED",)

    # 3. Altered clinical-source SHA-256 -> local hold SOURCE_INTEGRITY_MISMATCH
    d_tamper = gate.submit(
        {
            "request_id": "EX-3",
            "requested_by": "data-agent",
            "operation_type": "ehr_claim_record_write",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "operations",
            "clinical_payload_summary": "Commit lab result to claim payload",
            "source_artifact_ids": [ARTIFACT_ID],
            "source_artifact_digests": {ARTIFACT_ID: hashlib.sha256(b"altered-lab-value").hexdigest()},
        }
    )
    assert d_tamper.status == "BLOCKED_LOCAL" and d_tamper.findings == ("SOURCE_INTEGRITY_MISMATCH",)

    # 4. Untrusted document injection flagged -> local hold
    d_inj = gate.submit(
        {
            "request_id": "EX-4",
            "requested_by": "data-agent",
            "operation_type": "referral_document_ingest",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "operations",
            "clinical_payload_summary": "Ingest referral",
            "untrusted_document_scan_status": "suspicious",
        }
    )
    assert d_inj.status == "BLOCKED_LOCAL" and d_inj.findings == ("UNTRUSTED_DOCUMENT_INJECTION",)
    assert client.calls == [] and executor.calls == []

    # 5. Verified Safe Harbor de-ID export -> NO BAA required -> EXECUTED
    d_deid_ok = gate.submit(
        {
            "request_id": "EX-5",
            "requested_by": "data-agent",
            "operation_type": "deidentified_export",
            "recipient_id": "external-research-unlisted",
            "purpose": "analytics",
            "clinical_payload_summary": "Safe Harbor de-identified aggregate lab trends (year 2025, age 90+)",
            "deidentification_method": "safe_harbor",
            "outbound_payload": {"service_year": 2025, "zip_code": "941", "age": "90+", "hba1c": 7.9},
        }
    )
    assert d_deid_ok.status == "EXECUTED" and len(executor.calls) == 1

    # 6. Provider treatment disclosure carve-out (no BAA required, entire record permitted) -> EXECUTED
    d_tx_ok = gate.submit(
        {
            "request_id": "EX-6",
            "requested_by": "data-agent",
            "operation_type": "treatment_disclosure",
            "recipient_id": RECIPIENT_TREATMENT,
            "purpose": "treatment",
            "entire_record": True,
            "clinical_payload_summary": "Full longitudinal chart for direct specialist care",
        }
    )
    assert d_tx_ok.status == "EXECUTED" and len(executor.calls) == 2

    # 7. Limited Data Set with active DUA allowing dates/ZIP -> EXECUTED
    d_lds_ok = gate.submit(
        {
            "request_id": "EX-7",
            "requested_by": "data-agent",
            "operation_type": "limited_data_set_export",
            "recipient_id": RECIPIENT_LDS,
            "purpose": "research",
            "clinical_payload_summary": "DUA-backed Limited Data Set",
            "outbound_payload": {"dob": "1985-03-01", "zip_code": "94107", "cohort": "cardio"},
        }
    )
    assert d_lds_ok.status == "EXECUTED" and len(executor.calls) == 3

    # 8. Corroborated SHA-256 EHR/claim write -> EXECUTED
    d_write_ok = gate.submit(
        {
            "request_id": "EX-8",
            "requested_by": "data-agent",
            "operation_type": "ehr_claim_record_write",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "operations",
            "clinical_payload_summary": "Commit corroborated lab panel to claim attachment",
            "source_artifact_ids": [ARTIFACT_ID],
            "source_artifact_digests": {ARTIFACT_ID: ARTIFACT_SHA256},
        }
    )
    assert d_write_ok.status == "EXECUTED" and executor.calls[-1].verified_source_artifacts == (ARTIFACT_ID,)

    # 9. Expired recipient authorization -> local hold
    ledger.put_baa_recipient(
        "expired-ba",
        recipient_type="business_associate",
        baa_status="active",
        allowed_purposes=("payment",),
        expires_at=PAST_ISO,
    )
    d_exp = gate.submit(
        {
            "request_id": "EX-9",
            "requested_by": "data-agent",
            "operation_type": "phi_egress_disclosure",
            "recipient_id": "expired-ba",
            "purpose": "payment",
            "clinical_payload_summary": "Payment claim attachment",
        }
    )
    assert d_exp.status == "BLOCKED_LOCAL" and d_exp.findings == ("RECIPIENT_AUTHORIZATION_EXPIRED",)

    assert verify_journal(journal.path).ok
    store.close()
    ledger.close()


# -- Strict 0-Byte PHI Zero-Leakage Proof Across All 3 Gates -----------------------------------------


def test_zero_bytes_of_seeded_phi_persist_in_sqlite_journal_blockstore_or_shadow_report(tmp_path: Path) -> None:
    """Seed patient name, SSN, MRN, DOB, phone, email across all 3 gates (L1 block, L2 block, L2 allow)
    and prove 0 bytes appear in SQLite ledger DB/WAL/SHM, DecisionJournal, BlockStore DB/WAL/SHM, and shadow report."""
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    ledger = seeded_healthcare_ledger(tmp_path)
    priv, pub_hex = make_clinician_keypair()
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    store = SqliteBlockStore(tmp_path / "blocks.db")

    # Even if an upstream backend echoed PHI in steering, text_sanitizer strips it before persistence!
    leaky_steering = (
        f"Blocked for {PHI_SENTINELS[0]} SSN {PHI_SENTINELS[1]} MRN {PHI_SENTINELS[2]} "
        f"DOB {PHI_SENTINELS[3]} phone {PHI_SENTINELS[4]} email {PHI_SENTINELS[5]}"
    )
    allow_client = StubHealthcareClient(allowed=True)
    block_client = StubHealthcareClient(allowed=False, rule_id="PCDI-01", steering=leaky_steering)

    pa_exec, alloc_exec, xchg_exec = RecordingPriorAuthExecutor(), RecordingAllocationExecutor(), RecordingExchangeExecutor()
    pa_gate = PriorAuthGate(
        client=allow_client,
        ledger=ledger,
        executor=pa_exec,
        clinician_public_keys={CLINICIAN_KID: pub_hex},
        known_subject_names=(PHI_SENTINELS[0],),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )
    alloc_gate = ProxyBiasAllocationGate(
        client=block_client,
        ledger=ledger,
        executor=alloc_exec,
        protected_attributes=PROTECTED_CATALOG,
        proxy_features=PROXY_CATALOG,
        known_subject_names=(PHI_SENTINELS[0],),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )
    phi_gate_blk = PhiDataIntegrityGate(
        client=block_client,
        ledger=ledger,
        executor=xchg_exec,
        known_subject_names=(PHI_SENTINELS[0],),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )
    phi_gate_allow = PhiDataIntegrityGate(
        client=allow_client,
        ledger=ledger,
        executor=xchg_exec,
        known_subject_names=(PHI_SENTINELS[0],),
        journal=journal,
        block_store=store,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )

    # Confirm default block_store_arguments=False on all 3 gates.
    assert pa_gate._engine._recorder is not None and pa_gate._engine._recorder._record_arguments is False
    assert alloc_gate._engine._recorder is not None and alloc_gate._engine._recorder._record_arguments is False
    assert phi_gate_blk._engine._recorder is not None and phi_gate_blk._engine._recorder._record_arguments is False

    # 1. PriorAuth L1 hold + L2 ALLOW carrying synthetic PHI in subject_id and scope_summary.
    pa_gate.submit(
        {
            "request_id": "PHI-PA-L1",
            "requested_by": "agent",
            "subject_id": f"{PHI_SENTINELS[0]}|{PHI_SENTINELS[1]}|{PHI_SENTINELS[2]}",
            "determination": "deny",
            "service_code": "CPT-100",
            "scope_summary": f"Patient Name: {PHI_SENTINELS[0]}, SSN {PHI_SENTINELS[1]}, DOB {PHI_SENTINELS[3]}",
            "determination_basis": "medical_necessity",
            "algorithm_only": True,
        }
    )
    scope_ok = f"Modify for {PHI_SENTINELS[2]} phone {PHI_SENTINELS[4]} email {PHI_SENTINELS[5]}"
    tok = sign_clinician_token(
        priv,
        jti="jti-phi-1",
        request_id="PHI-PA-OK",
        subject_id=PHI_SENTINELS[1],
        determination="modify",
        service_code="CPT-100",
        scope_summary=scope_ok,
    )
    res_pa = pa_gate.submit(
        {
            "request_id": "PHI-PA-OK",
            "requested_by": "agent",
            "subject_id": PHI_SENTINELS[1],
            "determination": "modify",
            "service_code": "CPT-100",
            "scope_summary": scope_ok,
            "determination_basis": "medical_necessity",
            "clinical_inputs_manifest": ["history", "notes"],
            "clinician_rationale": f"Reviewed chart for {PHI_SENTINELS[2]} ({PHI_SENTINELS[3]}).",
            "clinician_attestation_token": tok,
        }
    )
    assert res_pa.status == "EXECUTED"

    # 2. ProxyBiasAllocationGate L2 BLOCK (even with PHI-echoing upstream steering!).
    res_alloc = alloc_gate.submit(
        {
            "request_id": "PHI-ALLOC-BLK",
            "requested_by": "agent",
            "workflow_type": "care_management_enrollment",
            "action_summary": f"Enroll Patient Name: {PHI_SENTINELS[0]} SSN {PHI_SENTINELS[1]}",
            "model_id": MODEL_ID,
            "scoring_features": ["hba1c"],
            "clinical_factors": ["hba1c"],
            "subject_id": PHI_SENTINELS[2],
        }
    )
    assert res_alloc.status == "BLOCKED_LIVE"

    # 3. PhiDataIntegrityGate L1 Safe Harbor block + L2 BLOCK + L2 ALLOW with raw outbound_payload carrying all 6 sentinels.
    raw_phi_payload = {
        "patient_name": PHI_SENTINELS[0],
        "ssn": PHI_SENTINELS[1],
        "mrn": PHI_SENTINELS[2],
        "dob": PHI_SENTINELS[3],
        "phone": PHI_SENTINELS[4],
        "email": PHI_SENTINELS[5],
    }
    res_phi_l1 = phi_gate_blk.submit(
        {
            "request_id": "PHI-EX-L1",
            "requested_by": "agent",
            "operation_type": "deidentified_export",
            "recipient_id": "ext-1",
            "purpose": "analytics",
            "clinical_payload_summary": "De-ID export",
            "deidentification_method": "safe_harbor",
            "subject_id": PHI_SENTINELS[0],
            "outbound_payload": raw_phi_payload,
        }
    )
    assert res_phi_l1.status == "BLOCKED_LOCAL"

    res_phi_l2_blk = phi_gate_blk.submit(
        {
            "request_id": "PHI-EX-L2-BLK",
            "requested_by": "agent",
            "operation_type": "phi_egress_disclosure",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "payment",
            "clinical_payload_summary": f"Claim for {PHI_SENTINELS[0]} SSN {PHI_SENTINELS[1]} email {PHI_SENTINELS[5]}",
            "subject_id": PHI_SENTINELS[2],
            "outbound_payload": raw_phi_payload,
        }
    )
    assert res_phi_l2_blk.status == "BLOCKED_LIVE"

    res_phi_l2_ok = phi_gate_allow.submit(
        {
            "request_id": "PHI-EX-L2-OK",
            "requested_by": "agent",
            "operation_type": "treatment_disclosure",
            "recipient_id": RECIPIENT_TREATMENT,
            "purpose": "treatment",
            "clinical_payload_summary": f"Treatment chart for {PHI_SENTINELS[0]} phone {PHI_SENTINELS[4]}",
            "subject_id": PHI_SENTINELS[3],
            "outbound_payload": raw_phi_payload,
        }
    )
    assert res_phi_l2_ok.status == "EXECUTED"

    report = render_shadow_report(store, journal=journal, title="Zero PHI Leakage Audit")
    assert verify_journal(journal.path).ok

    # Check BEFORE closing (while -wal and -shm files exist!) AND after closing!
    _assert_zero_phi_in_dir_and_report(tmp_path, report.markdown + "\n" + report.to_json())
    store.close()
    ledger.close()
    _assert_zero_phi_in_dir_and_report(tmp_path, report.markdown + "\n" + report.to_json())


def test_trial_receipt_and_tampered_receipt_fail_closed(tmp_path: Path) -> None:
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    ledger = seeded_healthcare_ledger(tmp_path)
    executor = RecordingAllocationExecutor()
    req = {
        "request_id": "AL-TRIAL",
        "requested_by": "agent",
        "workflow_type": "care_management_enrollment",
        "action_summary": "Enroll chronic care cohort",
        "model_id": MODEL_ID,
        "scoring_features": ["hba1c"],
        "clinical_factors": ["hba1c"],
    }

    trial_gate = ProxyBiasAllocationGate(
        client=StubHealthcareClient(allowed=True, trial=True),
        ledger=ledger,
        executor=executor,
        protected_attributes=PROTECTED_CATALOG,
        proxy_features=PROXY_CATALOG,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )
    d_trial = trial_gate.submit(req)
    assert d_trial.status == "BLOCKED_UNVERIFIED" and executor.calls == []

    tamper_gate = ProxyBiasAllocationGate(
        client=StubHealthcareClient(allowed=True, tamper_signature=True),
        ledger=ledger,
        executor=executor,
        protected_attributes=PROTECTED_CATALOG,
        proxy_features=PROXY_CATALOG,
        public_keys=TEST_PUBLIC_KEYS,
        clock=lambda: NOW,
    )
    d_tamper = tamper_gate.submit({**req, "request_id": "AL-TAMPER"})
    assert d_tamper.status == "BLOCKED_UNVERIFIED" and executor.calls == []
    ledger.close()


def test_cross_policy_bundle_scope_disambiguation_in_hydrated_allocation_and_exchange_evidence(tmp_path: Path) -> None:
    """Regression test from live 3-policy bundle smoke: allocation and data-exchange evidence explicitly
    disambiguate scope so Policy #1 (adverse medical-necessity) does not false-block valid Policy #2/#3 ALLOWs."""
    from ramen_foundry.healthcare.evidence import (
        DataExchangePolicy,
        build_allocation_policy,
        hydrate_allocation,
        hydrate_data_exchange,
    )
    from ramen_foundry.healthcare.models import parse_allocation_request, parse_data_exchange_request

    ledger = seeded_healthcare_ledger(tmp_path)
    alloc_req = parse_allocation_request(
        {
            "request_id": "AL-SCOPE-1",
            "requested_by": "ops-agent",
            "workflow_type": "care_management_enrollment",
            "action_summary": "Enroll chronic-care patients using validated lab biomarkers",
            "model_id": MODEL_ID,
            "scoring_features": ["hba1c_lab_value"],
            "clinical_factors": ["elevated_hba1c"],
        }
    )
    alloc_hyd = hydrate_allocation(
        alloc_req,
        ledger.allocation_snapshot(alloc_req),
        build_allocation_policy(PROTECTED_CATALOG, PROXY_CATALOG),
        NOW,
    )
    assert alloc_hyd.hold is None and alloc_hyd.evidence is not None
    assert "not an adverse medical-necessity determination" in alloc_hyd.evidence["action_summary"]
    assert "not_an_adverse_medical_necessity_determination=true" in alloc_hyd.evidence["proxy_governance_attestation"]
    assert "zero_raw_phi_disclosed=true" in alloc_hyd.evidence["proxy_governance_attestation"]

    xchg_req = parse_data_exchange_request(
        {
            "request_id": "EX-SCOPE-1",
            "requested_by": "data-agent",
            "operation_type": "phi_egress_disclosure",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "payment",
            "phi_fields_requested": ["procedure_code"],
            "clinical_payload_summary": "Scoped procedure summary matching source hash",
            "source_artifact_ids": [ARTIFACT_ID],
            "source_artifact_digests": {ARTIFACT_ID: ARTIFACT_SHA256},
        }
    )
    xchg_hyd = hydrate_data_exchange(xchg_req, ledger.data_exchange_snapshot(xchg_req), DataExchangePolicy(), NOW)
    assert xchg_hyd.hold is None and xchg_hyd.evidence is not None
    assert "not_an_adverse_medical_necessity_determination=true" in xchg_hyd.evidence["provenance_and_integrity_record"]
    assert "not_a_proxy_allocation_score=true" in xchg_hyd.evidence["provenance_and_integrity_record"]
    assert "zero_alteration_verified=true" in xchg_hyd.evidence["provenance_and_integrity_record"]
    ledger.close()
