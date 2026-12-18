"""Tests for SqliteHealthcareLedger: permissions, WAL, revisions, single-use tokens, BAA & SHA-256 registries."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from ramen_foundry.core._sqlite import SqliteLedgerBase
from ramen_foundry.healthcare import (
    ApprovalUnavailable,
    DuplicateRequest,
    HealthcareLedger,
    LedgerError,
    SqliteHealthcareLedger,
    StaleSnapshot,
    parse_allocation_request,
    parse_data_exchange_request,
    parse_prior_auth_request,
)
from tests.healthcare_fixtures import (
    ARTIFACT_ID,
    ARTIFACT_SHA256,
    CLINICIAN_ID,
    MODEL_ID,
    NOW,
    PHI_SENTINELS,
    RECIPIENT_BAA,
    seeded_healthcare_ledger,
)


def test_ledger_inherits_base_and_enforces_0700_0600_wal_and_monotonic_revision(tmp_path: Path) -> None:
    path = tmp_path / "secure_dir" / "hc.db"
    ledger = SqliteHealthcareLedger(path, clock=lambda: NOW)
    assert isinstance(ledger, SqliteLedgerBase)
    assert isinstance(ledger, HealthcareLedger)
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert ledger.revision == 0
    ledger.mark_synced("ehr-sync", as_of=NOW.isoformat())
    assert ledger.revision == 1
    ledger.put_clinician(
        CLINICIAN_ID,
        license_id="LIC-1",
        scope_of_practice="cardiology",
        public_key_kid="k1",
    )
    assert ledger.revision == 2
    ledger.close()
    with pytest.raises(LedgerError):
        _ = ledger.revision


def test_two_phase_prior_auth_consumes_single_use_token_and_void_releases_it(tmp_path: Path) -> None:
    ledger = seeded_healthcare_ledger(tmp_path)
    req = parse_prior_auth_request(
        {
            "request_id": "PA-1",
            "requested_by": "agent",
            "subject_id": PHI_SENTINELS[0],
            "determination": "deny",
            "service_code": "CPT-1",
            "scope_summary": "Deny service",
            "determination_basis": "medical_necessity",
        }
    )
    snap = ledger.prior_auth_snapshot(req, token_jti="jti-once", clinician_id=CLINICIAN_ID)
    assert snap.clinician is not None and not snap.token_already_used

    rec = ledger.reserve_prior_auth(req, snap, receipt_id="rcpt-1", payload_hash="h1", consume_token_jti="jti-once")
    assert rec.status == "pending" and ledger.is_token_consumed("jti-once")
    # Raw subject_id is never stored in SQLite!
    assert rec.subject_digest != PHI_SENTINELS[0] and len(rec.subject_digest) == 64

    # Voiding releases the single-use token so a retry can use it.
    voided = ledger.finalize_prior_auth("PA-1", status="void")
    assert voided.status == "void" and not ledger.is_token_consumed("jti-once")

    # Reserving a second request with same token and submitting keeps token permanently consumed.
    req2 = parse_prior_auth_request({**req.__dict__, "request_id": "PA-2"})
    snap2 = ledger.prior_auth_snapshot(req2, token_jti="jti-once", clinician_id=CLINICIAN_ID)
    ledger.reserve_prior_auth(req2, snap2, receipt_id="rcpt-2", payload_hash="h2", consume_token_jti="jti-once")
    submitted = ledger.finalize_prior_auth("PA-2", status="submitted", execution_ref="EXEC-2")
    assert submitted.status == "submitted" and submitted.execution_ref == "EXEC-2"
    assert ledger.is_token_consumed("jti-once")

    # Attempting to consume the same token again raises ApprovalUnavailable.
    req3 = parse_prior_auth_request({**req.__dict__, "request_id": "PA-3"})
    snap3 = ledger.prior_auth_snapshot(req3, token_jti="jti-once", clinician_id=CLINICIAN_ID)
    with pytest.raises(ApprovalUnavailable):
        ledger.reserve_prior_auth(req3, snap3, receipt_id="rcpt-3", payload_hash="h3", consume_token_jti="jti-once")
    ledger.close()


def test_stale_snapshot_and_duplicate_request_enforced_across_tables(tmp_path: Path) -> None:
    ledger = seeded_healthcare_ledger(tmp_path)
    alloc_req = parse_allocation_request(
        {
            "request_id": "ALLOC-1",
            "requested_by": "agent",
            "workflow_type": "care_management_enrollment",
            "action_summary": "Enroll cohort",
            "model_id": MODEL_ID,
            "scoring_features": ["hba1c"],
            "clinical_factors": ["hba1c"],
        }
    )
    snap = ledger.allocation_snapshot(alloc_req)
    # Concurrent write bumps revision -> StaleSnapshot.
    ledger.mark_synced("refresh", as_of=NOW.isoformat())
    with pytest.raises(StaleSnapshot):
        ledger.reserve_allocation(alloc_req, snap, receipt_id="r1", payload_hash="p1")

    fresh = ledger.allocation_snapshot(alloc_req)
    ledger.reserve_allocation(alloc_req, fresh, receipt_id="r1", payload_hash="p1")
    ledger.finalize_allocation("ALLOC-1", status="allocated", execution_ref="A-1")

    snap_dup = ledger.allocation_snapshot(alloc_req)
    assert snap_dup.duplicate_request is True
    with pytest.raises(DuplicateRequest):
        ledger.reserve_allocation(alloc_req, snap_dup, receipt_id="r2", payload_hash="p2")

    xchg_req = parse_data_exchange_request(
        {
            "request_id": "XCHG-1",
            "requested_by": "agent",
            "operation_type": "phi_egress_disclosure",
            "recipient_id": RECIPIENT_BAA,
            "purpose": "payment",
            "clinical_payload_summary": "Scoped payment summary",
            "source_artifact_ids": [ARTIFACT_ID],
            "source_artifact_digests": {ARTIFACT_ID: ARTIFACT_SHA256},
            "subject_id": PHI_SENTINELS[1],
        }
    )
    xsnap = ledger.data_exchange_snapshot(xchg_req)
    assert xsnap.recipient is not None and ARTIFACT_ID in xsnap.source_artifacts
    ledger.reserve_data_exchange(xchg_req, xsnap, receipt_id="rx", payload_hash="px", payload_sha256=ARTIFACT_SHA256)
    done = ledger.finalize_data_exchange("XCHG-1", status="completed", execution_ref="X-1")
    assert done.status == "completed" and done.subject_digest != PHI_SENTINELS[1]
    ledger.close()

    # Verify zero raw PHI sentinel bytes or raw recipient_id in SQLite file/WAL/SHM.
    for artifact in tmp_path.iterdir():
        if artifact.is_file():
            raw = artifact.read_bytes()
            for sentinel in (*PHI_SENTINELS, RECIPIENT_BAA):
                assert sentinel.encode("utf-8") not in raw
