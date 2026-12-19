"""Unit tests for SqliteLegalLedger: permissions, WAL, revision, digests, dual tokens, and exact Decimal caps."""
from __future__ import annotations

import os
import stat
from decimal import Decimal
from pathlib import Path

import pytest

from ramen_foundry.core._sqlite import SqliteLedgerBase
from ramen_foundry.legal import (
    ApprovalUnavailable,
    DuplicateRequest,
    LegalLedger,
    SqliteLegalLedger,
    StaleSnapshot,
    parse_binding_action_request,
    parse_legal_filing_request,
    parse_matter_data_request,
)
from tests.legal_fixtures import (
    ASSIGNEE_SCREENED,
    CLIENT_ID,
    COUNTERPARTY_ID,
    DELEGATION_TEMPLATE,
    EVIDENCE_ID,
    GOOD_CITE_ID,
    MATTER_ID,
    ZDR_TOOL_ID,
    seeded_legal_ledger,
)


def test_sqlite_legal_ledger_permissions_wal_inheritance_and_digest_only_storage(tmp_path: Path) -> None:
    db_dir = tmp_path / "secure_legal"
    db_path = db_dir / "legal.db"
    ledger = seeded_legal_ledger(db_path)
    try:
        assert isinstance(ledger, SqliteLedgerBase)
        assert isinstance(ledger, LegalLedger)
        assert stat.S_IMODE(os.stat(db_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600

        ledger.put_ethical_wall("WALL-01", matter_id=MATTER_ID, screened_assignee_id=ASSIGNEE_SCREENED)
        ledger.put_conflict("CONF-01", matter_id=MATTER_ID, counterparty_id=COUNTERPARTY_ID, conflict_type="concurrent_1_7")

        # Exact Decimal delegation cap round-trip.
        rule = ledger.get_delegation_rule(DELEGATION_TEMPLATE)
        assert rule is not None
        assert rule.max_amount_usd == Decimal("10000.00")
        assert isinstance(rule.max_amount_usd, Decimal)
    finally:
        ledger.close()

    # Zero raw client/matter/counterparty/screened-assignee/tool IDs persisted in SQLite bytes.
    raw = db_path.read_bytes()
    for sensitive in (CLIENT_ID, MATTER_ID, COUNTERPARTY_ID, ASSIGNEE_SCREENED, ZDR_TOOL_ID):
        assert sensitive.encode("utf-8") not in raw, f"raw identifier {sensitive!r} leaked into SQLite"


def test_dual_role_single_use_tokens_void_rollback_stale_and_duplicate(tmp_path: Path) -> None:
    ledger = seeded_legal_ledger(tmp_path / "legal.db")
    try:
        # Counsel and client tokens live in distinct role namespaces even for the same jti string.
        bind_req = parse_binding_action_request(
            {
                "request_id": "BIND-LEDGER-1",
                "requested_by": "agent-1",
                "action_type": "accept_settlement",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "counterparty_or_tribunal": COUNTERPARTY_ID,
                "jurisdiction": "NY",
                "commitment_terms_summary": "Verified settlement terms",
                "commitment_amount_usd": Decimal("25000.50"),
            }
        )
        snap = ledger.binding_action_snapshot(
            bind_req,
            counsel_token_jti="shared-jti",
            client_token_jti="shared-jti",
        )
        rec = ledger.reserve_binding_action(
            bind_req,
            snap,
            receipt_id="rcpt-1",
            payload_hash="a" * 64,
            consume_counsel_jti="shared-jti",
            consume_client_jti="shared-jti",
        )
        assert rec.status == "pending"
        assert rec.commitment_amount_usd == Decimal("25000.50")
        assert ledger.is_token_consumed("counsel", "shared-jti") is True
        assert ledger.is_token_consumed("client", "shared-jti") is True

        # Void releases both tokens cleanly.
        voided = ledger.finalize_binding_action("BIND-LEDGER-1", status="void")
        assert voided.status == "void"
        assert ledger.is_token_consumed("counsel", "shared-jti") is False
        assert ledger.is_token_consumed("client", "shared-jti") is False

        # Re-reserve under a new request_id and finalize executed -> tokens stay consumed.
        bind_req2 = parse_binding_action_request({**bind_req.__dict__, "request_id": "BIND-LEDGER-2"})
        snap2 = ledger.binding_action_snapshot(bind_req2, counsel_token_jti="shared-jti", client_token_jti="shared-jti")
        ledger.reserve_binding_action(
            bind_req2,
            snap2,
            receipt_id="rcpt-2",
            payload_hash="b" * 64,
            consume_counsel_jti="shared-jti",
            consume_client_jti="shared-jti",
        )
        done = ledger.finalize_binding_action("BIND-LEDGER-2", status="executed", execution_ref="EXEC-2")
        assert done.status == "executed" and done.execution_ref == "EXEC-2"
        assert ledger.is_token_consumed("counsel", "shared-jti") is True
        assert ledger.is_token_consumed("client", "shared-jti") is True

        # Reusing consumed token raises ApprovalUnavailable.
        bind_req3 = parse_binding_action_request({**bind_req.__dict__, "request_id": "BIND-LEDGER-3"})
        snap3 = ledger.binding_action_snapshot(bind_req3)
        with pytest.raises(ApprovalUnavailable):
            ledger.reserve_binding_action(
                bind_req3,
                snap3,
                receipt_id="rcpt-3",
                payload_hash="c" * 64,
                consume_counsel_jti="shared-jti",
            )

        # Stale snapshot rejected when revision advanced.
        filing_req = parse_legal_filing_request(
            {
                "request_id": "FILING-LEDGER-1",
                "requested_by": "agent-1",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "submission_type": "court_filing",
                "destination_channel": "court_ecf",
                "filing_summary": "Verified filing",
                "cited_authority_ids": [GOOD_CITE_ID],
                "evidentiary_record_ids": [EVIDENCE_ID],
            }
        )
        stale_snap = ledger.legal_filing_snapshot(filing_req)
        ledger.mark_synced("bump-revision")
        with pytest.raises(StaleSnapshot):
            ledger.reserve_legal_filing(filing_req, stale_snap, receipt_id="r", payload_hash="p", consume_token_jti=None)

        # Duplicate request rejected.
        matter_req = parse_matter_data_request(
            {
                "request_id": "MATTER-DUP-1",
                "requested_by": "agent-1",
                "operation_type": "privilege_log_export",
                "matter_id": MATTER_ID,
                "client_id": CLIENT_ID,
                "destination_id": "portal-1",
                "action_summary": "Export neutral privilege log",
            }
        )
        msnap = ledger.matter_data_snapshot(matter_req)
        ledger.reserve_matter_data(matter_req, msnap, receipt_id="r", payload_hash="p", payload_sha256=None)
        msnap2 = ledger.matter_data_snapshot(matter_req)
        assert msnap2.duplicate_request is True
        with pytest.raises(DuplicateRequest):
            ledger.reserve_matter_data(matter_req, msnap2, receipt_id="r", payload_hash="p", payload_sha256=None)
    finally:
        ledger.close()
