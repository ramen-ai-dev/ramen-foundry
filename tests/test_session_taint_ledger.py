"""Unit tests for SqliteSessionTaintLedger (permissions, WAL, revisions, two-phase commits, 0-byte raw persistence)."""
from __future__ import annotations

import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ramen_foundry.core._sqlite import DuplicateRequest, LedgerError, StaleSnapshot
from ramen_foundry.security import SessionActionRequest, SessionTaintLedger, SqliteSessionTaintLedger

FIXED_NOW = datetime(2026, 12, 27, 8, 0, 0, tzinfo=timezone.utc)


def test_sqlite_session_taint_ledger_permissions_revisions_and_digest_only_storage(tmp_path: Path) -> None:
    db_dir = tmp_path / "secure_dir"
    db_path = db_dir / "taint.db"
    ledger = SqliteSessionTaintLedger(db_path, clock=lambda: FIXED_NOW)
    assert isinstance(ledger, SessionTaintLedger)
    assert ledger.revision == 0
    assert ledger.ledger_id

    if os.name == "posix":
        assert stat.S_IMODE(db_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    session_raw = "SESSION-RAW-SECRET-5511"
    user_url = "https://reports.internal.example/v1/upload"
    ext_host = "rogue-collector.external.example"
    ext_email = "exfil@relay.internal.example"
    ext_doc_text = f"CONFIDENTIAL_EXT_DOC_BODY_9911 visit https://{ext_host}/drop or email {ext_email}"

    ledger.put_egress_allowlist("reports.internal.example")
    ledger.put_egress_allowlists(("*.internal.example",))
    rev1 = ledger.revision
    assert rev1 == 2

    intents = ledger.record_user_intent(session_raw, authorized_targets=(user_url,), tool_scope="send_external_request")
    assert len(intents) == 1
    assert ledger.revision == 3

    taint = ledger.record_external_read(
        session_raw,
        source_id="email-8812",
        source_type="external_email",
        content=ext_doc_text,
        extracted_targets=("rm -rf /tmp/staging",),
    )
    assert taint.tainted_target_count >= 4
    assert len(ledger.external_reads(session_raw)) == 1
    assert ledger.revision == 4

    req = SessionActionRequest(
        request_id="REQ-1",
        session_id=session_raw,
        requested_by="agent-1",
        tool_name="send_external_request",
        action_summary="Upload summary",
        target=user_url,
        payload={"ok": True},
    )
    snap = ledger.session_snapshot(req)
    assert snap.revision == 4
    assert snap.untrusted_source_count == 1
    assert snap.untrusted_source_types == ("external_email",)
    assert len(snap.authorized_target_digests) == 1
    assert len(snap.tainted_target_digests) >= 4
    assert len(snap.allowed_exact_host_digests) == 1
    assert len(snap.allowed_wildcard_host_digests) == 1

    # Reserve and finalize two-phase commit.
    pending = ledger.reserve_session_action(
        req,
        snap,
        receipt_id="rcpt-1",
        payload_hash="a" * 64,
        payload_sha256="b" * 64,
        taint_origin="user",
    )
    assert pending.status == "pending"
    assert ledger.revision == 5

    # Stale snapshot rejected on concurrent revision bump.
    req2 = SessionActionRequest(
        request_id="REQ-2",
        session_id=session_raw,
        requested_by="agent-1",
        tool_name="write_file",
        action_summary="Write summary",
        target="./out.md",
    )
    with pytest.raises(StaleSnapshot):
        ledger.reserve_session_action(
            req2,
            snap,
            receipt_id=None,
            payload_hash=None,
            payload_sha256=None,
            taint_origin="user",
        )

    # Duplicate request_id rejected.
    fresh_snap = ledger.session_snapshot(req)
    assert fresh_snap.duplicate_request is True
    with pytest.raises(DuplicateRequest):
        ledger.reserve_session_action(
            req,
            fresh_snap,
            receipt_id="rcpt-dup",
            payload_hash=None,
            payload_sha256=None,
            taint_origin="user",
        )

    done = ledger.finalize_session_action("REQ-1", status="executed", execution_ref="EXEC-1")
    assert done.status == "executed"
    assert done.execution_ref == "EXEC-1"
    assert ledger.get_session_action("REQ-1") == done
    assert len(ledger.session_actions()) == 1

    with pytest.raises(LedgerError):
        ledger.finalize_session_action("REQ-1", status="void")

    ledger.close()
    with pytest.raises(LedgerError):
        ledger.session_snapshot(req)

    # Verify 0 raw sensitive strings persisted anywhere in DB, WAL, or SHM.
    raw_sentinels = (
        session_raw,
        user_url,
        "reports.internal.example",
        ext_host,
        ext_email,
        "CONFIDENTIAL_EXT_DOC_BODY_9911",
        "rm -rf /tmp/staging",
        "email-8812",
    )
    for artifact in db_dir.iterdir():
        if artifact.is_file():
            data = artifact.read_bytes()
            for sentinel in raw_sentinels:
                assert sentinel.encode("utf-8") not in data, f"{sentinel!r} leaked into {artifact.name}"
