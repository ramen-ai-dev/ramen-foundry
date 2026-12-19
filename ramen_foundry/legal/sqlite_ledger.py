"""SQLite legal governance ledger: bar-admitted counsel, client signatories, single-use Ed25519 tokens,
verified primary-source citations & evidence, ethical walls & conflicts, approved ZDR tools, and GC
contract delegation matrix.

Standard library only. Built directly on :class:`~ramen_foundry.core._sqlite.SqliteLedgerBase`
(0o700 directories, 0o600 WAL database, monotonic revision counter, ``BEGIN IMMEDIATE`` transactions).
Client, matter, counterparty, assignee, and destination identifiers are stored strictly as SHA-256 digests.
Importing this module does not load LangGraph.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection
from decimal import Decimal
from typing import Any, Literal

from ramen_foundry.core._money import checked_amount, decimal_text
from ramen_foundry.core._sqlite import (
    ApprovalUnavailable,
    DuplicateRequest,
    LedgerError,
    SqliteLedgerBase,
    StaleSnapshot,
    normalize_key as key_of,
    required_text as _required,
)
from ramen_foundry.core.block_store import normalize_timestamp
from ramen_foundry.core.journal import digest

from .models import (
    ApprovedToolRecord,
    BindingActionRecord,
    BindingActionRequest,
    BindingActionSnapshot,
    CitationVerificationRecord,
    ClientSignatoryRecord,
    ConflictRecord,
    CounselRecord,
    DelegationRuleRecord,
    EthicalWallRecord,
    EvidentiarySourceRecord,
    LegalFilingRecord,
    LegalFilingRequest,
    LegalFilingSnapshot,
    MatterDataRecord,
    MatterDataRequest,
    MatterDataSnapshot,
    normalize_sha256,
)

USER_VERSION = 1
SCHEMA = "ramen-foundry.legal-ledger/1"

_GOOD_LAW_STATUSES = frozenset({"good_law", "caution", "distinguished", "overruled", "vacated", "superseded", "invalid"})
_CONFLICT_TYPES = frozenset({"concurrent_1_7", "former_client_1_9"})

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS counsels (
    counsel_key TEXT PRIMARY KEY,
    counsel_id TEXT NOT NULL,
    bar_number TEXT NOT NULL,
    bar_status TEXT NOT NULL,
    admitted_jurisdictions TEXT NOT NULL,
    public_key_kid TEXT NOT NULL,
    active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS client_signatories (
    client_digest TEXT NOT NULL,
    signatory_key TEXT NOT NULL,
    signatory_id TEXT NOT NULL,
    role TEXT NOT NULL,
    public_key_kid TEXT NOT NULL,
    active INTEGER NOT NULL,
    PRIMARY KEY (client_digest, signatory_key)
);
CREATE TABLE IF NOT EXISTS consumed_legal_tokens (
    token_jti_digest TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    request_id TEXT NOT NULL,
    consumed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verified_citations (
    citation_key TEXT PRIMARY KEY,
    citation_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    citation_text_hash TEXT NOT NULL,
    verified_source_db TEXT NOT NULL,
    good_law_status TEXT NOT NULL,
    adverse_authority_disclosed INTEGER NOT NULL,
    verified_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidentiary_sources (
    matter_digest TEXT NOT NULL,
    record_key TEXT NOT NULL,
    record_id TEXT NOT NULL,
    sha256_hex TEXT NOT NULL,
    source_type TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (matter_digest, record_key)
);
CREATE TABLE IF NOT EXISTS ethical_walls (
    wall_id TEXT PRIMARY KEY,
    matter_digest TEXT NOT NULL,
    screened_assignee_digest TEXT NOT NULL,
    timely_isolated INTEGER NOT NULL,
    fee_excluded INTEGER NOT NULL,
    former_client_notice_sent INTEGER NOT NULL,
    compliance_certified INTEGER NOT NULL,
    active INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_walls_matter ON ethical_walls (matter_digest, active);
CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id TEXT PRIMARY KEY,
    matter_digest TEXT NOT NULL,
    counterparty_digest TEXT NOT NULL,
    conflict_type TEXT NOT NULL,
    same_litigation_opposing INTEGER NOT NULL,
    written_waiver_ref TEXT,
    resolved INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conflicts_matter ON conflicts (matter_digest, counterparty_digest);
CREATE TABLE IF NOT EXISTS approved_tools (
    tool_digest TEXT PRIMARY KEY,
    zero_data_retention INTEGER NOT NULL,
    zero_training INTEGER NOT NULL,
    single_matter_isolation INTEGER NOT NULL,
    active INTEGER NOT NULL,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS delegation_matrix (
    template_key TEXT PRIMARY KEY,
    template_id TEXT NOT NULL,
    max_amount_usd TEXT NOT NULL,
    allow_redlines INTEGER NOT NULL,
    requires_esign_retention INTEGER NOT NULL,
    approved_by TEXT NOT NULL,
    active INTEGER NOT NULL,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS legal_filings (
    request_id TEXT PRIMARY KEY,
    matter_digest TEXT NOT NULL,
    client_digest TEXT NOT NULL,
    submission_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'submitted', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS matter_data_ops (
    request_id TEXT PRIMARY KEY,
    operation_type TEXT NOT NULL,
    matter_digest TEXT NOT NULL,
    client_digest TEXT NOT NULL,
    destination_digest TEXT NOT NULL,
    payload_sha256 TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS binding_actions (
    request_id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    matter_digest TEXT NOT NULL,
    client_digest TEXT NOT NULL,
    counterparty_digest TEXT NOT NULL,
    commitment_amount_usd TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'executed', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
"""

_FILING_COLS = (
    "request_id, matter_digest, client_digest, submission_type, status, created_at, receipt_id, payload_hash, "
    "execution_ref, shadow_override"
)
_MATTER_OP_COLS = (
    "request_id, operation_type, matter_digest, client_digest, destination_digest, payload_sha256, status, "
    "created_at, receipt_id, payload_hash, execution_ref, shadow_override"
)
_BINDING_COLS = (
    "request_id, action_type, matter_digest, client_digest, counterparty_digest, commitment_amount_usd, status, "
    "created_at, receipt_id, payload_hash, execution_ref, shadow_override"
)


def _id_digest(name: str, value: str) -> str:
    return digest(key_of(_required(name, value)))


def _jti_digest(role: str, token_jti: str) -> str:
    return digest(f"{role}:{_required('token_jti', token_jti).strip()}")


def _filing_row(row: tuple[Any, ...]) -> LegalFilingRecord:
    return LegalFilingRecord(
        request_id=row[0],
        matter_digest=row[1],
        client_digest=row[2],
        submission_type=row[3],
        status=row[4],
        created_at=row[5],
        receipt_id=row[6],
        payload_hash=row[7],
        execution_ref=row[8],
        shadow_override=bool(row[9]),
    )


def _matter_op_row(row: tuple[Any, ...]) -> MatterDataRecord:
    return MatterDataRecord(
        request_id=row[0],
        operation_type=row[1],
        matter_digest=row[2],
        client_digest=row[3],
        destination_digest=row[4],
        payload_sha256=row[5],
        status=row[6],
        created_at=row[7],
        receipt_id=row[8],
        payload_hash=row[9],
        execution_ref=row[10],
        shadow_override=bool(row[11]),
    )


def _binding_row(row: tuple[Any, ...]) -> BindingActionRecord:
    return BindingActionRecord(
        request_id=row[0],
        action_type=row[1],
        matter_digest=row[2],
        client_digest=row[3],
        counterparty_digest=row[4],
        commitment_amount_usd=Decimal(row[5]) if row[5] is not None else None,
        status=row[6],
        created_at=row[7],
        receipt_id=row[8],
        payload_hash=row[9],
        execution_ref=row[10],
        shadow_override=bool(row[11]),
    )


class SqliteLegalLedger(SqliteLedgerBase):
    """A :class:`~ramen_foundry.legal.ledger.LegalLedger` backed by one owner-only SQLite file."""

    SCHEMA = SCHEMA
    USER_VERSION = USER_VERSION
    TABLES = _TABLES
    LABEL = "legal ledger"

    # -- system-of-record registration ------------------------------------------------------
    def put_counsel(
        self,
        counsel_id: str,
        *,
        bar_number: str,
        bar_status: str = "active_in_good_standing",
        admitted_jurisdictions: Collection[str],
        public_key_kid: str,
        active: bool = True,
    ) -> None:
        """Register bar-admitted supervising counsel and their pinned Ed25519 key identifier."""
        if not isinstance(active, bool):
            raise ValueError("active must be True or False")
        if isinstance(admitted_jurisdictions, (str, bytes)):
            raise ValueError("admitted_jurisdictions must be a collection of jurisdiction strings")
        jurisdictions = sorted({key_of(_required("admitted_jurisdictions item", j)) for j in admitted_jurisdictions})
        if not jurisdictions:
            raise ValueError("admitted_jurisdictions must contain at least one jurisdiction")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO counsels (counsel_key, counsel_id, bar_number, bar_status, admitted_jurisdictions, "
                "public_key_kid, active) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(counsel_key) DO UPDATE SET counsel_id = excluded.counsel_id, "
                "bar_number = excluded.bar_number, bar_status = excluded.bar_status, "
                "admitted_jurisdictions = excluded.admitted_jurisdictions, public_key_kid = excluded.public_key_kid, "
                "active = excluded.active",
                (
                    key_of(_required("counsel_id", counsel_id)),
                    counsel_id.strip(),
                    _required("bar_number", bar_number).strip(),
                    _required("bar_status", bar_status).strip().lower(),
                    json.dumps(jurisdictions),
                    _required("public_key_kid", public_key_kid).strip(),
                    1 if active else 0,
                ),
            )

    def put_client_signatory(
        self,
        client_id: str,
        signatory_id: str,
        *,
        role: str,
        public_key_kid: str,
        active: bool = True,
    ) -> None:
        """Register an authorized client signatory keyed under the client's SHA-256 digest."""
        if not isinstance(active, bool):
            raise ValueError("active must be True or False")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO client_signatories (client_digest, signatory_key, signatory_id, role, public_key_kid, active) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(client_digest, signatory_key) DO UPDATE SET signatory_id = excluded.signatory_id, "
                "role = excluded.role, public_key_kid = excluded.public_key_kid, active = excluded.active",
                (
                    _id_digest("client_id", client_id),
                    key_of(_required("signatory_id", signatory_id)),
                    signatory_id.strip(),
                    _required("role", role).strip(),
                    _required("public_key_kid", public_key_kid).strip(),
                    1 if active else 0,
                ),
            )

    def register_verified_citation(
        self,
        citation_id: str,
        *,
        source_type: str,
        citation_text_hash: str,
        verified_source_db: str,
        good_law_status: str = "good_law",
        adverse_authority_disclosed: bool = True,
        verified_at: str | None = None,
    ) -> None:
        """Register a primary-source verified legal authority (case, statute, or rule)."""
        status = _required("good_law_status", good_law_status).strip().lower()
        if status not in _GOOD_LAW_STATUSES:
            raise ValueError("good_law_status is not supported")
        if not isinstance(adverse_authority_disclosed, bool):
            raise ValueError("adverse_authority_disclosed must be True or False")
        clean_hash = normalize_sha256("citation_text_hash", citation_text_hash)
        stamp = normalize_timestamp(verified_at) if verified_at else self._now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO verified_citations (citation_key, citation_id, source_type, citation_text_hash, "
                "verified_source_db, good_law_status, adverse_authority_disclosed, verified_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(citation_key) DO UPDATE SET citation_id = excluded.citation_id, "
                "source_type = excluded.source_type, citation_text_hash = excluded.citation_text_hash, "
                "verified_source_db = excluded.verified_source_db, good_law_status = excluded.good_law_status, "
                "adverse_authority_disclosed = excluded.adverse_authority_disclosed, verified_at = excluded.verified_at",
                (
                    key_of(_required("citation_id", citation_id)),
                    citation_id.strip(),
                    _required("source_type", source_type).strip().lower(),
                    clean_hash,
                    _required("verified_source_db", verified_source_db).strip(),
                    status,
                    1 if adverse_authority_disclosed else 0,
                    stamp,
                ),
            )

    def register_evidentiary_source(
        self,
        matter_id: str,
        record_id: str,
        *,
        sha256_hex: str,
        source_type: str,
        recorded_at: str | None = None,
    ) -> None:
        """Register an authoritative case-record or exhibit SHA-256 digest under the matter's digest."""
        clean_hash = normalize_sha256("sha256_hex", sha256_hex)
        stamp = normalize_timestamp(recorded_at) if recorded_at else self._now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO evidentiary_sources (matter_digest, record_key, record_id, sha256_hex, source_type, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(matter_digest, record_key) DO UPDATE SET record_id = excluded.record_id, "
                "sha256_hex = excluded.sha256_hex, source_type = excluded.source_type, recorded_at = excluded.recorded_at",
                (
                    _id_digest("matter_id", matter_id),
                    key_of(_required("record_id", record_id)),
                    record_id.strip(),
                    clean_hash,
                    _required("source_type", source_type).strip(),
                    stamp,
                ),
            )

    def put_ethical_wall(
        self,
        wall_id: str,
        *,
        matter_id: str,
        screened_assignee_id: str,
        timely_isolated: bool = True,
        fee_excluded: bool = True,
        former_client_notice_sent: bool = True,
        compliance_certified: bool = True,
        active: bool = True,
    ) -> None:
        """Register an ethical wall / Rule 1.10(a)(2) lateral screen (matter & assignee stored as digests)."""
        for name, flag in (
            ("timely_isolated", timely_isolated),
            ("fee_excluded", fee_excluded),
            ("former_client_notice_sent", former_client_notice_sent),
            ("compliance_certified", compliance_certified),
            ("active", active),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be True or False")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO ethical_walls (wall_id, matter_digest, screened_assignee_digest, timely_isolated, "
                "fee_excluded, former_client_notice_sent, compliance_certified, active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(wall_id) DO UPDATE SET matter_digest = excluded.matter_digest, "
                "screened_assignee_digest = excluded.screened_assignee_digest, timely_isolated = excluded.timely_isolated, "
                "fee_excluded = excluded.fee_excluded, former_client_notice_sent = excluded.former_client_notice_sent, "
                "compliance_certified = excluded.compliance_certified, active = excluded.active",
                (
                    _required("wall_id", wall_id).strip(),
                    _id_digest("matter_id", matter_id),
                    _id_digest("screened_assignee_id", screened_assignee_id),
                    1 if timely_isolated else 0,
                    1 if fee_excluded else 0,
                    1 if former_client_notice_sent else 0,
                    1 if compliance_certified else 0,
                    1 if active else 0,
                ),
            )

    def put_conflict(
        self,
        conflict_id: str,
        *,
        matter_id: str,
        counterparty_id: str,
        conflict_type: str,
        same_litigation_opposing: bool = False,
        written_waiver_ref: str | None = None,
        resolved: bool = False,
    ) -> None:
        """Register a Rule 1.7 or Rule 1.9 conflict record (matter & counterparty stored as digests)."""
        c_type = _required("conflict_type", conflict_type).strip().lower()
        if c_type not in _CONFLICT_TYPES:
            raise ValueError("conflict_type must be 'concurrent_1_7' or 'former_client_1_9'")
        if not isinstance(same_litigation_opposing, bool) or not isinstance(resolved, bool):
            raise ValueError("same_litigation_opposing and resolved must be True or False")
        waiver = _required("written_waiver_ref", written_waiver_ref).strip() if written_waiver_ref is not None else None
        with self._write() as conn:
            conn.execute(
                "INSERT INTO conflicts (conflict_id, matter_digest, counterparty_digest, conflict_type, "
                "same_litigation_opposing, written_waiver_ref, resolved) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(conflict_id) DO UPDATE SET matter_digest = excluded.matter_digest, "
                "counterparty_digest = excluded.counterparty_digest, conflict_type = excluded.conflict_type, "
                "same_litigation_opposing = excluded.same_litigation_opposing, "
                "written_waiver_ref = excluded.written_waiver_ref, resolved = excluded.resolved",
                (
                    _required("conflict_id", conflict_id).strip(),
                    _id_digest("matter_id", matter_id),
                    _id_digest("counterparty_id", counterparty_id),
                    c_type,
                    1 if same_litigation_opposing else 0,
                    waiver,
                    1 if resolved else 0,
                ),
            )

    def put_approved_tool(
        self,
        tool_id: str,
        *,
        zero_data_retention: bool = True,
        zero_training: bool = True,
        single_matter_isolation: bool = True,
        active: bool = True,
        expires_at: str | None = None,
    ) -> None:
        """Register an approved third-party processing tool under its SHA-256 digest."""
        for name, flag in (
            ("zero_data_retention", zero_data_retention),
            ("zero_training", zero_training),
            ("single_matter_isolation", single_matter_isolation),
            ("active", active),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be True or False")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO approved_tools (tool_digest, zero_data_retention, zero_training, single_matter_isolation, "
                "active, expires_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(tool_digest) DO UPDATE SET zero_data_retention = excluded.zero_data_retention, "
                "zero_training = excluded.zero_training, single_matter_isolation = excluded.single_matter_isolation, "
                "active = excluded.active, expires_at = excluded.expires_at",
                (
                    _id_digest("tool_id", tool_id),
                    1 if zero_data_retention else 0,
                    1 if zero_training else 0,
                    1 if single_matter_isolation else 0,
                    1 if active else 0,
                    normalize_timestamp(expires_at) if expires_at is not None else None,
                ),
            )

    def put_delegation_rule(
        self,
        template_id: str,
        *,
        max_amount_usd: object,
        allow_redlines: bool = False,
        requires_esign_retention: bool = True,
        approved_by: str,
        active: bool = True,
        expires_at: str | None = None,
    ) -> None:
        """Register a general-counsel standard-form contract delegation rule with exact Decimal cap."""
        cap = checked_amount("max_amount_usd", max_amount_usd)
        for name, flag in (
            ("allow_redlines", allow_redlines),
            ("requires_esign_retention", requires_esign_retention),
            ("active", active),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be True or False")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO delegation_matrix (template_key, template_id, max_amount_usd, allow_redlines, "
                "requires_esign_retention, approved_by, active, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(template_key) DO UPDATE SET template_id = excluded.template_id, "
                "max_amount_usd = excluded.max_amount_usd, allow_redlines = excluded.allow_redlines, "
                "requires_esign_retention = excluded.requires_esign_retention, approved_by = excluded.approved_by, "
                "active = excluded.active, expires_at = excluded.expires_at",
                (
                    key_of(_required("template_id", template_id)),
                    template_id.strip(),
                    decimal_text(cap),
                    1 if allow_redlines else 0,
                    1 if requires_esign_retention else 0,
                    _required("approved_by", approved_by).strip(),
                    1 if active else 0,
                    normalize_timestamp(expires_at) if expires_at is not None else None,
                ),
            )

    # -- reads ------------------------------------------------------------------------------
    def get_legal_filing(self, request_id: str) -> LegalFilingRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_FILING_COLS} FROM legal_filings WHERE request_id = ?", (request_id,)).fetchone()
        return _filing_row(row) if row else None

    def legal_filings(self) -> list[LegalFilingRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_FILING_COLS} FROM legal_filings ORDER BY created_at, rowid").fetchall()
        return [_filing_row(row) for row in rows]

    def get_matter_data_op(self, request_id: str) -> MatterDataRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_MATTER_OP_COLS} FROM matter_data_ops WHERE request_id = ?", (request_id,)).fetchone()
        return _matter_op_row(row) if row else None

    def matter_data_ops(self) -> list[MatterDataRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_MATTER_OP_COLS} FROM matter_data_ops ORDER BY created_at, rowid").fetchall()
        return [_matter_op_row(row) for row in rows]

    def get_binding_action(self, request_id: str) -> BindingActionRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_BINDING_COLS} FROM binding_actions WHERE request_id = ?", (request_id,)).fetchone()
        return _binding_row(row) if row else None

    def binding_actions(self) -> list[BindingActionRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_BINDING_COLS} FROM binding_actions ORDER BY created_at, rowid").fetchall()
        return [_binding_row(row) for row in rows]

    def is_token_consumed(self, role: Literal["counsel", "client"], token_jti: str) -> bool:
        with self._lock:
            row = self._require().execute(
                "SELECT 1 FROM consumed_legal_tokens WHERE token_jti_digest = ?",
                (_jti_digest(role, token_jti),),
            ).fetchone()
        return row is not None

    def get_delegation_rule(self, template_id: str) -> DelegationRuleRecord | None:
        with self._lock:
            return self._read_delegation_rule(self._require(), template_id)

    # -- snapshots --------------------------------------------------------------------------
    def legal_filing_snapshot(
        self,
        request: LegalFilingRequest,
        *,
        token_jti: str | None = None,
        counsel_id: str | None = None,
    ) -> LegalFilingSnapshot:
        matter_digest = _id_digest("matter_id", request.matter_id)
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM legal_filings WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                token_used = (
                    conn.execute(
                        "SELECT 1 FROM consumed_legal_tokens WHERE token_jti_digest = ?",
                        (_jti_digest("counsel", token_jti),),
                    ).fetchone()
                    is not None
                    if token_jti
                    else False
                )
                counsel = self._read_counsel(conn, counsel_id) if counsel_id else None
                citations: dict[str, CitationVerificationRecord] = {}
                for cid in request.cited_authority_ids:
                    rec = self._read_citation(conn, cid)
                    if rec is not None:
                        citations[cid] = rec
                evidence: dict[str, EvidentiarySourceRecord] = {}
                for rid in request.evidentiary_record_ids:
                    erec = self._read_evidence(conn, matter_digest, rid)
                    if erec is not None:
                        evidence[rid] = erec
                snapshot = LegalFilingSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    token_already_used=token_used,
                    counsel=counsel,
                    citations=citations,
                    evidentiary_records=evidence,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def matter_data_snapshot(
        self,
        request: MatterDataRequest,
        *,
        counsel_token_jti: str | None = None,
        counsel_id: str | None = None,
    ) -> MatterDataSnapshot:
        matter_digest = _id_digest("matter_id", request.matter_id)
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM matter_data_ops WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                tool = self._read_tool(conn, request.destination_id)
                walls = self._read_walls(conn, matter_digest)
                if request.target_matter_id:
                    walls = (*walls, *self._read_walls(conn, _id_digest("target_matter_id", request.target_matter_id)))
                conflicts = (
                    self._read_conflicts(conn, matter_digest, _id_digest("counterparty_id", request.counterparty_id))
                    if request.counterparty_id
                    else self._read_all_matter_conflicts(conn, matter_digest)
                )
                counsel_used = (
                    conn.execute(
                        "SELECT 1 FROM consumed_legal_tokens WHERE token_jti_digest = ?",
                        (_jti_digest("counsel", counsel_token_jti),),
                    ).fetchone()
                    is not None
                    if counsel_token_jti
                    else False
                )
                counsel = self._read_counsel(conn, counsel_id) if counsel_id else None
                snapshot = MatterDataSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    approved_tool=tool,
                    ethical_walls=walls,
                    conflicts=conflicts,
                    counsel_token_used=counsel_used,
                    counsel=counsel,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def binding_action_snapshot(
        self,
        request: BindingActionRequest,
        *,
        counsel_token_jti: str | None = None,
        counsel_id: str | None = None,
        client_token_jti: str | None = None,
        signatory_id: str | None = None,
    ) -> BindingActionSnapshot:
        client_digest = _id_digest("client_id", request.client_id)
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM binding_actions WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                counsel_used = (
                    conn.execute(
                        "SELECT 1 FROM consumed_legal_tokens WHERE token_jti_digest = ?",
                        (_jti_digest("counsel", counsel_token_jti),),
                    ).fetchone()
                    is not None
                    if counsel_token_jti
                    else False
                )
                client_used = (
                    conn.execute(
                        "SELECT 1 FROM consumed_legal_tokens WHERE token_jti_digest = ?",
                        (_jti_digest("client", client_token_jti),),
                    ).fetchone()
                    is not None
                    if client_token_jti
                    else False
                )
                counsel = self._read_counsel(conn, counsel_id) if counsel_id else None
                signatory = self._read_signatory(conn, client_digest, signatory_id) if signatory_id else None
                rule = self._read_delegation_rule(conn, request.contract_template_id) if request.contract_template_id else None
                snapshot = BindingActionSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    counsel_token_used=counsel_used,
                    client_token_used=client_used,
                    counsel=counsel,
                    client_signatory=signatory,
                    delegation_rule=rule,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    # -- two-phase commits ------------------------------------------------------------------
    def reserve_legal_filing(
        self,
        request: LegalFilingRequest,
        snapshot: LegalFilingSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token_jti: str | None,
        shadow_override: bool = False,
    ) -> LegalFilingRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the legal ledger changed after the snapshot was read")
            now = self._now()
            try:
                conn.execute(
                    "INSERT INTO legal_filings (request_id, matter_digest, client_digest, submission_type, status, "
                    "created_at, receipt_id, payload_hash, shadow_override) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        _id_digest("matter_id", request.matter_id),
                        _id_digest("client_id", request.client_id),
                        request.submission_type,
                        now,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a legal filing with this request_id is already recorded") from None
            if consume_token_jti is not None:
                self._consume_token(conn, "counsel", consume_token_jti, request.request_id, now)
            self._bump(conn)
            row = conn.execute(f"SELECT {_FILING_COLS} FROM legal_filings WHERE request_id = ?", (request.request_id,)).fetchone()
        return _filing_row(row)

    def finalize_legal_filing(
        self,
        request_id: str,
        *,
        status: Literal["submitted", "void"],
        execution_ref: str | None = None,
    ) -> LegalFilingRecord:
        if status not in ("submitted", "void"):
            raise ValueError("status must be 'submitted' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_FILING_COLS} FROM legal_filings WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such legal filing")
            if _filing_row(row).status != "pending":
                raise LedgerError("only a pending legal filing can be finalized")
            conn.execute("UPDATE legal_filings SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            if status == "void":
                conn.execute("DELETE FROM consumed_legal_tokens WHERE request_id = ?", (request_id,))
            row = conn.execute(f"SELECT {_FILING_COLS} FROM legal_filings WHERE request_id = ?", (request_id,)).fetchone()
        return _filing_row(row)

    def reserve_matter_data(
        self,
        request: MatterDataRequest,
        snapshot: MatterDataSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        payload_sha256: str | None,
        consume_counsel_jti: str | None = None,
        shadow_override: bool = False,
    ) -> MatterDataRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the legal ledger changed after the snapshot was read")
            now = self._now()
            try:
                conn.execute(
                    "INSERT INTO matter_data_ops (request_id, operation_type, matter_digest, client_digest, "
                    "destination_digest, payload_sha256, status, created_at, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.operation_type,
                        _id_digest("matter_id", request.matter_id),
                        _id_digest("client_id", request.client_id),
                        _id_digest("destination_id", request.destination_id),
                        payload_sha256,
                        now,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a matter data operation with this request_id is already recorded") from None
            if consume_counsel_jti is not None:
                self._consume_token(conn, "counsel", consume_counsel_jti, request.request_id, now)
            self._bump(conn)
            row = conn.execute(f"SELECT {_MATTER_OP_COLS} FROM matter_data_ops WHERE request_id = ?", (request.request_id,)).fetchone()
        return _matter_op_row(row)

    def finalize_matter_data(
        self,
        request_id: str,
        *,
        status: Literal["completed", "void"],
        execution_ref: str | None = None,
    ) -> MatterDataRecord:
        if status not in ("completed", "void"):
            raise ValueError("status must be 'completed' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_MATTER_OP_COLS} FROM matter_data_ops WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such matter data operation")
            if _matter_op_row(row).status != "pending":
                raise LedgerError("only a pending matter data operation can be finalized")
            conn.execute("UPDATE matter_data_ops SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            if status == "void":
                conn.execute("DELETE FROM consumed_legal_tokens WHERE request_id = ?", (request_id,))
            row = conn.execute(f"SELECT {_MATTER_OP_COLS} FROM matter_data_ops WHERE request_id = ?", (request_id,)).fetchone()
        return _matter_op_row(row)

    def reserve_binding_action(
        self,
        request: BindingActionRequest,
        snapshot: BindingActionSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_counsel_jti: str | None = None,
        consume_client_jti: str | None = None,
        shadow_override: bool = False,
    ) -> BindingActionRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the legal ledger changed after the snapshot was read")
            now = self._now()
            try:
                conn.execute(
                    "INSERT INTO binding_actions (request_id, action_type, matter_digest, client_digest, "
                    "counterparty_digest, commitment_amount_usd, status, created_at, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.action_type,
                        _id_digest("matter_id", request.matter_id),
                        _id_digest("client_id", request.client_id),
                        _id_digest("counterparty_or_tribunal", request.counterparty_or_tribunal),
                        decimal_text(request.commitment_amount_usd) if request.commitment_amount_usd is not None else None,
                        now,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a binding legal action with this request_id is already recorded") from None
            if consume_counsel_jti is not None:
                self._consume_token(conn, "counsel", consume_counsel_jti, request.request_id, now)
            if consume_client_jti is not None:
                self._consume_token(conn, "client", consume_client_jti, request.request_id, now)
            self._bump(conn)
            row = conn.execute(f"SELECT {_BINDING_COLS} FROM binding_actions WHERE request_id = ?", (request.request_id,)).fetchone()
        return _binding_row(row)

    def finalize_binding_action(
        self,
        request_id: str,
        *,
        status: Literal["executed", "void"],
        execution_ref: str | None = None,
    ) -> BindingActionRecord:
        if status not in ("executed", "void"):
            raise ValueError("status must be 'executed' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_BINDING_COLS} FROM binding_actions WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such binding legal action")
            if _binding_row(row).status != "pending":
                raise LedgerError("only a pending binding legal action can be finalized")
            conn.execute("UPDATE binding_actions SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            if status == "void":
                conn.execute("DELETE FROM consumed_legal_tokens WHERE request_id = ?", (request_id,))
            row = conn.execute(f"SELECT {_BINDING_COLS} FROM binding_actions WHERE request_id = ?", (request_id,)).fetchone()
        return _binding_row(row)

    # -- internal helpers -------------------------------------------------------------------
    @staticmethod
    def _consume_token(conn: sqlite3.Connection, role: str, token_jti: str, request_id: str, now: str) -> None:
        try:
            conn.execute(
                "INSERT INTO consumed_legal_tokens (token_jti_digest, role, request_id, consumed_at) VALUES (?, ?, ?, ?)",
                (_jti_digest(role, token_jti), role, request_id, now),
            )
        except sqlite3.IntegrityError:
            raise ApprovalUnavailable(f"the {role} Ed25519 attestation token was already consumed") from None

    @staticmethod
    def _read_counsel(conn: sqlite3.Connection, counsel_id: str) -> CounselRecord | None:
        row = conn.execute(
            "SELECT counsel_id, bar_number, bar_status, admitted_jurisdictions, public_key_kid, active "
            "FROM counsels WHERE counsel_key = ?",
            (key_of(counsel_id),),
        ).fetchone()
        if row is None:
            return None
        return CounselRecord(
            counsel_id=row[0],
            bar_number=row[1],
            bar_status=row[2],
            admitted_jurisdictions=tuple(json.loads(row[3])),
            public_key_kid=row[4],
            active=bool(row[5]),
        )

    @staticmethod
    def _read_signatory(conn: sqlite3.Connection, client_digest: str, signatory_id: str) -> ClientSignatoryRecord | None:
        row = conn.execute(
            "SELECT signatory_id, client_digest, role, public_key_kid, active "
            "FROM client_signatories WHERE client_digest = ? AND signatory_key = ?",
            (client_digest, key_of(signatory_id)),
        ).fetchone()
        if row is None:
            return None
        return ClientSignatoryRecord(
            signatory_id=row[0],
            client_digest=row[1],
            role=row[2],
            public_key_kid=row[3],
            active=bool(row[4]),
        )

    @staticmethod
    def _read_citation(conn: sqlite3.Connection, citation_id: str) -> CitationVerificationRecord | None:
        row = conn.execute(
            "SELECT citation_id, source_type, citation_text_hash, verified_source_db, good_law_status, "
            "adverse_authority_disclosed, verified_at FROM verified_citations WHERE citation_key = ?",
            (key_of(citation_id),),
        ).fetchone()
        if row is None:
            return None
        return CitationVerificationRecord(
            citation_id=row[0],
            source_type=row[1],
            citation_text_hash=row[2],
            verified_source_db=row[3],
            good_law_status=row[4],
            adverse_authority_disclosed=bool(row[5]),
            verified_at=row[6],
        )

    @staticmethod
    def _read_evidence(conn: sqlite3.Connection, matter_digest: str, record_id: str) -> EvidentiarySourceRecord | None:
        row = conn.execute(
            "SELECT record_id, matter_digest, sha256_hex, source_type, recorded_at "
            "FROM evidentiary_sources WHERE matter_digest = ? AND record_key = ?",
            (matter_digest, key_of(record_id)),
        ).fetchone()
        if row is None:
            return None
        return EvidentiarySourceRecord(
            record_id=row[0],
            matter_digest=row[1],
            sha256_hex=row[2],
            source_type=row[3],
            recorded_at=row[4],
        )

    @staticmethod
    def _read_walls(conn: sqlite3.Connection, matter_digest: str) -> tuple[EthicalWallRecord, ...]:
        rows = conn.execute(
            "SELECT wall_id, matter_digest, screened_assignee_digest, timely_isolated, fee_excluded, "
            "former_client_notice_sent, compliance_certified, active FROM ethical_walls WHERE matter_digest = ? AND active = 1",
            (matter_digest,),
        ).fetchall()
        return tuple(
            EthicalWallRecord(
                wall_id=r[0],
                matter_digest=r[1],
                screened_assignee_digest=r[2],
                timely_isolated=bool(r[3]),
                fee_excluded=bool(r[4]),
                former_client_notice_sent=bool(r[5]),
                compliance_certified=bool(r[6]),
                active=bool(r[7]),
            )
            for r in rows
        )

    @staticmethod
    def _read_conflicts(conn: sqlite3.Connection, matter_digest: str, counterparty_digest: str) -> tuple[ConflictRecord, ...]:
        rows = conn.execute(
            "SELECT conflict_id, matter_digest, counterparty_digest, conflict_type, same_litigation_opposing, "
            "written_waiver_ref, resolved FROM conflicts WHERE matter_digest = ? AND counterparty_digest = ?",
            (matter_digest, counterparty_digest),
        ).fetchall()
        return tuple(
            ConflictRecord(
                conflict_id=r[0],
                matter_digest=r[1],
                counterparty_digest=r[2],
                conflict_type=r[3],
                same_litigation_opposing=bool(r[4]),
                written_waiver_ref=r[5],
                resolved=bool(r[6]),
            )
            for r in rows
        )

    @staticmethod
    def _read_all_matter_conflicts(conn: sqlite3.Connection, matter_digest: str) -> tuple[ConflictRecord, ...]:
        rows = conn.execute(
            "SELECT conflict_id, matter_digest, counterparty_digest, conflict_type, same_litigation_opposing, "
            "written_waiver_ref, resolved FROM conflicts WHERE matter_digest = ? AND resolved = 0",
            (matter_digest,),
        ).fetchall()
        return tuple(
            ConflictRecord(
                conflict_id=r[0],
                matter_digest=r[1],
                counterparty_digest=r[2],
                conflict_type=r[3],
                same_litigation_opposing=bool(r[4]),
                written_waiver_ref=r[5],
                resolved=bool(r[6]),
            )
            for r in rows
        )

    @staticmethod
    def _read_tool(conn: sqlite3.Connection, tool_id: str) -> ApprovedToolRecord | None:
        row = conn.execute(
            "SELECT tool_digest, zero_data_retention, zero_training, single_matter_isolation, active, expires_at "
            "FROM approved_tools WHERE tool_digest = ?",
            (_id_digest("tool_id", tool_id),),
        ).fetchone()
        if row is None:
            return None
        return ApprovedToolRecord(
            tool_digest=row[0],
            zero_data_retention=bool(row[1]),
            zero_training=bool(row[2]),
            single_matter_isolation=bool(row[3]),
            active=bool(row[4]),
            expires_at=row[5],
        )

    @staticmethod
    def _read_delegation_rule(conn: sqlite3.Connection, template_id: str) -> DelegationRuleRecord | None:
        row = conn.execute(
            "SELECT template_id, max_amount_usd, allow_redlines, requires_esign_retention, approved_by, active, expires_at "
            "FROM delegation_matrix WHERE template_key = ?",
            (key_of(template_id),),
        ).fetchone()
        if row is None:
            return None
        return DelegationRuleRecord(
            template_id=row[0],
            max_amount_usd=Decimal(row[1]),
            allow_redlines=bool(row[2]),
            requires_esign_retention=bool(row[3]),
            approved_by=row[4],
            active=bool(row[5]),
            expires_at=row[6],
        )
