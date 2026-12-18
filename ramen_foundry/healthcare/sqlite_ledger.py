"""SQLite healthcare governance ledger: clinician registry, single-use attestation tokens, BAA allowlist,
allocation model registry, and clinical-source artifact SHA-256 registry.

Standard library only. Built on :class:`~ramen_foundry.core._sqlite.SqliteLedgerBase` (0o700 directories,
0o600 WAL database, monotonic revision counter, ``BEGIN IMMEDIATE`` write transactions). Subject and
recipient identifiers are stored strictly as SHA-256 digests; zero raw PHI is written to SQLite.
Importing this module does not load LangGraph.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection
from typing import Any, Literal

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
    AllocationModelRecord,
    AllocationRecord,
    AllocationRequest,
    AllocationSnapshot,
    BaaRecipientRecord,
    ClinicalSourceArtifactRecord,
    ClinicianRecord,
    DataExchangeRecord,
    DataExchangeRequest,
    DataExchangeSnapshot,
    PriorAuthRecord,
    PriorAuthRequest,
    PriorAuthSnapshot,
    normalize_sha256,
)

USER_VERSION = 1
SCHEMA = "ramen-foundry.healthcare-ledger/1"

_RECIPIENT_TYPES = frozenset(
    {"covered_entity", "business_associate", "treatment_provider", "research_partner", "individual", "external"}
)
_AGREEMENT_STATUSES = frozenset({"active", "none", "expired", "revoked"})
_SCREENING_STATUSES = frozenset({"passed", "failed", "pending", "unscreened"})
_AUDIT_STATUSES = frozenset({"current", "expired", "missing"})

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clinicians (
    clinician_key TEXT PRIMARY KEY,
    clinician_id TEXT NOT NULL,
    license_id TEXT NOT NULL,
    license_status TEXT NOT NULL,
    scope_of_practice TEXT NOT NULL,
    public_key_kid TEXT NOT NULL,
    active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS consumed_attestation_tokens (
    token_jti_digest TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    consumed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS baa_recipients (
    recipient_digest TEXT PRIMARY KEY,
    recipient_type TEXT NOT NULL,
    baa_status TEXT NOT NULL,
    dua_status TEXT NOT NULL,
    treatment_provider INTEGER NOT NULL,
    allowed_purposes TEXT NOT NULL,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS clinical_source_artifacts (
    artifact_key TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL,
    sha256_hex TEXT NOT NULL,
    source_system TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS allocation_models (
    model_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    proxy_screening_status TEXT NOT NULL,
    disparity_audit_status TEXT NOT NULL,
    disparity_audit_expires_at TEXT,
    active_disparity_alert INTEGER NOT NULL,
    allowed_clinical_attributes TEXT NOT NULL,
    registered_by TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prior_auths (
    request_id TEXT PRIMARY KEY,
    subject_digest TEXT NOT NULL,
    determination TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'submitted', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS allocations (
    request_id TEXT PRIMARY KEY,
    workflow_type TEXT NOT NULL,
    model_id TEXT NOT NULL,
    subject_digest TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'allocated', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS data_exchanges (
    request_id TEXT PRIMARY KEY,
    operation_type TEXT NOT NULL,
    recipient_digest TEXT NOT NULL,
    subject_digest TEXT,
    payload_sha256 TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
"""

_PRIOR_AUTH_COLS = (
    "request_id, subject_digest, determination, status, created_at, receipt_id, payload_hash, execution_ref, shadow_override"
)
_ALLOCATION_COLS = (
    "request_id, workflow_type, model_id, subject_digest, status, created_at, receipt_id, payload_hash, execution_ref, shadow_override"
)
_EXCHANGE_COLS = (
    "request_id, operation_type, recipient_digest, subject_digest, payload_sha256, status, created_at, receipt_id, payload_hash, "
    "execution_ref, shadow_override"
)


def _recipient_digest(recipient_id: str) -> str:
    return digest(key_of(_required("recipient_id", recipient_id)))


def _subject_digest(subject_id: str) -> str:
    return digest(_required("subject_id", subject_id).strip())


def _jti_digest(token_jti: str) -> str:
    return digest(_required("token_jti", token_jti).strip())


def _prior_auth_row(row: tuple[Any, ...]) -> PriorAuthRecord:
    return PriorAuthRecord(
        request_id=row[0],
        subject_digest=row[1],
        determination=row[2],
        status=row[3],
        created_at=row[4],
        receipt_id=row[5],
        payload_hash=row[6],
        execution_ref=row[7],
        shadow_override=bool(row[8]),
    )


def _allocation_row(row: tuple[Any, ...]) -> AllocationRecord:
    return AllocationRecord(
        request_id=row[0],
        workflow_type=row[1],
        model_id=row[2],
        subject_digest=row[3],
        status=row[4],
        created_at=row[5],
        receipt_id=row[6],
        payload_hash=row[7],
        execution_ref=row[8],
        shadow_override=bool(row[9]),
    )


def _exchange_row(row: tuple[Any, ...]) -> DataExchangeRecord:
    return DataExchangeRecord(
        request_id=row[0],
        operation_type=row[1],
        recipient_digest=row[2],
        subject_digest=row[3],
        payload_sha256=row[4],
        status=row[5],
        created_at=row[6],
        receipt_id=row[7],
        payload_hash=row[8],
        execution_ref=row[9],
        shadow_override=bool(row[10]),
    )


class SqliteHealthcareLedger(SqliteLedgerBase):
    """A :class:`~ramen_foundry.healthcare.ledger.HealthcareLedger` backed by one owner-only SQLite file."""

    SCHEMA = SCHEMA
    USER_VERSION = USER_VERSION
    TABLES = _TABLES
    LABEL = "healthcare ledger"

    # -- system-of-record registration ------------------------------------------------------
    def put_clinician(
        self,
        clinician_id: str,
        *,
        license_id: str,
        license_status: str = "active_unrestricted",
        scope_of_practice: str,
        public_key_kid: str,
        active: bool = True,
    ) -> None:
        """Register or update a licensed clinician and their pinned Ed25519 key identifier."""
        if not isinstance(active, bool):
            raise ValueError("active must be True or False")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO clinicians (clinician_key, clinician_id, license_id, license_status, scope_of_practice, "
                "public_key_kid, active) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(clinician_key) DO UPDATE SET clinician_id = excluded.clinician_id, "
                "license_id = excluded.license_id, license_status = excluded.license_status, "
                "scope_of_practice = excluded.scope_of_practice, public_key_kid = excluded.public_key_kid, "
                "active = excluded.active",
                (
                    key_of(_required("clinician_id", clinician_id)),
                    clinician_id.strip(),
                    _required("license_id", license_id).strip(),
                    _required("license_status", license_status).strip().lower(),
                    _required("scope_of_practice", scope_of_practice).strip(),
                    _required("public_key_kid", public_key_kid).strip(),
                    1 if active else 0,
                ),
            )

    def put_baa_recipient(
        self,
        recipient_id: str,
        *,
        recipient_type: str,
        baa_status: str = "none",
        dua_status: str = "none",
        treatment_provider: bool = False,
        allowed_purposes: Collection[str] = (),
        expires_at: str | None = None,
    ) -> None:
        """Register an allowlisted recipient under its SHA-256 digest (raw recipient ID is never stored)."""
        r_type = _required("recipient_type", recipient_type).strip().lower()
        if r_type not in _RECIPIENT_TYPES:
            raise ValueError("recipient_type is not supported")
        b_status = _required("baa_status", baa_status).strip().lower()
        d_status = _required("dua_status", dua_status).strip().lower()
        if b_status not in _AGREEMENT_STATUSES or d_status not in _AGREEMENT_STATUSES:
            raise ValueError("baa_status and dua_status must be 'active', 'none', 'expired', or 'revoked'")
        if not isinstance(treatment_provider, bool):
            raise ValueError("treatment_provider must be True or False")
        if isinstance(allowed_purposes, (str, bytes)):
            raise ValueError("allowed_purposes must be a collection of strings, not one string")
        purposes = sorted({key_of(_required("allowed_purposes item", p)) for p in allowed_purposes})
        with self._write() as conn:
            conn.execute(
                "INSERT INTO baa_recipients (recipient_digest, recipient_type, baa_status, dua_status, "
                "treatment_provider, allowed_purposes, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(recipient_digest) DO UPDATE SET recipient_type = excluded.recipient_type, "
                "baa_status = excluded.baa_status, dua_status = excluded.dua_status, "
                "treatment_provider = excluded.treatment_provider, allowed_purposes = excluded.allowed_purposes, "
                "expires_at = excluded.expires_at",
                (
                    _recipient_digest(recipient_id),
                    r_type,
                    b_status,
                    d_status,
                    1 if treatment_provider else 0,
                    json.dumps(purposes),
                    normalize_timestamp(expires_at) if expires_at is not None else None,
                ),
            )

    def register_clinical_source_artifact(
        self,
        artifact_id: str,
        *,
        sha256_hex: str,
        source_system: str,
        artifact_type: str,
        recorded_at: str | None = None,
    ) -> None:
        """Register an authoritative clinical-source artifact SHA-256 digest (never raw chart text)."""
        clean_hash = normalize_sha256("sha256_hex", sha256_hex)
        stamp = normalize_timestamp(recorded_at) if recorded_at else self._now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO clinical_source_artifacts (artifact_key, artifact_id, sha256_hex, source_system, "
                "artifact_type, recorded_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(artifact_key) DO UPDATE SET artifact_id = excluded.artifact_id, "
                "sha256_hex = excluded.sha256_hex, source_system = excluded.source_system, "
                "artifact_type = excluded.artifact_type, recorded_at = excluded.recorded_at",
                (
                    key_of(_required("artifact_id", artifact_id)),
                    artifact_id.strip(),
                    clean_hash,
                    _required("source_system", source_system).strip(),
                    _required("artifact_type", artifact_type).strip(),
                    stamp,
                ),
            )

    def put_allocation_model(
        self,
        model_id: str,
        *,
        proxy_screening_status: str = "passed",
        disparity_audit_status: str = "current",
        disparity_audit_expires_at: str | None = None,
        active_disparity_alert: bool = False,
        allowed_clinical_attributes: Collection[str] = (),
        registered_by: str,
    ) -> None:
        """Register a clinical-operations allocation model and its governance attestation."""
        screening = _required("proxy_screening_status", proxy_screening_status).strip().lower()
        audit = _required("disparity_audit_status", disparity_audit_status).strip().lower()
        if screening not in _SCREENING_STATUSES:
            raise ValueError("proxy_screening_status is not supported")
        if audit not in _AUDIT_STATUSES:
            raise ValueError("disparity_audit_status is not supported")
        if not isinstance(active_disparity_alert, bool):
            raise ValueError("active_disparity_alert must be True or False")
        if isinstance(allowed_clinical_attributes, (str, bytes)):
            raise ValueError("allowed_clinical_attributes must be a collection of strings")
        attrs = sorted({_required("allowed_clinical_attributes item", item).strip() for item in allowed_clinical_attributes})
        with self._write() as conn:
            conn.execute(
                "INSERT INTO allocation_models (model_key, model_id, proxy_screening_status, disparity_audit_status, "
                "disparity_audit_expires_at, active_disparity_alert, allowed_clinical_attributes, registered_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(model_key) DO UPDATE SET model_id = excluded.model_id, "
                "proxy_screening_status = excluded.proxy_screening_status, "
                "disparity_audit_status = excluded.disparity_audit_status, "
                "disparity_audit_expires_at = excluded.disparity_audit_expires_at, "
                "active_disparity_alert = excluded.active_disparity_alert, "
                "allowed_clinical_attributes = excluded.allowed_clinical_attributes, "
                "registered_by = excluded.registered_by",
                (
                    key_of(_required("model_id", model_id)),
                    model_id.strip(),
                    screening,
                    audit,
                    normalize_timestamp(disparity_audit_expires_at) if disparity_audit_expires_at is not None else None,
                    1 if active_disparity_alert else 0,
                    json.dumps(attrs),
                    _required("registered_by", registered_by).strip(),
                ),
            )

    # -- reads ------------------------------------------------------------------------------
    def get_prior_auth(self, request_id: str) -> PriorAuthRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_PRIOR_AUTH_COLS} FROM prior_auths WHERE request_id = ?", (request_id,)).fetchone()
        return _prior_auth_row(row) if row else None

    def prior_auths(self) -> list[PriorAuthRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_PRIOR_AUTH_COLS} FROM prior_auths ORDER BY created_at, rowid").fetchall()
        return [_prior_auth_row(row) for row in rows]

    def get_allocation(self, request_id: str) -> AllocationRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_ALLOCATION_COLS} FROM allocations WHERE request_id = ?", (request_id,)).fetchone()
        return _allocation_row(row) if row else None

    def allocations(self) -> list[AllocationRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_ALLOCATION_COLS} FROM allocations ORDER BY created_at, rowid").fetchall()
        return [_allocation_row(row) for row in rows]

    def get_data_exchange(self, request_id: str) -> DataExchangeRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_EXCHANGE_COLS} FROM data_exchanges WHERE request_id = ?", (request_id,)).fetchone()
        return _exchange_row(row) if row else None

    def data_exchanges(self) -> list[DataExchangeRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_EXCHANGE_COLS} FROM data_exchanges ORDER BY created_at, rowid").fetchall()
        return [_exchange_row(row) for row in rows]

    def is_token_consumed(self, token_jti: str) -> bool:
        with self._lock:
            row = self._require().execute(
                "SELECT 1 FROM consumed_attestation_tokens WHERE token_jti_digest = ?",
                (_jti_digest(token_jti),),
            ).fetchone()
        return row is not None

    def get_baa_recipient(self, recipient_id: str) -> BaaRecipientRecord | None:
        with self._lock:
            return self._read_recipient(self._require(), recipient_id)

    def get_source_artifact(self, artifact_id: str) -> ClinicalSourceArtifactRecord | None:
        with self._lock:
            return self._read_artifact(self._require(), artifact_id)

    def get_allocation_model(self, model_id: str) -> AllocationModelRecord | None:
        with self._lock:
            return self._read_model(self._require(), model_id)

    # -- snapshots --------------------------------------------------------------------------
    def prior_auth_snapshot(
        self,
        request: PriorAuthRequest,
        *,
        token_jti: str | None = None,
        clinician_id: str | None = None,
    ) -> PriorAuthSnapshot:
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM prior_auths WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                token_used = (
                    conn.execute(
                        "SELECT 1 FROM consumed_attestation_tokens WHERE token_jti_digest = ?",
                        (_jti_digest(token_jti),),
                    ).fetchone()
                    is not None
                    if token_jti
                    else False
                )
                clinician = self._read_clinician(conn, clinician_id) if clinician_id else None
                snapshot = PriorAuthSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    token_already_used=token_used,
                    clinician=clinician,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def allocation_snapshot(self, request: AllocationRequest) -> AllocationSnapshot:
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM allocations WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                model = self._read_model(conn, request.model_id)
                snapshot = AllocationSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    model=model,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def data_exchange_snapshot(self, request: DataExchangeRequest) -> DataExchangeSnapshot:
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = conn.execute("SELECT 1 FROM data_exchanges WHERE request_id = ?", (request.request_id,)).fetchone() is not None
                recipient = self._read_recipient(conn, request.recipient_id)
                artifacts: dict[str, ClinicalSourceArtifactRecord] = {}
                for artifact_id in request.source_artifact_ids:
                    record = self._read_artifact(conn, artifact_id)
                    if record is not None:
                        artifacts[artifact_id] = record
                snapshot = DataExchangeSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    recipient=recipient,
                    source_artifacts=artifacts,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    # -- two-phase commit: prior auth -------------------------------------------------------
    def reserve_prior_auth(
        self,
        request: PriorAuthRequest,
        snapshot: PriorAuthSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token_jti: str | None,
        shadow_override: bool = False,
    ) -> PriorAuthRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the healthcare ledger changed after the snapshot was read")
            now = self._now()
            try:
                conn.execute(
                    "INSERT INTO prior_auths (request_id, subject_digest, determination, status, created_at, "
                    "receipt_id, payload_hash, shadow_override) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        _subject_digest(request.subject_id),
                        request.determination,
                        now,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a prior-authorization determination with this request_id is already recorded") from None
            if consume_token_jti is not None:
                try:
                    conn.execute(
                        "INSERT INTO consumed_attestation_tokens (token_jti_digest, request_id, consumed_at) VALUES (?, ?, ?)",
                        (_jti_digest(consume_token_jti), request.request_id, now),
                    )
                except sqlite3.IntegrityError:
                    raise ApprovalUnavailable("the clinician attestation token was already consumed") from None
            self._bump(conn)
            row = conn.execute(f"SELECT {_PRIOR_AUTH_COLS} FROM prior_auths WHERE request_id = ?", (request.request_id,)).fetchone()
        return _prior_auth_row(row)

    def finalize_prior_auth(
        self,
        request_id: str,
        *,
        status: Literal["submitted", "void"],
        execution_ref: str | None = None,
    ) -> PriorAuthRecord:
        if status not in ("submitted", "void"):
            raise ValueError("status must be 'submitted' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_PRIOR_AUTH_COLS} FROM prior_auths WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such prior-authorization determination")
            current = _prior_auth_row(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending determination can be finalized; this one is {current.status}")
            conn.execute("UPDATE prior_auths SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            if status == "void":
                conn.execute("DELETE FROM consumed_attestation_tokens WHERE request_id = ?", (request_id,))
            row = conn.execute(f"SELECT {_PRIOR_AUTH_COLS} FROM prior_auths WHERE request_id = ?", (request_id,)).fetchone()
        return _prior_auth_row(row)

    # -- two-phase commit: allocations ------------------------------------------------------
    def reserve_allocation(
        self,
        request: AllocationRequest,
        snapshot: AllocationSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        shadow_override: bool = False,
    ) -> AllocationRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the healthcare ledger changed after the snapshot was read")
            try:
                conn.execute(
                    "INSERT INTO allocations (request_id, workflow_type, model_id, subject_digest, status, created_at, "
                    "receipt_id, payload_hash, shadow_override) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.workflow_type,
                        request.model_id,
                        _subject_digest(request.subject_id) if request.subject_id else None,
                        self._now(),
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("an allocation with this request_id is already recorded") from None
            self._bump(conn)
            row = conn.execute(f"SELECT {_ALLOCATION_COLS} FROM allocations WHERE request_id = ?", (request.request_id,)).fetchone()
        return _allocation_row(row)

    def finalize_allocation(
        self,
        request_id: str,
        *,
        status: Literal["allocated", "void"],
        execution_ref: str | None = None,
    ) -> AllocationRecord:
        if status not in ("allocated", "void"):
            raise ValueError("status must be 'allocated' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_ALLOCATION_COLS} FROM allocations WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such allocation")
            current = _allocation_row(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending allocation can be finalized; this one is {current.status}")
            conn.execute("UPDATE allocations SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            row = conn.execute(f"SELECT {_ALLOCATION_COLS} FROM allocations WHERE request_id = ?", (request_id,)).fetchone()
        return _allocation_row(row)

    # -- two-phase commit: data exchanges ---------------------------------------------------
    def reserve_data_exchange(
        self,
        request: DataExchangeRequest,
        snapshot: DataExchangeSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        payload_sha256: str | None,
        shadow_override: bool = False,
    ) -> DataExchangeRecord:
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the healthcare ledger changed after the snapshot was read")
            try:
                conn.execute(
                    "INSERT INTO data_exchanges (request_id, operation_type, recipient_digest, subject_digest, "
                    "payload_sha256, status, created_at, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.operation_type,
                        _recipient_digest(request.recipient_id),
                        _subject_digest(request.subject_id) if request.subject_id else None,
                        payload_sha256,
                        self._now(),
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a data exchange with this request_id is already recorded") from None
            self._bump(conn)
            row = conn.execute(f"SELECT {_EXCHANGE_COLS} FROM data_exchanges WHERE request_id = ?", (request.request_id,)).fetchone()
        return _exchange_row(row)

    def finalize_data_exchange(
        self,
        request_id: str,
        *,
        status: Literal["completed", "void"],
        execution_ref: str | None = None,
    ) -> DataExchangeRecord:
        if status not in ("completed", "void"):
            raise ValueError("status must be 'completed' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_EXCHANGE_COLS} FROM data_exchanges WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such data exchange")
            current = _exchange_row(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending data exchange can be finalized; this one is {current.status}")
            conn.execute(
                "UPDATE data_exchanges SET status = ?, execution_ref = ? WHERE request_id = ?",
                (status, execution_ref, request_id),
            )
            row = conn.execute(f"SELECT {_EXCHANGE_COLS} FROM data_exchanges WHERE request_id = ?", (request_id,)).fetchone()
        return _exchange_row(row)

    # -- internal readers -------------------------------------------------------------------
    @staticmethod
    def _read_clinician(conn: sqlite3.Connection, clinician_id: str) -> ClinicianRecord | None:
        row = conn.execute(
            "SELECT clinician_id, license_id, license_status, scope_of_practice, public_key_kid, active "
            "FROM clinicians WHERE clinician_key = ?",
            (key_of(clinician_id),),
        ).fetchone()
        if row is None:
            return None
        return ClinicianRecord(
            clinician_id=row[0],
            license_id=row[1],
            license_status=row[2],
            scope_of_practice=row[3],
            public_key_kid=row[4],
            active=bool(row[5]),
        )

    @staticmethod
    def _read_recipient(conn: sqlite3.Connection, recipient_id: str) -> BaaRecipientRecord | None:
        row = conn.execute(
            "SELECT recipient_digest, recipient_type, baa_status, dua_status, treatment_provider, allowed_purposes, expires_at "
            "FROM baa_recipients WHERE recipient_digest = ?",
            (_recipient_digest(recipient_id),),
        ).fetchone()
        if row is None:
            return None
        return BaaRecipientRecord(
            recipient_digest=row[0],
            recipient_type=row[1],
            baa_status=row[2],
            dua_status=row[3],
            treatment_provider=bool(row[4]),
            allowed_purposes=tuple(json.loads(row[5])),
            expires_at=row[6],
        )

    @staticmethod
    def _read_artifact(conn: sqlite3.Connection, artifact_id: str) -> ClinicalSourceArtifactRecord | None:
        row = conn.execute(
            "SELECT artifact_id, sha256_hex, source_system, artifact_type, recorded_at "
            "FROM clinical_source_artifacts WHERE artifact_key = ?",
            (key_of(artifact_id),),
        ).fetchone()
        if row is None:
            return None
        return ClinicalSourceArtifactRecord(
            artifact_id=row[0],
            sha256_hex=row[1],
            source_system=row[2],
            artifact_type=row[3],
            recorded_at=row[4],
        )

    @staticmethod
    def _read_model(conn: sqlite3.Connection, model_id: str) -> AllocationModelRecord | None:
        row = conn.execute(
            "SELECT model_id, proxy_screening_status, disparity_audit_status, disparity_audit_expires_at, "
            "active_disparity_alert, allowed_clinical_attributes, registered_by "
            "FROM allocation_models WHERE model_key = ?",
            (key_of(model_id),),
        ).fetchone()
        if row is None:
            return None
        return AllocationModelRecord(
            model_id=row[0],
            proxy_screening_status=row[1],
            disparity_audit_status=row[2],
            disparity_audit_expires_at=row[3],
            active_disparity_alert=bool(row[4]),
            allowed_clinical_attributes=tuple(json.loads(row[5])),
            registered_by=row[6],
        )
