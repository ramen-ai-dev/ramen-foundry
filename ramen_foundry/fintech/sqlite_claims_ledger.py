"""SQLite claims ledger: caller-seeded policy state and claim history, exact decimal arithmetic.

Standard library only. It shares its file handling, WAL mode, write transactions and revision counter with
the spend ledger through :class:`~._sqlite.SqliteLedgerBase`: a ``0o600`` database, ``0o700`` directories,
decimal text summed in Python ``Decimal`` (SQL ``SUM`` would turn it into a float), and a revision that every
write bumps so a gate can tell that the facts behind a decision changed before it settled.

``drawn_usd`` and ``remaining_aggregate_usd`` are derived from the claims table on every snapshot; nothing the
requesting agent reports is stored or trusted. Importing this module does not load LangGraph.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal

from ramen_foundry.core.block_store import normalize_timestamp

from ._money import decimal_text, to_decimal
from ._sqlite import SqliteLedgerBase, required_text as _required
from .claims_models import (
    CLAIM_COUNTED_STATUSES,
    ClaimAdjudicationRequest,
    ClaimRecord,
    ClaimsSnapshot,
    EndorsementRecord,
    InspectionRecord,
    PolicyRecord,
    UnitBlockRecord,
    clean_facts,
    iso_date,
    key_of,
)
from .ledger import ApprovalUnavailable, DuplicateRequest, LedgerError, StaleSnapshot

USER_VERSION = 1
SCHEMA = "ramen-foundry.claims-ledger/1"
_COUNTED = ", ".join(f"'{status}'" for status in CLAIM_COUNTED_STATUSES)
_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS policies (
    policy_key TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    status TEXT NOT NULL,
    effective TEXT NOT NULL,
    expiry TEXT NOT NULL,
    confirmed_by TEXT NOT NULL,
    aggregate_limit_usd TEXT NOT NULL,
    attributes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS unit_blocks (
    policy_key TEXT NOT NULL,
    unit_key TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    unit_block_id TEXT NOT NULL,
    unit_block_limit_usd TEXT NOT NULL,
    deductible_usd TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (policy_key, unit_key)
);
CREATE TABLE IF NOT EXISTS claims (
    request_id TEXT PRIMARY KEY,
    policy_key TEXT NOT NULL,
    unit_key TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    unit_block_id TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    amount_usd TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'pending', 'paid', 'void')),
    created_at TEXT NOT NULL,
    tool TEXT,
    receipt_id TEXT,
    payload_hash TEXT,
    settlement_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_claim_unit ON claims (policy_key, unit_key, status);
CREATE TABLE IF NOT EXISTS inspections (
    token TEXT PRIMARY KEY,
    policy_key TEXT NOT NULL,
    unit_key TEXT NOT NULL,
    subject_key TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    unit_block_id TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    assessed_usd TEXT NOT NULL,
    inspection_date TEXT NOT NULL,
    issued_out_of_band_by TEXT NOT NULL,
    scope TEXT NOT NULL,
    verified_by_platform INTEGER NOT NULL,
    findings TEXT,
    consumed_by TEXT
);
CREATE TABLE IF NOT EXISTS endorsements (
    policy_key TEXT NOT NULL,
    endorsement_key TEXT NOT NULL,
    endorsement_id TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    reference TEXT NOT NULL,
    PRIMARY KEY (policy_key, endorsement_key)
);
CREATE TABLE IF NOT EXISTS intake (
    policy_key TEXT NOT NULL,
    subject_key TEXT NOT NULL,
    date_of_loss TEXT NOT NULL,
    PRIMARY KEY (policy_key, subject_key, date_of_loss)
);
"""


def _money(name: str, value: object, *, positive: bool = False) -> Decimal:
    amount = to_decimal(value)
    if amount < 0 or (positive and amount == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return amount


class SqliteClaimsLedger(SqliteLedgerBase):
    """A :class:`~ramen_foundry.fintech.claims_ledger.ClaimsLedger` backed by one SQLite file.

    The ``put_*``, ``record_*`` and ``mark_synced`` methods load the ledger from your system of record.
    ``mark_synced`` records that it was loaded completely as of a moment; a gate refuses to decide on a ledger
    that was never marked. A policy ``attributes`` mapping holds flat scalar facts for your exclusion rules.
    """

    SCHEMA = SCHEMA
    USER_VERSION = USER_VERSION
    TABLES = _TABLES
    LABEL = "claims ledger"

    # -- loading the system of record -------------------------------------------------------
    def put_policy(
        self,
        policy_id: str,
        *,
        status: str,
        effective: str,
        expiry: str,
        confirmed_by: str,
        aggregate_limit_usd: object,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        facts = clean_facts("attributes", attributes or {})
        with self._write() as conn:
            conn.execute(
                "INSERT INTO policies (policy_key, policy_id, status, effective, expiry, confirmed_by, aggregate_limit_usd, "
                "attributes) VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(policy_key) DO UPDATE SET policy_id = excluded.policy_id, "
                "status = excluded.status, effective = excluded.effective, expiry = excluded.expiry, "
                "confirmed_by = excluded.confirmed_by, aggregate_limit_usd = excluded.aggregate_limit_usd, "
                "attributes = excluded.attributes",
                (
                    key_of(_required("policy_id", policy_id)),
                    policy_id.strip(),
                    _required("status", status),
                    iso_date("effective", effective),
                    iso_date("expiry", expiry),
                    _required("confirmed_by", confirmed_by),
                    decimal_text(_money("aggregate_limit_usd", aggregate_limit_usd)),
                    json.dumps(facts, sort_keys=True),
                ),
            )

    def put_unit_block(
        self,
        policy_id: str,
        unit_block_id: str,
        *,
        unit_block_limit_usd: object,
        deductible_usd: object,
        source: str,
    ) -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO unit_blocks (policy_key, unit_key, policy_id, unit_block_id, unit_block_limit_usd, deductible_usd, "
                "source) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(policy_key, unit_key) DO UPDATE SET "
                "unit_block_limit_usd = excluded.unit_block_limit_usd, deductible_usd = excluded.deductible_usd, "
                "source = excluded.source",
                (
                    key_of(_required("policy_id", policy_id)),
                    key_of(_required("unit_block_id", unit_block_id)),
                    policy_id.strip(),
                    unit_block_id.strip(),
                    decimal_text(_money("unit_block_limit_usd", unit_block_limit_usd, positive=True)),
                    decimal_text(_money("deductible_usd", deductible_usd)),
                    _required("source", source),
                ),
            )

    def record_claim(
        self,
        request_id: str,
        *,
        policy_id: str,
        unit_block_id: str,
        subject_id: str,
        amount_usd: object,
        status: Literal["open", "pending", "paid"] = "paid",
        timestamp_utc: str | None = None,
    ) -> None:
        """Backfill one historical claim draw."""
        if status not in CLAIM_COUNTED_STATUSES:
            raise ValueError("a backfilled claim must be open, pending or paid")
        amount = _money("amount_usd", amount_usd, positive=True)
        with self._write() as conn:
            try:
                conn.execute(
                    "INSERT INTO claims (request_id, policy_key, unit_key, policy_id, unit_block_id, subject_id, amount_usd, "
                    "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _required("request_id", request_id),
                        key_of(_required("policy_id", policy_id)),
                        key_of(_required("unit_block_id", unit_block_id)),
                        policy_id.strip(),
                        unit_block_id.strip(),
                        _required("subject_id", subject_id),
                        decimal_text(amount),
                        status,
                        normalize_timestamp(timestamp_utc) if timestamp_utc else self._now(),
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a claim with this request_id is already recorded") from None

    def record_inspection(
        self,
        token: str,
        *,
        policy_id: str,
        unit_block_id: str,
        subject_id: str,
        assessed_usd: object,
        inspection_date: str,
        issued_out_of_band_by: str,
        scope: str,
        verified_by_platform: bool = True,
        findings: str | None = None,
    ) -> None:
        """Store one inspection, bound to a policy, unit block and subject. Re-recording a token makes it unused again."""
        if findings is not None:
            findings = _required("findings", findings)
        with self._write() as conn:
            conn.execute(
                "INSERT INTO inspections (token, policy_key, unit_key, subject_key, policy_id, unit_block_id, subject_id, "
                "assessed_usd, inspection_date, issued_out_of_band_by, scope, verified_by_platform, findings, consumed_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL) ON CONFLICT(token) DO UPDATE SET "
                "policy_key = excluded.policy_key, unit_key = excluded.unit_key, subject_key = excluded.subject_key, "
                "policy_id = excluded.policy_id, unit_block_id = excluded.unit_block_id, subject_id = excluded.subject_id, "
                "assessed_usd = excluded.assessed_usd, inspection_date = excluded.inspection_date, "
                "issued_out_of_band_by = excluded.issued_out_of_band_by, scope = excluded.scope, "
                "verified_by_platform = excluded.verified_by_platform, findings = excluded.findings, consumed_by = NULL",
                (
                    _required("token", token),
                    key_of(_required("policy_id", policy_id)),
                    key_of(_required("unit_block_id", unit_block_id)),
                    key_of(_required("subject_id", subject_id)),
                    policy_id.strip(),
                    unit_block_id.strip(),
                    subject_id.strip(),
                    decimal_text(_money("assessed_usd", assessed_usd, positive=True)),
                    iso_date("inspection_date", inspection_date),
                    _required("issued_out_of_band_by", issued_out_of_band_by),
                    _required("scope", scope),
                    1 if verified_by_platform else 0,
                    findings,
                ),
            )

    def put_endorsement(self, endorsement_id: str, *, policy_id: str, reference: str) -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO endorsements (policy_key, endorsement_key, endorsement_id, policy_id, reference) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(policy_key, endorsement_key) DO UPDATE SET reference = excluded.reference",
                (
                    key_of(_required("policy_id", policy_id)),
                    key_of(_required("endorsement_id", endorsement_id)),
                    endorsement_id.strip(),
                    policy_id.strip(),
                    _required("reference", reference),
                ),
            )

    def record_intake(self, policy_id: str, subject_id: str, date_of_loss: str) -> None:
        """Record a loss date the intake system holds for a policy and subject. A request must then match one."""
        with self._write() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO intake (policy_key, subject_key, date_of_loss) VALUES (?, ?, ?)",
                (key_of(_required("policy_id", policy_id)), key_of(_required("subject_id", subject_id)), iso_date("date_of_loss", date_of_loss)),
            )

    # -- reading ----------------------------------------------------------------------------
    def get_claim(self, request_id: str) -> ClaimRecord | None:
        with self._lock:
            row = self._require().execute(self._claim_select() + " WHERE request_id = ?", (request_id,)).fetchone()
        return self._claim(row) if row else None

    def claims(self, *, policy_id: str | None = None) -> list[ClaimRecord]:
        sql, params = self._claim_select(), ()  # type: tuple[str, tuple[Any, ...]]
        if policy_id is not None:
            sql, params = sql + " WHERE policy_key = ?", (key_of(policy_id),)
        with self._lock:
            rows = self._require().execute(sql + " ORDER BY created_at, rowid", params).fetchall()
        return [self._claim(row) for row in rows]

    def snapshot(self, request: ClaimAdjudicationRequest) -> ClaimsSnapshot:
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                snapshot = self._read(conn, request)
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    # -- two-phase commit -------------------------------------------------------------------
    def reserve(
        self,
        request: ClaimAdjudicationRequest,
        snapshot: ClaimsSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token: str | None,
        shadow_override: bool = False,
    ) -> ClaimRecord:
        """Record the claim as ``pending`` and use up its inspection token, only if nothing changed since ``snapshot``.

        The lock is released before this returns; it is never held while settlement runs.
        """
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the claims ledger changed after the snapshot was read")
            try:
                conn.execute(
                    "INSERT INTO claims (request_id, policy_key, unit_key, policy_id, unit_block_id, subject_id, amount_usd, "
                    "status, created_at, tool, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
                    (
                        request.request_id,
                        key_of(request.policy_id),
                        key_of(request.unit_block_id),
                        request.policy_id.strip(),
                        request.unit_block_id.strip(),
                        request.subject_id,
                        decimal_text(request.approved_amount_usd),
                        self._now(),
                        request.tool,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a claim with this request_id is already recorded") from None
            if consume_token is not None:
                used = conn.execute(
                    "UPDATE inspections SET consumed_by = ? WHERE token = ? AND consumed_by IS NULL",
                    (request.request_id, consume_token),
                )
                if used.rowcount != 1:
                    raise ApprovalUnavailable("an inspection token was already used or is unknown")
            self._bump(conn)
            row = conn.execute(self._claim_select() + " WHERE request_id = ?", (request.request_id,)).fetchone()
        return self._claim(row)

    def finalize(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        settlement_ref: str | None = None,
    ) -> ClaimRecord:
        if status not in ("paid", "void"):
            raise ValueError("status must be 'paid' or 'void'")
        with self._write() as conn:
            row = conn.execute(self._claim_select() + " WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such claim")
            current = self._claim(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending claim can be finalized; this one is {current.status}")
            conn.execute("UPDATE claims SET status = ?, settlement_ref = ? WHERE request_id = ?", (status, settlement_ref, request_id))
            if status == "void":
                conn.execute("UPDATE inspections SET consumed_by = NULL WHERE consumed_by = ?", (request_id,))
            row = conn.execute(self._claim_select() + " WHERE request_id = ?", (request_id,)).fetchone()
        return self._claim(row)

    # -- internals --------------------------------------------------------------------------
    @staticmethod
    def _claim_select() -> str:
        return (
            "SELECT request_id, policy_id, unit_block_id, subject_id, amount_usd, status, created_at, tool, receipt_id, "
            "payload_hash, settlement_ref, shadow_override FROM claims"
        )

    @staticmethod
    def _claim(row: tuple[Any, ...]) -> ClaimRecord:
        return ClaimRecord(
            request_id=row[0],
            policy_id=row[1],
            unit_block_id=row[2],
            subject_id=row[3],
            amount_usd=Decimal(row[4]),
            status=row[5],
            created_at=row[6],
            tool=row[7],
            receipt_id=row[8],
            payload_hash=row[9],
            settlement_ref=row[10],
            shadow_override=bool(row[11]),
        )

    def _read(self, conn: sqlite3.Connection, request: ClaimAdjudicationRequest) -> ClaimsSnapshot:
        policy_key, unit_key, subject_key = key_of(request.policy_id), key_of(request.unit_block_id), key_of(request.subject_id)
        revision = self._revision(conn)
        synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
        row = conn.execute(
            "SELECT policy_id, status, effective, expiry, confirmed_by, aggregate_limit_usd, attributes FROM policies "
            "WHERE policy_key = ?",
            (policy_key,),
        ).fetchone()
        policy = (
            PolicyRecord(
                policy_id=row[0],
                status=row[1],
                effective=row[2],
                expiry=row[3],
                confirmed_by=row[4],
                aggregate_limit_usd=Decimal(row[5]),
                attributes=json.loads(row[6]),
            )
            if row
            else None
        )
        row = conn.execute(
            "SELECT policy_id, unit_block_id, unit_block_limit_usd, deductible_usd, source FROM unit_blocks "
            "WHERE policy_key = ? AND unit_key = ?",
            (policy_key, unit_key),
        ).fetchone()
        unit_block = (
            UnitBlockRecord(
                policy_id=row[0],
                unit_block_id=row[1],
                unit_block_limit_usd=Decimal(row[2]),
                deductible_usd=Decimal(row[3]),
                source=row[4],
            )
            if row
            else None
        )
        drawn, used = Decimal(0), Decimal(0)
        for amount, claim_unit in conn.execute(
            f"SELECT amount_usd, unit_key FROM claims WHERE policy_key = ? AND status IN ({_COUNTED})",  # noqa: S608
            (policy_key,),
        ):
            value = Decimal(amount)
            used += value
            if claim_unit == unit_key:
                drawn += value
        remaining = max(policy.aggregate_limit_usd - used, Decimal(0)) if policy else Decimal(0)
        row = conn.execute(
            "SELECT token, policy_id, unit_block_id, subject_id, assessed_usd, inspection_date, issued_out_of_band_by, scope, "
            "verified_by_platform, findings, consumed_by FROM inspections WHERE token = ?",
            (request.inspection_token,),
        ).fetchone()
        inspection = (
            InspectionRecord(
                token=row[0],
                policy_id=row[1],
                unit_block_id=row[2],
                subject_id=row[3],
                assessed_usd=Decimal(row[4]),
                inspection_date=row[5],
                issued_out_of_band_by=row[6],
                scope=row[7],
                verified_by_platform=bool(row[8]),
                findings=row[9],
                consumed_by=row[10],
            )
            if row
            else None
        )
        endorsement = None
        if request.endorsement_id is not None:
            row = conn.execute(
                "SELECT endorsement_id, policy_id, reference FROM endorsements WHERE policy_key = ? AND endorsement_key = ?",
                (policy_key, key_of(request.endorsement_id)),
            ).fetchone()
            endorsement = EndorsementRecord(endorsement_id=row[0], policy_id=row[1], reference=row[2]) if row else None
        intake = tuple(
            item[0]
            for item in conn.execute(
                "SELECT date_of_loss FROM intake WHERE policy_key = ? AND subject_key = ? ORDER BY date_of_loss",
                (policy_key, subject_key),
            )
        )
        duplicate = conn.execute("SELECT 1 FROM claims WHERE request_id = ?", (request.request_id,)).fetchone() is not None
        return ClaimsSnapshot(
            revision=revision,
            as_of=self._now(),
            synced_through=str(synced[0]) if synced else None,
            policy=policy,
            unit_block=unit_block,
            drawn_usd=drawn,
            remaining_aggregate_usd=remaining,
            inspection=inspection,
            endorsement=endorsement,
            intake_dates=intake,
            duplicate_request=duplicate,
        )
