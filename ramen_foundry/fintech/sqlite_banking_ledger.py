"""SQLite banking ledger: caller-seeded beneficiaries, corridors, wire history, callbacks, models and notices.

Standard library only. It shares its file handling, WAL mode, write transactions and revision counter with the
other ledgers through :class:`~._sqlite.SqliteLedgerBase`: a ``0o600`` database, ``0o700`` directories, decimal
text summed in Python ``Decimal`` (SQL ``SUM`` would turn it into a float), and a revision that every write bumps
so a gate can tell that the facts behind a decision changed before it settled.

The rolling total of a corridor is derived from the wires table on every snapshot; nothing the requesting agent
reports is stored or trusted. A callback token is single use: a reservation consumes it and a ``void`` wire
releases it. Importing this module does not load LangGraph.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal

from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp

from ._money import checked_amount, decimal_text
from ._sqlite import SqliteLedgerBase, required_text as _required
from .banking_models import (
    WIRE_COUNTED_STATUSES,
    BeneficiaryRecord,
    CallbackRecord,
    CorridorRecord,
    ModelRecord,
    NoticeRecord,
    NoticeRequest,
    NoticeSnapshot,
    WireRecord,
    WireRequest,
    WireSnapshot,
)
from .ledger import ApprovalUnavailable, DuplicateRequest, LedgerError, StaleSnapshot
from .models import normalize_key as key_of

USER_VERSION = 1
SCHEMA = "ramen-foundry.banking-ledger/1"
_COUNTED = ", ".join(f"'{status}'" for status in WIRE_COUNTED_STATUSES)

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS beneficiaries (
    beneficiary_key TEXT PRIMARY KEY,
    beneficiary_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    bank_code TEXT NOT NULL,
    beneficiary_name TEXT NOT NULL,
    routing_number TEXT NOT NULL,
    account_number TEXT NOT NULL,
    cooling_off_until TEXT
);
CREATE TABLE IF NOT EXISTS corridors (
    account_key TEXT NOT NULL,
    bank_key TEXT NOT NULL,
    account_id TEXT NOT NULL,
    bank_code TEXT NOT NULL,
    per_wire_limit_usd TEXT NOT NULL,
    daily_limit_usd TEXT NOT NULL,
    dual_control_threshold_usd TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (account_key, bank_key)
);
CREATE TABLE IF NOT EXISTS wires (
    request_id TEXT PRIMARY KEY,
    account_key TEXT NOT NULL,
    bank_key TEXT NOT NULL,
    account_id TEXT NOT NULL,
    bank_code TEXT NOT NULL,
    beneficiary_id TEXT NOT NULL,
    amount_usd TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'pending', 'paid', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_wire_corridor ON wires (account_key, bank_key, status, created_at);
CREATE TABLE IF NOT EXISTS callbacks (
    token TEXT PRIMARY KEY,
    beneficiary_key TEXT NOT NULL,
    beneficiary_id TEXT NOT NULL,
    bound_amount_usd TEXT NOT NULL,
    verified_by TEXT NOT NULL,
    verified_out_of_band INTEGER NOT NULL,
    expires_at TEXT,
    consumed_by TEXT
);
CREATE TABLE IF NOT EXISTS models (
    model_key TEXT PRIMARY KEY,
    model_hash TEXT NOT NULL,
    registered_by TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notices (
    request_id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    reason_codes TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'issued', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    notice_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
"""

_WIRE_COLUMNS = (
    "request_id, account_id, bank_code, beneficiary_id, amount_usd, status, created_at, receipt_id, payload_hash, "
    "execution_ref, shadow_override"
)
_NOTICE_COLUMNS = (
    "request_id, application_id, model_hash, reason_codes, status, created_at, receipt_id, payload_hash, notice_ref, "
    "shadow_override"
)


def _wire(row: tuple[Any, ...]) -> WireRecord:
    return WireRecord(
        request_id=row[0],
        account_id=row[1],
        bank_code=row[2],
        beneficiary_id=row[3],
        amount_usd=Decimal(row[4]),
        status=row[5],
        created_at=row[6],
        receipt_id=row[7],
        payload_hash=row[8],
        execution_ref=row[9],
        shadow_override=bool(row[10]),
    )


def _notice(row: tuple[Any, ...]) -> NoticeRecord:
    return NoticeRecord(
        request_id=row[0],
        application_id=row[1],
        model_hash=row[2],
        reason_codes=tuple(json.loads(row[3])),
        status=row[4],
        created_at=row[5],
        receipt_id=row[6],
        payload_hash=row[7],
        notice_ref=row[8],
        shadow_override=bool(row[9]),
    )


class SqliteBankingLedger(SqliteLedgerBase):
    """A :class:`~ramen_foundry.fintech.banking_ledger.BankingLedger` backed by one SQLite file.

    The ``put_*``, ``record_*`` and ``mark_synced`` methods load the ledger from your system of record.
    ``mark_synced`` records that it was loaded completely as of a moment; a gate refuses to decide on a ledger
    that was never marked. Beneficiary routing and account numbers live here and nowhere else: a gate sends
    them to the bundle and to your executor, and never reads them from a request.
    """

    SCHEMA = SCHEMA
    USER_VERSION = USER_VERSION
    TABLES = _TABLES
    LABEL = "banking ledger"

    # -- loading the system of record -------------------------------------------------------
    def put_beneficiary(
        self,
        beneficiary_id: str,
        *,
        account_id: str,
        bank_code: str,
        beneficiary_name: str,
        routing_number: str,
        account_number: str,
        cooling_off_until: str | None = None,
    ) -> None:
        """Store a beneficiary master record. ``cooling_off_until`` is an ISO 8601 timestamp (naive means UTC)."""
        with self._write() as conn:
            conn.execute(
                "INSERT INTO beneficiaries (beneficiary_key, beneficiary_id, account_id, bank_code, beneficiary_name, "
                "routing_number, account_number, cooling_off_until) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(beneficiary_key) DO UPDATE SET beneficiary_id = excluded.beneficiary_id, "
                "account_id = excluded.account_id, bank_code = excluded.bank_code, "
                "beneficiary_name = excluded.beneficiary_name, routing_number = excluded.routing_number, "
                "account_number = excluded.account_number, cooling_off_until = excluded.cooling_off_until",
                (
                    key_of(_required("beneficiary_id", beneficiary_id)),
                    beneficiary_id.strip(),
                    _required("account_id", account_id).strip(),
                    _required("bank_code", bank_code).strip(),
                    _required("beneficiary_name", beneficiary_name).strip(),
                    _required("routing_number", routing_number).strip(),
                    _required("account_number", account_number).strip(),
                    normalize_timestamp(cooling_off_until) if cooling_off_until is not None else None,
                ),
            )

    def put_corridor(
        self,
        account_id: str,
        bank_code: str,
        *,
        per_wire_limit_usd: object,
        daily_limit_usd: object,
        dual_control_threshold_usd: object,
        source: str,
    ) -> None:
        """Store the limits of the corridor from ``account_id`` to beneficiaries at ``bank_code``."""
        with self._write() as conn:
            conn.execute(
                "INSERT INTO corridors (account_key, bank_key, account_id, bank_code, per_wire_limit_usd, daily_limit_usd, "
                "dual_control_threshold_usd, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(account_key, bank_key) DO UPDATE SET per_wire_limit_usd = excluded.per_wire_limit_usd, "
                "daily_limit_usd = excluded.daily_limit_usd, "
                "dual_control_threshold_usd = excluded.dual_control_threshold_usd, source = excluded.source",
                (
                    key_of(_required("account_id", account_id)),
                    key_of(_required("bank_code", bank_code)),
                    account_id.strip(),
                    bank_code.strip(),
                    decimal_text(checked_amount("per_wire_limit_usd", per_wire_limit_usd, positive=True)),
                    decimal_text(checked_amount("daily_limit_usd", daily_limit_usd, positive=True)),
                    decimal_text(checked_amount("dual_control_threshold_usd", dual_control_threshold_usd)),
                    _required("source", source),
                ),
            )

    def record_wire(
        self,
        request_id: str,
        *,
        beneficiary_id: str,
        amount_usd: object,
        status: Literal["open", "pending", "paid"] = "paid",
        timestamp_utc: str | None = None,
    ) -> None:
        """Backfill one historical wire. Its corridor is the one of the beneficiary's master record."""
        if status not in WIRE_COUNTED_STATUSES:
            raise ValueError("a backfilled wire must be open, pending or paid")
        amount = checked_amount("amount_usd", amount_usd, positive=True)
        stamp = normalize_timestamp(timestamp_utc) if timestamp_utc else None
        with self._write() as conn:
            row = conn.execute(
                "SELECT beneficiary_id, account_id, bank_code FROM beneficiaries WHERE beneficiary_key = ?",
                (key_of(_required("beneficiary_id", beneficiary_id)),),
            ).fetchone()
            if row is None:
                raise LedgerError("the beneficiary has no master record")
            try:
                conn.execute(
                    "INSERT INTO wires (request_id, account_key, bank_key, account_id, bank_code, beneficiary_id, amount_usd, "
                    "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _required("request_id", request_id),
                        key_of(row[1]),
                        key_of(row[2]),
                        row[1],
                        row[2],
                        row[0],
                        decimal_text(amount),
                        status,
                        stamp or self._now(),
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a wire with this request_id is already recorded") from None

    def record_callback(
        self,
        token: str,
        *,
        beneficiary_id: str,
        amount_usd: object,
        verified_by: str,
        verified_out_of_band: bool = True,
        expires_at: str | None = None,
    ) -> None:
        """Store one callback, bound to a beneficiary and an amount. Re-recording a token makes it unused again."""
        with self._write() as conn:
            conn.execute(
                "INSERT INTO callbacks (token, beneficiary_key, beneficiary_id, bound_amount_usd, verified_by, "
                "verified_out_of_band, expires_at, consumed_by) VALUES (?, ?, ?, ?, ?, ?, ?, NULL) "
                "ON CONFLICT(token) DO UPDATE SET beneficiary_key = excluded.beneficiary_key, "
                "beneficiary_id = excluded.beneficiary_id, bound_amount_usd = excluded.bound_amount_usd, "
                "verified_by = excluded.verified_by, verified_out_of_band = excluded.verified_out_of_band, "
                "expires_at = excluded.expires_at, consumed_by = NULL",
                (
                    _required("token", token),
                    key_of(_required("beneficiary_id", beneficiary_id)),
                    beneficiary_id.strip(),
                    decimal_text(checked_amount("amount_usd", amount_usd, positive=True)),
                    _required("verified_by", verified_by),
                    1 if verified_out_of_band else 0,
                    normalize_timestamp(expires_at) if expires_at is not None else None,
                ),
            )

    def put_model(self, model_hash: str, *, registered_by: str) -> None:
        """Register a model or scorecard. A notice may cite only a registered model."""
        with self._write() as conn:
            conn.execute(
                "INSERT INTO models (model_key, model_hash, registered_by) VALUES (?, ?, ?) "
                "ON CONFLICT(model_key) DO UPDATE SET registered_by = excluded.registered_by",
                (key_of(_required("model_hash", model_hash)), model_hash.strip(), _required("registered_by", registered_by)),
            )

    # -- reading ----------------------------------------------------------------------------
    def get_wire(self, request_id: str) -> WireRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_WIRE_COLUMNS} FROM wires WHERE request_id = ?", (request_id,)).fetchone()
        return _wire(row) if row else None

    def wires(self) -> list[WireRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_WIRE_COLUMNS} FROM wires ORDER BY created_at, rowid").fetchall()
        return [_wire(row) for row in rows]

    def get_notice(self, request_id: str) -> NoticeRecord | None:
        with self._lock:
            row = self._require().execute(f"SELECT {_NOTICE_COLUMNS} FROM notices WHERE request_id = ?", (request_id,)).fetchone()
        return _notice(row) if row else None

    def notices(self) -> list[NoticeRecord]:
        with self._lock:
            rows = self._require().execute(f"SELECT {_NOTICE_COLUMNS} FROM notices ORDER BY created_at, rowid").fetchall()
        return [_notice(row) for row in rows]

    def get_callback(self, token: str) -> CallbackRecord | None:
        with self._lock:
            return self._callback(self._require(), token)

    def wire_snapshot(self, request: WireRequest, *, window_hours: float = 24.0) -> WireSnapshot:
        if isinstance(window_hours, bool) or not isinstance(window_hours, (int, float)) or window_hours <= 0:
            raise ValueError("window_hours must be a positive number")
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                snapshot = self._read_wire(conn, request, float(window_hours))
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def notice_snapshot(self, request: NoticeRequest) -> NoticeSnapshot:
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                snapshot = self._read_notice(conn, request)
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    # -- two-phase commit: wires ------------------------------------------------------------
    def reserve_wire(
        self,
        request: WireRequest,
        snapshot: WireSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token: str | None,
        shadow_override: bool = False,
    ) -> WireRecord:
        """Record the wire as ``pending`` and use up its callback token, only if nothing changed since ``snapshot``.

        The lock is released before this returns; it is never held while the executor runs.
        """
        beneficiary = snapshot.beneficiary
        if beneficiary is None:
            raise LedgerError("a wire cannot be reserved without a beneficiary record")
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the banking ledger changed after the snapshot was read")
            try:
                conn.execute(
                    "INSERT INTO wires (request_id, account_key, bank_key, account_id, bank_code, beneficiary_id, amount_usd, "
                    "status, created_at, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        key_of(beneficiary.account_id),
                        key_of(beneficiary.bank_code),
                        beneficiary.account_id,
                        beneficiary.bank_code,
                        beneficiary.beneficiary_id,
                        decimal_text(request.amount_usd),
                        self._now(),
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a wire with this request_id is already recorded") from None
            if consume_token is not None:
                used = conn.execute(
                    "UPDATE callbacks SET consumed_by = ? WHERE token = ? AND consumed_by IS NULL",
                    (request.request_id, consume_token),
                )
                if used.rowcount != 1:
                    raise ApprovalUnavailable("a callback token was already used or is unknown")
            self._bump(conn)
            row = conn.execute(f"SELECT {_WIRE_COLUMNS} FROM wires WHERE request_id = ?", (request.request_id,)).fetchone()
        return _wire(row)

    def finalize_wire(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        execution_ref: str | None = None,
    ) -> WireRecord:
        if status not in ("paid", "void"):
            raise ValueError("status must be 'paid' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_WIRE_COLUMNS} FROM wires WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such wire")
            current = _wire(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending wire can be finalized; this one is {current.status}")
            conn.execute("UPDATE wires SET status = ?, execution_ref = ? WHERE request_id = ?", (status, execution_ref, request_id))
            if status == "void":
                conn.execute("UPDATE callbacks SET consumed_by = NULL WHERE consumed_by = ?", (request_id,))
            row = conn.execute(f"SELECT {_WIRE_COLUMNS} FROM wires WHERE request_id = ?", (request_id,)).fetchone()
        return _wire(row)

    # -- two-phase commit: notices ----------------------------------------------------------
    def reserve_notice(
        self,
        request: NoticeRequest,
        snapshot: NoticeSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        shadow_override: bool = False,
    ) -> NoticeRecord:
        """Record the notice as ``pending``, only if nothing changed since ``snapshot``."""
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the banking ledger changed after the snapshot was read")
            try:
                conn.execute(
                    "INSERT INTO notices (request_id, application_id, model_hash, reason_codes, status, created_at, "
                    "receipt_id, payload_hash, shadow_override) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.application_id,
                        request.model_hash,
                        json.dumps(list(request.reg_b_reason_codes)),
                        self._now(),
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a notice with this request_id is already recorded") from None
            self._bump(conn)
            row = conn.execute(f"SELECT {_NOTICE_COLUMNS} FROM notices WHERE request_id = ?", (request.request_id,)).fetchone()
        return _notice(row)

    def finalize_notice(
        self,
        request_id: str,
        *,
        status: Literal["issued", "void"],
        notice_ref: str | None = None,
    ) -> NoticeRecord:
        if status not in ("issued", "void"):
            raise ValueError("status must be 'issued' or 'void'")
        with self._write() as conn:
            row = conn.execute(f"SELECT {_NOTICE_COLUMNS} FROM notices WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such notice")
            current = _notice(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending notice can be finalized; this one is {current.status}")
            conn.execute("UPDATE notices SET status = ?, notice_ref = ? WHERE request_id = ?", (status, notice_ref, request_id))
            row = conn.execute(f"SELECT {_NOTICE_COLUMNS} FROM notices WHERE request_id = ?", (request_id,)).fetchone()
        return _notice(row)

    # -- internals --------------------------------------------------------------------------
    @staticmethod
    def _callback(conn: sqlite3.Connection, token: str) -> CallbackRecord | None:
        row = conn.execute(
            "SELECT token, beneficiary_id, bound_amount_usd, verified_by, verified_out_of_band, expires_at, consumed_by "
            "FROM callbacks WHERE token = ?",
            (token,),
        ).fetchone()
        if row is None:
            return None
        return CallbackRecord(
            token=row[0],
            beneficiary_id=row[1],
            bound_amount_usd=Decimal(row[2]),
            verified_by=row[3],
            verified_out_of_band=bool(row[4]),
            expires_at=row[5],
            consumed_by=row[6],
        )

    def _read_wire(self, conn: sqlite3.Connection, request: WireRequest, window_hours: float) -> WireSnapshot:
        now = self._clock() if self._clock else datetime.now(timezone.utc)
        revision = self._revision(conn)
        synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
        row = conn.execute(
            "SELECT beneficiary_id, account_id, bank_code, beneficiary_name, routing_number, account_number, cooling_off_until "
            "FROM beneficiaries WHERE beneficiary_key = ?",
            (key_of(request.beneficiary_id),),
        ).fetchone()
        beneficiary = (
            BeneficiaryRecord(
                beneficiary_id=row[0],
                account_id=row[1],
                bank_code=row[2],
                beneficiary_name=row[3],
                routing_number=row[4],
                account_number=row[5],
                cooling_off_until=row[6],
            )
            if row
            else None
        )
        corridor = None
        total, count = Decimal(0), 0
        if beneficiary is not None:
            account_key, bank_key = key_of(beneficiary.account_id), key_of(beneficiary.bank_code)
            row = conn.execute(
                "SELECT account_id, bank_code, per_wire_limit_usd, daily_limit_usd, dual_control_threshold_usd, source "
                "FROM corridors WHERE account_key = ? AND bank_key = ?",
                (account_key, bank_key),
            ).fetchone()
            if row is not None:
                corridor = CorridorRecord(
                    account_id=row[0],
                    bank_code=row[1],
                    per_wire_limit_usd=Decimal(row[2]),
                    daily_limit_usd=Decimal(row[3]),
                    dual_control_threshold_usd=Decimal(row[4]),
                    source=row[5],
                )
            cutoff = utc_timestamp(now - timedelta(hours=window_hours))
            for (amount,) in conn.execute(
                f"SELECT amount_usd FROM wires WHERE account_key = ? AND bank_key = ? AND status IN ({_COUNTED}) "  # noqa: S608
                "AND created_at >= ?",
                (account_key, bank_key, cutoff),
            ):
                total += Decimal(amount)
                count += 1
        callback = self._callback(conn, request.callback_token) if request.callback_token is not None else None
        duplicate = conn.execute("SELECT 1 FROM wires WHERE request_id = ?", (request.request_id,)).fetchone() is not None
        return WireSnapshot(
            revision=revision,
            as_of=utc_timestamp(now),
            synced_through=str(synced[0]) if synced else None,
            beneficiary=beneficiary,
            corridor=corridor,
            window_total_usd=total,
            window_count=count,
            callback=callback,
            duplicate_request=duplicate,
        )

    def _read_notice(self, conn: sqlite3.Connection, request: NoticeRequest) -> NoticeSnapshot:
        revision = self._revision(conn)
        synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
        row = conn.execute(
            "SELECT model_hash, registered_by FROM models WHERE model_key = ?", (key_of(request.model_hash),)
        ).fetchone()
        duplicate = conn.execute("SELECT 1 FROM notices WHERE request_id = ?", (request.request_id,)).fetchone() is not None
        return NoticeSnapshot(
            revision=revision,
            as_of=self._now(),
            synced_through=str(synced[0]) if synced else None,
            model=ModelRecord(model_hash=row[0], registered_by=row[1]) if row else None,
            duplicate_request=duplicate,
        )
