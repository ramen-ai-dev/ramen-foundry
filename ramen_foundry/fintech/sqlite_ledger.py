"""SQLite spend ledger: caller-supplied system-of-record state, exact decimal arithmetic.

Standard library only. The database is created with mode ``0o600`` (its WAL and shared-memory files
follow it) and new directories with ``0o700``. Money is stored as canonical decimal text and summed in
Python ``Decimal``; SQL ``SUM`` would turn it into a float. Every write bumps ``revision``, which is how a
gate detects that the facts behind a decision changed before it signed.

Importing this module does not load LangGraph.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp

from ._money import decimal_text, to_decimal
from ._sqlite import DEFAULT_BUSY_TIMEOUT_SECONDS, open_secure, restrict
from .ledger import (
    ApprovalUnavailable,
    DuplicateRequest,
    LedgerError,
    StaleSnapshot,
)
from .models import (
    COUNTED_STATUSES,
    DEFAULT_SCOPE,
    ApprovalRecord,
    ClearanceRecord,
    LedgerSnapshot,
    LimitsRecord,
    PaymentRecord,
    PaymentRequest,
    VendorRecord,
    normalize_key,
)

USER_VERSION = 1
SCHEMA = "ramen-foundry.spend-ledger/1"
_COUNTED = ", ".join(f"'{status}'" for status in COUNTED_STATUSES)
_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clearances (
    clearance_id TEXT PRIMARY KEY,
    dim_key TEXT NOT NULL,
    cost_center TEXT NOT NULL,
    fiscal_period TEXT NOT NULL,
    spend_category TEXT NOT NULL,
    balance_usd TEXT NOT NULL,
    reserved_usd TEXT NOT NULL DEFAULT '0',
    status TEXT NOT NULL,
    confirmed_by TEXT NOT NULL,
    confirmation_token TEXT
);
CREATE INDEX IF NOT EXISTS idx_clearance_dim ON clearances (dim_key);
CREATE TABLE IF NOT EXISTS limits (
    scope_key TEXT PRIMARY KEY,
    per_order_usd TEXT NOT NULL,
    per_vendor_cumulative_usd TEXT NOT NULL,
    dual_approval_threshold_usd TEXT NOT NULL,
    required_approvers INTEGER,
    source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vendors (
    payee_key TEXT NOT NULL,
    payee_account TEXT NOT NULL,
    payee TEXT NOT NULL,
    vendor_group TEXT NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (payee_key, payee_account)
);
CREATE TABLE IF NOT EXISTS payments (
    request_id TEXT PRIMARY KEY,
    invoice_id TEXT NOT NULL,
    invoice_key TEXT NOT NULL,
    payee TEXT NOT NULL,
    payee_account TEXT NOT NULL,
    vendor_group TEXT NOT NULL,
    vendor_group_key TEXT NOT NULL,
    amount_usd TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'pending', 'paid', 'void')),
    created_at TEXT NOT NULL,
    clearance_id TEXT,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_payment_group ON payments (vendor_group_key, status);
CREATE INDEX IF NOT EXISTS idx_payment_invoice ON payments (vendor_group_key, invoice_key, status);
CREATE TABLE IF NOT EXISTS approvals (
    approval_token TEXT PRIMARY KEY,
    approver_id TEXT NOT NULL,
    role TEXT NOT NULL,
    bound_amount_usd TEXT NOT NULL,
    bound_payee TEXT NOT NULL,
    bound_payee_account TEXT NOT NULL,
    bound_request_id TEXT,
    expires_at TEXT,
    consumed_by TEXT
);
"""


def _required(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string")
    return value


def _money(name: str, value: object, *, positive: bool = False) -> Decimal:
    amount = to_decimal(value)
    if amount < 0 or (positive and amount == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return amount


class SqliteSpendLedger:
    """A :class:`~ramen_foundry.fintech.ledger.SpendLedger` backed by one SQLite file.

    Thread-safe; several processes may share one file. ``busy_timeout`` (seconds, default 0.25) bounds a
    write's wait for another process's lock and fails fast on purpose.

    The ``put_*``, ``record_*`` and ``mark_synced`` methods load the ledger from your system of record.
    ``put_clearance`` replaces a clearance and resets the spend this ledger reserved against it, because
    the new ERP balance already reflects that spend. ``mark_synced`` records that the ledger was loaded
    completely as of a moment; a gate refuses to decide on a ledger that was never marked.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        clock: Callable[[], datetime] | None = None,
        busy_timeout: float = DEFAULT_BUSY_TIMEOUT_SECONDS,
    ) -> None:
        if isinstance(busy_timeout, bool) or not isinstance(busy_timeout, (int, float)) or busy_timeout < 0:
            raise ValueError("busy_timeout must be a non-negative number of seconds")
        self._clock = clock
        self._lock = threading.Lock()
        self.path = Path(path)
        self._conn: sqlite3.Connection | None = None
        self._ledger_id = ""
        try:
            self._conn = open_secure(self.path, busy_timeout)
            self._initialize(self._conn)
            restrict(self.path)
        except (OSError, sqlite3.Error) as error:
            self._discard()
            raise LedgerError(f"could not open the spend ledger: {type(error).__name__}: {error}") from None
        except LedgerError:
            self._discard()
            raise

    # -- identity ----------------------------------------------------------------------------
    @property
    def ledger_id(self) -> str:
        """The persistent uuid4 that identifies this ledger in journal entries."""
        return self._ledger_id

    @property
    def revision(self) -> int:
        """The current revision. It rises with every write."""
        with self._lock:
            return self._revision(self._require())

    def close(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                conn.close()
        restrict(self.path)

    def __enter__(self) -> SqliteSpendLedger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SqliteSpendLedger(path={str(self.path)!r})"

    # -- loading the system of record -------------------------------------------------------
    def put_clearance(
        self,
        clearance_id: str,
        *,
        cost_center: str,
        fiscal_period: str,
        spend_category: str,
        balance_usd: object,
        status: str,
        confirmed_by: str,
        confirmation_token: str | None = None,
    ) -> None:
        dims = (
            _required("cost_center", cost_center),
            _required("fiscal_period", fiscal_period),
            _required("spend_category", spend_category),
        )
        balance = _money("balance_usd", balance_usd)
        with self._write() as conn:
            conn.execute(
                "INSERT INTO clearances (clearance_id, dim_key, cost_center, fiscal_period, spend_category, "
                "balance_usd, reserved_usd, status, confirmed_by, confirmation_token) VALUES (?, ?, ?, ?, ?, ?, '0', ?, ?, ?) "
                "ON CONFLICT(clearance_id) DO UPDATE SET dim_key = excluded.dim_key, cost_center = excluded.cost_center, "
                "fiscal_period = excluded.fiscal_period, spend_category = excluded.spend_category, "
                "balance_usd = excluded.balance_usd, reserved_usd = '0', status = excluded.status, "
                "confirmed_by = excluded.confirmed_by, confirmation_token = excluded.confirmation_token",
                (
                    _required("clearance_id", clearance_id),
                    "\x1f".join(normalize_key(part) for part in dims),
                    *dims,
                    decimal_text(balance),
                    _required("status", status),
                    _required("confirmed_by", confirmed_by),
                    confirmation_token,
                ),
            )

    def put_limits(
        self,
        *,
        per_order_usd: object,
        per_vendor_cumulative_usd: object,
        dual_approval_threshold_usd: object,
        source: str,
        scope: str = DEFAULT_SCOPE,
        required_approvers: int | None = None,
    ) -> None:
        if required_approvers is not None and (
            isinstance(required_approvers, bool) or not isinstance(required_approvers, int) or required_approvers < 1
        ):
            raise ValueError("required_approvers must be None or a positive integer")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO limits (scope_key, per_order_usd, per_vendor_cumulative_usd, dual_approval_threshold_usd, "
                "required_approvers, source) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(scope_key) DO UPDATE SET "
                "per_order_usd = excluded.per_order_usd, per_vendor_cumulative_usd = excluded.per_vendor_cumulative_usd, "
                "dual_approval_threshold_usd = excluded.dual_approval_threshold_usd, "
                "required_approvers = excluded.required_approvers, source = excluded.source",
                (
                    normalize_key(_required("scope", scope)),
                    decimal_text(_money("per_order_usd", per_order_usd, positive=True)),
                    decimal_text(_money("per_vendor_cumulative_usd", per_vendor_cumulative_usd, positive=True)),
                    decimal_text(_money("dual_approval_threshold_usd", dual_approval_threshold_usd)),
                    required_approvers,
                    _required("source", source),
                ),
            )

    def put_vendor(self, payee: str, payee_account: str, *, vendor_group: str, status: str = "active") -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO vendors (payee_key, payee_account, payee, vendor_group, status) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(payee_key, payee_account) DO UPDATE SET payee = excluded.payee, "
                "vendor_group = excluded.vendor_group, status = excluded.status",
                (
                    normalize_key(_required("payee", payee)),
                    _required("payee_account", payee_account).strip(),
                    payee.strip(),
                    _required("vendor_group", vendor_group),
                    _required("status", status),
                ),
            )

    def record_payment(
        self,
        request_id: str,
        *,
        invoice_id: str,
        payee: str,
        payee_account: str,
        amount_usd: object,
        status: Literal["open", "pending", "paid"] = "paid",
        vendor_group: str | None = None,
        timestamp_utc: str | None = None,
    ) -> None:
        """Backfill one historical payment or invoice tranche. It does not touch clearance balances."""
        if status not in COUNTED_STATUSES:
            raise ValueError("a backfilled payment must be open, pending or paid")
        amount = _money("amount_usd", amount_usd, positive=True)
        with self._write() as conn:
            group = vendor_group or self._group_of(conn, payee) or payee
            try:
                conn.execute(
                    "INSERT INTO payments (request_id, invoice_id, invoice_key, payee, payee_account, vendor_group, "
                    "vendor_group_key, amount_usd, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _required("request_id", request_id),
                        _required("invoice_id", invoice_id),
                        normalize_key(invoice_id),
                        _required("payee", payee),
                        _required("payee_account", payee_account),
                        group,
                        normalize_key(group),
                        decimal_text(amount),
                        status,
                        normalize_timestamp(timestamp_utc) if timestamp_utc else self._now(),
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a payment with this request_id is already recorded") from None

    def record_approval(
        self,
        approval_token: str,
        *,
        approver_id: str,
        role: str,
        amount_usd: object,
        payee: str,
        payee_account: str,
        request_id: str | None = None,
        expires_at: str | None = None,
    ) -> None:
        """Store one approval that a person gave out of band, bound to an amount, payee and account."""
        with self._write() as conn:
            conn.execute(
                "INSERT INTO approvals (approval_token, approver_id, role, bound_amount_usd, bound_payee, "
                "bound_payee_account, bound_request_id, expires_at, consumed_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL) "
                "ON CONFLICT(approval_token) DO UPDATE SET approver_id = excluded.approver_id, role = excluded.role, "
                "bound_amount_usd = excluded.bound_amount_usd, bound_payee = excluded.bound_payee, "
                "bound_payee_account = excluded.bound_payee_account, bound_request_id = excluded.bound_request_id, "
                "expires_at = excluded.expires_at, consumed_by = NULL",
                (
                    _required("approval_token", approval_token),
                    _required("approver_id", approver_id),
                    _required("role", role),
                    decimal_text(_money("amount_usd", amount_usd, positive=True)),
                    _required("payee", payee),
                    _required("payee_account", payee_account),
                    request_id,
                    normalize_timestamp(expires_at) if expires_at else None,
                ),
            )

    def mark_synced(self, source: str, as_of: str | None = None) -> None:
        """Record that the ledger was loaded completely from ``source`` as of ``as_of`` (default: now)."""
        stamp = normalize_timestamp(as_of) if as_of else self._now()
        with self._write() as conn:
            for key, value in (("synced_through", stamp), ("synced_source", _required("source", source))):
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    # -- reading ----------------------------------------------------------------------------
    def get_payment(self, request_id: str) -> PaymentRecord | None:
        with self._lock:
            row = self._require().execute(self._payment_select() + " WHERE request_id = ?", (request_id,)).fetchone()
        return self._payment(row) if row else None

    def payments(self, *, invoice_id: str | None = None) -> list[PaymentRecord]:
        sql, params = self._payment_select(), ()  # type: tuple[str, tuple[Any, ...]]
        if invoice_id is not None:
            sql, params = sql + " WHERE invoice_key = ?", (normalize_key(invoice_id),)
        with self._lock:
            rows = self._require().execute(sql + " ORDER BY created_at, rowid", params).fetchall()
        return [self._payment(row) for row in rows]

    def snapshot(self, request: PaymentRequest, *, window_hours: float | None = None) -> LedgerSnapshot:
        if window_hours is not None and (
            isinstance(window_hours, bool) or not isinstance(window_hours, (int, float)) or window_hours <= 0
        ):
            raise ValueError("window_hours must be None or a positive number")
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                snapshot = self._read(conn, request, window_hours)
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    # -- two-phase commit -------------------------------------------------------------------
    def reserve(
        self,
        request: PaymentRequest,
        snapshot: LedgerSnapshot,
        *,
        clearance_id: str | None,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_tokens: Sequence[str] = (),
        shadow_override: bool = False,
    ) -> PaymentRecord:
        """Record the payment as ``pending`` and use up its approvals, only if nothing changed since ``snapshot``.

        The lock is released before this returns; it is never held while a signer runs.
        """
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the spend ledger changed after the snapshot was read")
            group = snapshot.vendor_group or request.payee
            try:
                conn.execute(
                    "INSERT INTO payments (request_id, invoice_id, invoice_key, payee, payee_account, vendor_group, "
                    "vendor_group_key, amount_usd, status, created_at, clearance_id, receipt_id, payload_hash, "
                    "shadow_override) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
                    (
                        request.request_id,
                        request.invoice_id,
                        normalize_key(request.invoice_id),
                        request.payee,
                        request.payee_account,
                        group,
                        normalize_key(group),
                        decimal_text(request.amount_usd),
                        self._now(),
                        clearance_id,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a payment with this request_id is already recorded") from None
            for token in dict.fromkeys(consume_tokens):
                used = conn.execute(
                    "UPDATE approvals SET consumed_by = ? WHERE approval_token = ? AND consumed_by IS NULL",
                    (request.request_id, token),
                )
                if used.rowcount != 1:
                    raise ApprovalUnavailable("an approval was already used or is unknown")
            if clearance_id is not None:
                self._add_reserved(conn, clearance_id, request.amount_usd)
            self._bump(conn)
            row = conn.execute(self._payment_select() + " WHERE request_id = ?", (request.request_id,)).fetchone()
        return self._payment(row)

    def finalize(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        execution_ref: str | None = None,
    ) -> PaymentRecord:
        if status not in ("paid", "void"):
            raise ValueError("status must be 'paid' or 'void'")
        with self._write() as conn:
            row = conn.execute(self._payment_select() + " WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                raise LedgerError("no such payment")
            current = self._payment(row)
            if current.status != "pending":
                raise LedgerError(f"only a pending payment can be finalized; this one is {current.status}")
            conn.execute(
                "UPDATE payments SET status = ?, execution_ref = ? WHERE request_id = ?",
                (status, execution_ref, request_id),
            )
            if status == "void":
                if current.clearance_id is not None:
                    self._add_reserved(conn, current.clearance_id, -current.amount_usd)
                conn.execute("UPDATE approvals SET consumed_by = NULL WHERE consumed_by = ?", (request_id,))
            row = conn.execute(self._payment_select() + " WHERE request_id = ?", (request_id,)).fetchone()
        return self._payment(row)

    # -- internals --------------------------------------------------------------------------
    def _now(self) -> str:
        return utc_timestamp(self._clock() if self._clock else None)

    def _require(self) -> sqlite3.Connection:
        if self._conn is None:
            raise LedgerError("the spend ledger is closed")
        return self._conn

    def _discard(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    @contextlib.contextmanager
    def _write(self, *, bump: bool = True) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` transaction under the lock; a failure rolls everything back."""
        with self._lock:
            conn = self._require()
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                raise LedgerError(f"the spend ledger is busy: {error}") from None
            try:
                yield conn
                if bump:
                    self._bump(conn)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _revision(conn: sqlite3.Connection) -> int:
        return int(conn.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()[0])

    def _bump(self, conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'revision'")

    def _initialize(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > USER_VERSION:
                raise LedgerError(f"the spend ledger has schema version {version}; this release reads {USER_VERSION}")
            for statement in filter(None, (part.strip() for part in _TABLES.split(";"))):
                conn.execute(statement)
            for key, value in (("schema", SCHEMA), ("revision", "0")):
                conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, value))
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
            if row[0] != SCHEMA:
                raise LedgerError("the file is not a spend ledger of this schema")
            row = conn.execute("SELECT value FROM meta WHERE key = 'ledger_id'").fetchone()
            if row is None:
                self._ledger_id = str(uuid.uuid4())
                conn.execute("INSERT INTO meta (key, value) VALUES ('ledger_id', ?)", (self._ledger_id,))
            else:
                try:
                    self._ledger_id = str(uuid.UUID(str(row[0])))
                except ValueError:
                    raise LedgerError("the spend ledger has an unusable ledger_id") from None
            if version < USER_VERSION:
                conn.execute(f"PRAGMA user_version = {USER_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _group_of(conn: sqlite3.Connection, payee: str) -> str | None:
        row = conn.execute(
            "SELECT vendor_group FROM vendors WHERE payee_key = ? ORDER BY payee_account LIMIT 1",
            (normalize_key(payee),),
        ).fetchone()
        return str(row[0]) if row else None

    @staticmethod
    def _add_reserved(conn: sqlite3.Connection, clearance_id: str, delta: Decimal) -> None:
        row = conn.execute("SELECT reserved_usd FROM clearances WHERE clearance_id = ?", (clearance_id,)).fetchone()
        if row is None:
            return
        reserved = max(Decimal(row[0]) + delta, Decimal(0))
        conn.execute("UPDATE clearances SET reserved_usd = ? WHERE clearance_id = ?", (decimal_text(reserved), clearance_id))

    @staticmethod
    def _payment_select() -> str:
        return (
            "SELECT request_id, invoice_id, payee, payee_account, vendor_group, amount_usd, status, created_at, "
            "clearance_id, receipt_id, payload_hash, execution_ref, shadow_override FROM payments"
        )

    @staticmethod
    def _payment(row: tuple[Any, ...]) -> PaymentRecord:
        return PaymentRecord(
            request_id=row[0],
            invoice_id=row[1],
            payee=row[2],
            payee_account=row[3],
            vendor_group=row[4],
            amount_usd=Decimal(row[5]),
            status=row[6],
            created_at=row[7],
            clearance_id=row[8],
            receipt_id=row[9],
            payload_hash=row[10],
            execution_ref=row[11],
            shadow_override=bool(row[12]),
        )

    def _read(self, conn: sqlite3.Connection, request: PaymentRequest, window_hours: float | None) -> LedgerSnapshot:
        now = self._clock() if self._clock else None
        as_of = utc_timestamp(now)
        revision = self._revision(conn)
        synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
        vendors = tuple(
            VendorRecord(payee=row[0], payee_account=row[1], vendor_group=row[2], status=row[3])
            for row in conn.execute(
                "SELECT payee, payee_account, vendor_group, status FROM vendors WHERE payee_key = ? ORDER BY payee_account",
                (normalize_key(request.payee),),
            )
        )
        group = vendors[0].vendor_group if vendors else None
        limits = None
        for scope in (normalize_key(request.spend_category), normalize_key(DEFAULT_SCOPE)):
            row = conn.execute(
                "SELECT scope_key, per_order_usd, per_vendor_cumulative_usd, dual_approval_threshold_usd, source, "
                "required_approvers FROM limits WHERE scope_key = ?",
                (scope,),
            ).fetchone()
            if row is not None:
                limits = LimitsRecord(
                    scope=row[0],
                    per_order_usd=Decimal(row[1]),
                    per_vendor_cumulative_usd=Decimal(row[2]),
                    dual_approval_threshold_usd=Decimal(row[3]),
                    source=row[4],
                    required_approvers=row[5],
                )
                break
        dims = "\x1f".join(normalize_key(part) for part in (request.cost_center, request.fiscal_period, request.spend_category))
        clearances = tuple(
            ClearanceRecord(
                clearance_id=row[0],
                cost_center=row[1],
                fiscal_period=row[2],
                spend_category=row[3],
                balance_usd=max(Decimal(row[4]) - Decimal(row[5]), Decimal(0)),
                status=row[6],
                confirmed_by=row[7],
                confirmation_token=row[8],
            )
            for row in conn.execute(
                "SELECT clearance_id, cost_center, fiscal_period, spend_category, balance_usd, reserved_usd, status, "
                "confirmed_by, confirmation_token FROM clearances WHERE dim_key = ? ORDER BY clearance_id",
                (dims,),
            )
        )
        exposure, invoice_total, invoice_count = Decimal(0), Decimal(0), 0
        window_total: Decimal | None = None
        window_count = 0
        if group is not None:
            group_key = normalize_key(group)
            for amount, invoice_key, created_at in conn.execute(
                f"SELECT amount_usd, invoice_key, created_at FROM payments WHERE vendor_group_key = ? AND status IN ({_COUNTED})",  # noqa: S608
                (group_key,),
            ):
                value = Decimal(amount)
                exposure += value
                if invoice_key == normalize_key(request.invoice_id):
                    invoice_total += value
                    invoice_count += 1
            if window_hours is not None:
                cutoff = utc_timestamp((now or datetime.now(timezone.utc)) - timedelta(hours=float(window_hours)))
                window_total = Decimal(0)
                for (amount,) in conn.execute(
                    f"SELECT amount_usd FROM payments WHERE vendor_group_key = ? AND created_at >= ? AND status IN ({_COUNTED})",  # noqa: S608
                    (group_key, cutoff),
                ):
                    window_total += Decimal(amount)
                    window_count += 1
        approvals: list[ApprovalRecord] = []
        unknown: list[str] = []
        for token in request.approval_tokens:
            row = conn.execute(
                "SELECT approval_token, approver_id, role, bound_amount_usd, bound_payee, bound_payee_account, "
                "bound_request_id, expires_at, consumed_by FROM approvals WHERE approval_token = ?",
                (token,),
            ).fetchone()
            if row is None:
                unknown.append(token)
                continue
            approvals.append(
                ApprovalRecord(
                    approval_token=row[0],
                    approver_id=row[1],
                    role=row[2],
                    bound_amount_usd=Decimal(row[3]),
                    bound_payee=row[4],
                    bound_payee_account=row[5],
                    bound_request_id=row[6],
                    expires_at=row[7],
                    consumed_by=row[8],
                )
            )
        duplicate = conn.execute("SELECT 1 FROM payments WHERE request_id = ?", (request.request_id,)).fetchone() is not None
        return LedgerSnapshot(
            revision=revision,
            as_of=as_of,
            synced_through=str(synced[0]) if synced else None,
            vendors=vendors,
            vendor_group=group,
            limits=limits,
            clearances=clearances,
            vendor_exposure_usd=exposure,
            invoice_prior_usd=invoice_total,
            invoice_prior_count=invoice_count,
            approvals=tuple(approvals),
            unknown_tokens=tuple(unknown),
            duplicate_request=duplicate,
            window_prior_usd=window_total,
            window_prior_count=window_count,
        )
