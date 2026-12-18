"""Owner-only SQLite helpers, ledger exceptions and the shared ledger base class (standard library only).

``SqliteLedgerBase`` owns what every ledger shares: the owner-only file, WAL mode, one lock, the
``BEGIN IMMEDIATE`` write transaction, the monotonic ``revision`` counter, the ``ledger_id`` and the
``synced_through`` marker. A subclass supplies its schema (``SCHEMA``, ``USER_VERSION``, ``TABLES``) and its
own reads and writes.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from ramen_foundry.core.block_store import normalize_timestamp, utc_timestamp

DEFAULT_BUSY_TIMEOUT_SECONDS = 0.25
_SIDECARS = ("-wal", "-shm", "-journal")


class LedgerError(RuntimeError):
    """The ledger could not be opened or used. Raised for an unusable path or a closed ledger."""


class StaleSnapshot(LedgerError):
    """The ledger changed after the snapshot was read; the facts the decision rests on are out of date."""


class DuplicateRequest(LedgerError):
    """A request with this ``request_id`` is already recorded."""


class ApprovalUnavailable(LedgerError):
    """An approval or single-use attestation was already used, is unknown, or was released since the snapshot."""


def normalize_key(value: str) -> str:
    """Comparison form of a name or identifier: surrounding space removed, case folded."""
    return value.strip().casefold()


def restrict(path: Path) -> None:
    """Keep the database file and its sidecars owner-only (mode 0o600)."""
    for suffix in ("", *_SIDECARS):
        target = Path(f"{path}{suffix}")
        if target.exists():
            with contextlib.suppress(OSError):  # platforms without POSIX modes
                os.chmod(target, 0o600)


def open_secure(path: Path, busy_timeout: float) -> sqlite3.Connection:
    """Create parents with 0o700 and the file with 0o600, then open it in WAL mode.

    The connection is in autocommit mode (``isolation_level=None``); callers issue ``BEGIN`` themselves.
    Lock contention fails fast (``busy_timeout``) because a store sits next to a decision.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    os.close(descriptor)
    restrict(path)
    conn = sqlite3.connect(str(path), timeout=float(busy_timeout), isolation_level=None, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def required_text(name: str, value: object) -> str:
    """A non-blank string, or ``ValueError`` naming the field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string")
    return value


class SqliteLedgerBase:
    """Shared SQLite foundation for ledger-backed gates.

    Thread-safe; several processes may share one file. ``busy_timeout`` (seconds, default 0.25) bounds a
    write's wait for another process's lock and fails fast on purpose. Every write bumps ``revision``,
    which is how a gate learns that the facts behind a decision changed before it settled.
    """

    SCHEMA: ClassVar[str] = ""
    USER_VERSION: ClassVar[int] = 1
    TABLES: ClassVar[str] = ""
    LABEL: ClassVar[str] = "ledger"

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
            raise LedgerError(f"could not open the {self.LABEL}: {type(error).__name__}: {error}") from None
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

    def __enter__(self):  # type: ignore[no-untyped-def]
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(path={str(self.path)!r})"

    def mark_synced(self, source: str, as_of: str | None = None) -> None:
        """Record that the ledger was loaded completely from ``source`` as of ``as_of`` (default: now)."""
        stamp = normalize_timestamp(as_of) if as_of else self._now()
        with self._write() as conn:
            for key, value in (("synced_through", stamp), ("synced_source", required_text("source", source))):
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    # -- internals ---------------------------------------------------------------------------
    def _now(self) -> str:
        return utc_timestamp(self._clock() if self._clock else None)

    def _require(self) -> sqlite3.Connection:
        if self._conn is None:
            raise LedgerError(f"the {self.LABEL} is closed")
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
                raise LedgerError(f"the {self.LABEL} is busy: {error}") from None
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

    @staticmethod
    def _bump(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'revision'")

    def _initialize(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > self.USER_VERSION:
                raise LedgerError(f"the {self.LABEL} has schema version {version}; this release reads {self.USER_VERSION}")
            for statement in filter(None, (part.strip() for part in self.TABLES.split(";"))):
                conn.execute(statement)
            for key, value in (("schema", self.SCHEMA), ("revision", "0")):
                conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, value))
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
            if row[0] != self.SCHEMA:
                raise LedgerError(f"the file is not a {self.LABEL} of this schema")
            row = conn.execute("SELECT value FROM meta WHERE key = 'ledger_id'").fetchone()
            if row is None:
                self._ledger_id = str(uuid.uuid4())
                conn.execute("INSERT INTO meta (key, value) VALUES ('ledger_id', ?)", (self._ledger_id,))
            else:
                try:
                    self._ledger_id = str(uuid.UUID(str(row[0])))
                except ValueError:
                    raise LedgerError(f"the {self.LABEL} has an unusable ledger_id") from None
            if version < self.USER_VERSION:
                conn.execute(f"PRAGMA user_version = {int(self.USER_VERSION)}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
