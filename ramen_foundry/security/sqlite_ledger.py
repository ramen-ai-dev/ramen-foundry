"""SQLite session taint ledger for cross-boundary provenance and egress control (stdlib only).

Built directly on :class:`~ramen_foundry.core._sqlite.SqliteLedgerBase` (0o700 directories, 0o600
WAL database, monotonic ``revision`` counter, ``BEGIN IMMEDIATE`` transactions). Stores strictly
SHA-256 digests and provenance tags, never raw secrets, URLs, emails, commands, or external text.
Importing this module never loads LangGraph or langchain-core.
"""
from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Collection
from typing import Any, Literal

from ramen_foundry.core._sqlite import (
    DuplicateRequest,
    LedgerError,
    SqliteLedgerBase,
    StaleSnapshot,
    normalize_key as key_of,
    required_text as _required,
)
from ramen_foundry.core.journal import digest

from .models import (
    SECURITY_TOOLS,
    EgressAllowlistRecord,
    SessionActionRecord,
    SessionActionRequest,
    SessionSnapshot,
    TaintOrigin,
    TaintRecord,
    UserIntentRecord,
    normalize_sha256,
)
from .secret_scanner import (
    extract_targets_and_hosts,
    normalize_allowlist_entry,
    normalize_host,
)

USER_VERSION = 1
SCHEMA = "ramen-foundry.session-taint-ledger/1"

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_intents (
    session_digest TEXT NOT NULL,
    target_digest TEXT NOT NULL,
    host_digest TEXT,
    tool_scope TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (session_digest, target_digest, tool_scope)
);
CREATE INDEX IF NOT EXISTS idx_intents_session ON user_intents (session_digest);
CREATE TABLE IF NOT EXISTS external_reads (
    read_id TEXT PRIMARY KEY,
    session_digest TEXT NOT NULL,
    source_digest TEXT NOT NULL,
    source_type TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    tainted_target_count INTEGER NOT NULL DEFAULT 0,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reads_session ON external_reads (session_digest);
CREATE TABLE IF NOT EXISTS tainted_targets (
    session_digest TEXT NOT NULL,
    target_digest TEXT NOT NULL,
    host_digest TEXT,
    source_digest TEXT NOT NULL,
    kind TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (session_digest, target_digest, source_digest)
);
CREATE INDEX IF NOT EXISTS idx_tainted_session ON tainted_targets (session_digest);
CREATE TABLE IF NOT EXISTS egress_allowlist (
    host_digest TEXT PRIMARY KEY,
    is_wildcard INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_actions (
    request_id TEXT PRIMARY KEY,
    session_digest TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    target_digest TEXT,
    payload_sha256 TEXT,
    taint_origin TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'executed', 'void')),
    created_at TEXT NOT NULL,
    receipt_id TEXT,
    payload_hash TEXT,
    execution_ref TEXT,
    shadow_override INTEGER NOT NULL DEFAULT 0
);
"""

_ACTION_COLS = (
    "request_id, session_digest, tool_name, target_digest, payload_sha256, taint_origin, status, "
    "created_at, receipt_id, payload_hash, execution_ref, shadow_override"
)
_READ_COLS = (
    "read_id, session_digest, source_digest, source_type, content_sha256, tainted_target_count, recorded_at"
)


def _id_digest(name: str, value: str) -> str:
    return digest(key_of(_required(name, value)))


def _action_row(row: tuple[Any, ...]) -> SessionActionRecord:
    return SessionActionRecord(
        request_id=row[0],
        session_digest=row[1],
        tool_name=row[2],
        target_digest=row[3],
        payload_sha256=row[4],
        taint_origin=row[5],
        status=row[6],
        created_at=row[7],
        receipt_id=row[8],
        payload_hash=row[9],
        execution_ref=row[10],
        shadow_override=bool(row[11]),
    )


def _read_row(row: tuple[Any, ...]) -> TaintRecord:
    return TaintRecord(
        read_id=row[0],
        session_digest=row[1],
        source_digest=row[2],
        source_type=row[3],
        content_sha256=row[4],
        tainted_target_count=int(row[5]),
        recorded_at=row[6],
    )


class SqliteSessionTaintLedger(SqliteLedgerBase):
    """A :class:`~ramen_foundry.security.ledger.SessionTaintLedger` backed by one owner-only SQLite file."""

    SCHEMA = SCHEMA
    USER_VERSION = USER_VERSION
    TABLES = _TABLES
    LABEL = "session taint ledger"

    # -- allowlist & provenance writes ------------------------------------------------------
    def put_egress_allowlist(
        self,
        host_pattern: str,
        *,
        active: bool = True,
    ) -> EgressAllowlistRecord:
        """Register an exact hostname, IP literal, or ``*.domain`` suffix as a SHA-256 digest."""
        if not isinstance(active, bool):
            raise ValueError("active must be True or False")
        canonical, is_wildcard = normalize_allowlist_entry(host_pattern)
        host_digest = digest(canonical)
        now = self._now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO egress_allowlist (host_digest, is_wildcard, active, added_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(host_digest) DO UPDATE SET is_wildcard = excluded.is_wildcard, "
                "active = excluded.active, added_at = excluded.added_at",
                (host_digest, 1 if is_wildcard else 0, 1 if active else 0, now),
            )
        return EgressAllowlistRecord(
            host_digest=host_digest,
            is_wildcard=is_wildcard,
            active=active,
            added_at=now,
        )

    def put_egress_allowlists(self, host_patterns: Collection[str], *, active: bool = True) -> tuple[EgressAllowlistRecord, ...]:
        """Register multiple outbound egress host patterns atomically."""
        if isinstance(host_patterns, (str, bytes)):
            raise ValueError("host_patterns must be a collection of host strings, not one string")
        if not isinstance(active, bool):
            raise ValueError("active must be True or False")
        normalized = [normalize_allowlist_entry(item) for item in host_patterns]
        now = self._now()
        records: list[EgressAllowlistRecord] = []
        with self._write() as conn:
            for canonical, is_wildcard in normalized:
                host_digest = digest(canonical)
                conn.execute(
                    "INSERT INTO egress_allowlist (host_digest, is_wildcard, active, added_at) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(host_digest) DO UPDATE SET is_wildcard = excluded.is_wildcard, "
                    "active = excluded.active, added_at = excluded.added_at",
                    (host_digest, 1 if is_wildcard else 0, 1 if active else 0, now),
                )
                records.append(
                    EgressAllowlistRecord(
                        host_digest=host_digest,
                        is_wildcard=is_wildcard,
                        active=active,
                        added_at=now,
                    )
                )
        return tuple(records)

    def record_user_intent(
        self,
        session_id: str,
        *,
        authorized_targets: Collection[str],
        tool_scope: str = "*",
    ) -> tuple[UserIntentRecord, ...]:
        """Record trusted user-originated destination/target digests for a session."""
        if isinstance(authorized_targets, (str, bytes)):
            raise ValueError("authorized_targets must be a collection of strings, not one string")
        scope = _required("tool_scope", tool_scope).strip().lower()
        if scope != "*" and scope not in SECURITY_TOOLS:
            raise ValueError("tool_scope must be '*' or a supported security tool name")
        targets = [_required("authorized_targets item", item).strip() for item in authorized_targets]
        if not targets:
            raise ValueError("authorized_targets must contain at least one target")
        session_digest = _id_digest("session_id", session_id)
        now = self._now()
        records: list[UserIntentRecord] = []
        with self._write() as conn:
            for raw_target in targets:
                target_digest = digest(key_of(raw_target))
                norm_host = normalize_host(raw_target)
                host_digest = digest(norm_host) if norm_host is not None else None
                conn.execute(
                    "INSERT INTO user_intents (session_digest, target_digest, host_digest, tool_scope, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(session_digest, target_digest, tool_scope) DO UPDATE SET "
                    "host_digest = excluded.host_digest, recorded_at = excluded.recorded_at",
                    (session_digest, target_digest, host_digest, scope, now),
                )
                records.append(
                    UserIntentRecord(
                        session_digest=session_digest,
                        target_digest=target_digest,
                        host_digest=host_digest,
                        tool_scope=scope,
                        recorded_at=now,
                    )
                )
        return tuple(records)

    def record_external_read(
        self,
        session_id: str,
        *,
        source_id: str,
        source_type: str = "external_document",
        content: str | None = None,
        content_sha256: str | None = None,
        extracted_targets: Collection[str] = (),
    ) -> TaintRecord:
        """Record untrusted external-source ingestion using SHA-256 digests only.

        If ``content`` is supplied, URLs, emails, and hostnames are extracted in memory, hashed to
        SHA-256 digests, and immediately discarded. Zero raw external text is stored on disk.
        """
        if isinstance(extracted_targets, (str, bytes)):
            raise ValueError("extracted_targets must be a collection of strings, not one string")
        if content is not None and not isinstance(content, str):
            raise ValueError("content must be a string when given")
        session_digest = _id_digest("session_id", session_id)
        source_digest = _id_digest("source_id", source_id)
        clean_type = _required("source_type", source_type).strip().lower()
        if content_sha256 is not None:
            c_hash = normalize_sha256("content_sha256", content_sha256)
        elif content is not None:
            c_hash = digest(content)
        else:
            c_hash = digest(f"source:{source_digest}")

        tainted_items: list[tuple[str, str | None, str]] = []
        seen_t_digests: set[str] = set()

        def _collect(raw: str, kind: str) -> None:
            cleaned = raw.strip()
            if not cleaned:
                return
            t_dig = digest(key_of(cleaned))
            if t_dig in seen_t_digests:
                return
            seen_t_digests.add(t_dig)
            norm_host = normalize_host(cleaned)
            h_dig = digest(norm_host) if norm_host is not None else None
            tainted_items.append((t_dig, h_dig, kind))

        if content:
            auto_targets, auto_hosts = extract_targets_and_hosts(content)
            for item in auto_targets:
                _collect(item, "extracted_uri_or_email")
            for host in auto_hosts:
                _collect(host, "extracted_host")
        for item in extracted_targets:
            _collect(_required("extracted_targets item", item), "explicit_tainted_target")

        read_id = str(uuid.uuid4())
        now = self._now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO external_reads (read_id, session_digest, source_digest, source_type, "
                "content_sha256, tainted_target_count, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (read_id, session_digest, source_digest, clean_type, c_hash, len(tainted_items), now),
            )
            for t_dig, h_dig, kind in tainted_items:
                conn.execute(
                    "INSERT INTO tainted_targets (session_digest, target_digest, host_digest, source_digest, kind, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(session_digest, target_digest, source_digest) DO UPDATE SET "
                    "host_digest = excluded.host_digest, kind = excluded.kind, recorded_at = excluded.recorded_at",
                    (session_digest, t_dig, h_dig, source_digest, kind, now),
                )
        return TaintRecord(
            read_id=read_id,
            session_digest=session_digest,
            source_digest=source_digest,
            source_type=clean_type,
            content_sha256=c_hash,
            tainted_target_count=len(tainted_items),
            recorded_at=now,
        )

    # -- reads ------------------------------------------------------------------------------
    def get_session_action(self, request_id: str) -> SessionActionRecord | None:
        with self._lock:
            row = self._require().execute(
                f"SELECT {_ACTION_COLS} FROM session_actions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return _action_row(row) if row else None

    def session_actions(self) -> list[SessionActionRecord]:
        with self._lock:
            rows = self._require().execute(
                f"SELECT {_ACTION_COLS} FROM session_actions ORDER BY created_at, rowid"
            ).fetchall()
        return [_action_row(row) for row in rows]

    def external_reads(self, session_id: str) -> list[TaintRecord]:
        session_digest = _id_digest("session_id", session_id)
        with self._lock:
            rows = self._require().execute(
                f"SELECT {_READ_COLS} FROM external_reads WHERE session_digest = ? ORDER BY recorded_at, rowid",
                (session_digest,),
            ).fetchall()
        return [_read_row(row) for row in rows]

    # -- snapshots & two-phase commits ------------------------------------------------------
    def session_snapshot(self, request: SessionActionRequest) -> SessionSnapshot:
        session_digest = _id_digest("session_id", request.session_id)
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN")
            try:
                revision = self._revision(conn)
                synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_through'").fetchone()
                duplicate = (
                    conn.execute(
                        "SELECT 1 FROM session_actions WHERE request_id = ?",
                        (request.request_id,),
                    ).fetchone()
                    is not None
                )
                intent_rows = conn.execute(
                    "SELECT target_digest, host_digest FROM user_intents "
                    "WHERE session_digest = ? AND tool_scope IN ('*', ?)",
                    (session_digest, request.tool_name),
                ).fetchall()
                auth_targets = frozenset(str(row[0]) for row in intent_rows)
                auth_hosts = frozenset(str(row[1]) for row in intent_rows if row[1] is not None)

                read_rows = conn.execute(
                    "SELECT source_type FROM external_reads WHERE session_digest = ?",
                    (session_digest,),
                ).fetchall()
                untrusted_count = len(read_rows)
                untrusted_types = tuple(sorted({str(row[0]) for row in read_rows}))

                taint_rows = conn.execute(
                    "SELECT target_digest, host_digest FROM tainted_targets WHERE session_digest = ?",
                    (session_digest,),
                ).fetchall()
                tainted_targets = frozenset(str(row[0]) for row in taint_rows)
                tainted_hosts = frozenset(str(row[1]) for row in taint_rows if row[1] is not None)

                allow_rows = conn.execute(
                    "SELECT host_digest, is_wildcard FROM egress_allowlist WHERE active = 1"
                ).fetchall()
                exact_hosts = frozenset(str(row[0]) for row in allow_rows if not row[1])
                wild_hosts = frozenset(str(row[0]) for row in allow_rows if row[1])

                snapshot = SessionSnapshot(
                    revision=revision,
                    as_of=self._now(),
                    synced_through=str(synced[0]) if synced else None,
                    duplicate_request=duplicate,
                    session_digest=session_digest,
                    authorized_target_digests=auth_targets,
                    authorized_host_digests=auth_hosts,
                    untrusted_source_count=untrusted_count,
                    untrusted_source_types=untrusted_types,
                    tainted_target_digests=tainted_targets,
                    tainted_host_digests=tainted_hosts,
                    allowed_exact_host_digests=exact_hosts,
                    allowed_wildcard_host_digests=wild_hosts,
                )
            finally:
                conn.execute("ROLLBACK")
        return snapshot

    def reserve_session_action(
        self,
        request: SessionActionRequest,
        snapshot: SessionSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        payload_sha256: str | None,
        taint_origin: TaintOrigin,
        shadow_override: bool = False,
    ) -> SessionActionRecord:
        target_digest = _id_digest("target", request.target) if request.target is not None else None
        with self._write(bump=False) as conn:
            if self._revision(conn) != snapshot.revision:
                raise StaleSnapshot("the session taint ledger changed after the snapshot was read")
            now = self._now()
            try:
                conn.execute(
                    "INSERT INTO session_actions (request_id, session_digest, tool_name, target_digest, "
                    "payload_sha256, taint_origin, status, created_at, receipt_id, payload_hash, shadow_override) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        request.request_id,
                        snapshot.session_digest,
                        request.tool_name,
                        target_digest,
                        payload_sha256,
                        taint_origin,
                        now,
                        receipt_id,
                        payload_hash,
                        1 if shadow_override else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                raise DuplicateRequest("a session action with this request_id is already recorded") from None
            self._bump(conn)
            row = conn.execute(
                f"SELECT {_ACTION_COLS} FROM session_actions WHERE request_id = ?",
                (request.request_id,),
            ).fetchone()
        return _action_row(row)

    def finalize_session_action(
        self,
        request_id: str,
        *,
        status: Literal["executed", "void"],
        execution_ref: str | None = None,
    ) -> SessionActionRecord:
        if status not in ("executed", "void"):
            raise ValueError("status must be 'executed' or 'void'")
        with self._write() as conn:
            row = conn.execute(
                f"SELECT {_ACTION_COLS} FROM session_actions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                raise LedgerError("no such session action")
            if _action_row(row).status != "pending":
                raise LedgerError("only a pending session action can be finalized")
            conn.execute(
                "UPDATE session_actions SET status = ?, execution_ref = ? WHERE request_id = ?",
                (status, execution_ref, request_id),
            )
            updated = conn.execute(
                f"SELECT {_ACTION_COLS} FROM session_actions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return _action_row(updated)
