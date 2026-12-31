"""State-bound SQLite checkpoint store (0o700 dir / 0o600 WAL) for BrainHarness.

Stores digests and receipt identifiers only (never raw arguments, secrets, or customer PII).
Importing this module does not load LangGraph.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .contracts import RunCheckpoint

_SIDECARS = ("-wal", "-shm", "-journal")


def _ensure_parent_dir(parent: Path) -> None:
    """Create missing parent directories with owner-only 0o700 permissions."""
    missing: list[Path] = []
    cursor = parent
    while not cursor.exists():
        missing.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(directory, 0o700)


class SqliteCheckpointStore:
    """Persists ``(state_hash, action_hash, receipt_id)`` digests with owner-only file modes."""

    def __init__(self, path: str | os.PathLike[str], *, timeout: float = 2.0) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        _ensure_parent_dir(self.path.parent)
        self._conn = sqlite3.connect(
            self.path,
            timeout=timeout,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_checkpoints (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    state_hash TEXT NOT NULL,
                    action_hash TEXT NOT NULL,
                    receipt_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_run_checkpoints_action
                ON run_checkpoints (run_id, action_hash)
                """
            )
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._restrict_files()

    def _restrict_files(self) -> None:
        if self.path.exists():
            with contextlib.suppress(OSError):
                os.chmod(self.path, 0o600)
        for suffix in _SIDECARS:
            sidecar = Path(f"{self.path}{suffix}")
            if sidecar.exists():
                with contextlib.suppress(OSError):
                    os.chmod(sidecar, 0o600)

    def record(
        self,
        run_id: str,
        state_hash: str,
        action_hash: str,
        receipt_id: str,
    ) -> RunCheckpoint:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) FROM run_checkpoints WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                next_seq = int(row[0]) + 1 if row is not None else 1
                ts = datetime.now(timezone.utc).isoformat()
                self._conn.execute(
                    "INSERT INTO run_checkpoints (run_id, seq, state_hash, action_hash, receipt_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, next_seq, state_hash, action_hash, receipt_id, ts),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._restrict_files()
        return RunCheckpoint(
            run_id=run_id,
            seq=next_seq,
            state_hash=state_hash,
            action_hash=action_hash,
            receipt_id=receipt_id,
            created_at=ts,
        )

    def list_for_run(self, run_id: str) -> list[RunCheckpoint]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, seq, state_hash, action_hash, receipt_id, created_at "
                "FROM run_checkpoints WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        return [RunCheckpoint(*r) for r in rows]

    def has_executed(self, run_id: str, action_hash: str) -> bool:
        if not isinstance(action_hash, str) or not action_hash.strip():
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM run_checkpoints WHERE run_id = ? AND action_hash = ? LIMIT 1",
                (run_id, action_hash),
            ).fetchone()
        return row is not None

    def get_checkpoint(self, run_id: str, action_hash: str) -> RunCheckpoint | None:
        if not isinstance(action_hash, str) or not action_hash.strip():
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT run_id, seq, state_hash, action_hash, receipt_id, created_at "
                "FROM run_checkpoints WHERE run_id = ? AND action_hash = ? ORDER BY seq ASC LIMIT 1",
                (run_id, action_hash),
            ).fetchone()
        return RunCheckpoint(*row) if row is not None else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SqliteCheckpointStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SqliteCheckpointStore(path={str(self.path)!r})"


__all__ = ["SqliteCheckpointStore"]
