"""Owner-only SQLite helpers shared by the fintech stores (standard library only)."""
from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

DEFAULT_BUSY_TIMEOUT_SECONDS = 0.25
_SIDECARS = ("-wal", "-shm", "-journal")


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
    Lock contention fails fast (``busy_timeout``) because a store sits next to a payment decision.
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
