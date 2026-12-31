"""Tamper-evident decision journal: an append-only JSONL file with a SHA-256 hash chain.

Each entry carries ``seq``, ``prev_hash`` and ``entry_hash``. ``entry_hash`` is the SHA-256 of the entry's
canonical JSON (sorted keys, compact separators) without the ``entry_hash`` field, and ``prev_hash`` is the
previous entry's ``entry_hash`` (the first entry chains to :data:`GENESIS_HASH`). Editing, deleting,
inserting or reordering an entry breaks the chain. Cutting entries off the end cannot be seen from the
file alone, so :func:`verify_journal` also accepts the head hash and entry count you recorded elsewhere.

The journal holds decisions and digests, never tool arguments, secrets or executor output. Standard
library only; ``verify_journal`` needs nothing else, so an auditor can run it on a copy of the file::

    python -m ramen_foundry.core.journal verify journal.jsonl [--head HASH] [--count N]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ramen_foundry.core.block_store import utc_timestamp

try:  # POSIX advisory locks make several writer processes safe; elsewhere a thread lock is used.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

SCHEMA = "ramen-foundry.fintech-journal/1"
GENESIS_HASH = hashlib.sha256(SCHEMA.encode("utf-8")).hexdigest()
RESERVED_FIELDS = frozenset({"schema", "seq", "ts", "prev_hash", "entry_hash"})
_TAIL_BLOCK = 8192
_O_BINARY = getattr(os, "O_BINARY", 0)


class JournalError(RuntimeError):
    """The journal could not be written or its tail could not be read. Callers fail closed."""


def canonical_json(value: Any) -> str:
    """Deterministic JSON used for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def entry_hash(entry: Mapping[str, Any]) -> str:
    """The hash an entry must carry: SHA-256 of its canonical JSON without ``entry_hash``."""
    body = {key: value for key, value in entry.items() if key != "entry_hash"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def digest(value: str) -> str:
    """SHA-256 hex of ``value``: how the journal refers to a value it must not store."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@runtime_checkable
class DecisionJournal(Protocol):
    """Where decisions are recorded. ``append`` raises :class:`JournalError` when it cannot write."""

    def append(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        """Chain ``fields`` into a new entry and return the full entry."""
        ...

    def entries(self) -> Iterator[dict[str, Any]]: ...

    def head(self) -> tuple[int, str]:
        """``(entry count, head hash)``."""
        ...


def _link(fields: Mapping[str, Any], seq: int, prev: str, ts: str) -> dict[str, Any]:
    clash = sorted(set(fields) & RESERVED_FIELDS)
    if clash:
        raise JournalError(f"journal fields may not use reserved names: {', '.join(clash)}")
    entry: dict[str, Any] = {"schema": SCHEMA, "seq": seq, "ts": ts, "prev_hash": prev, **fields}
    try:
        entry["entry_hash"] = entry_hash(entry)
    except (TypeError, ValueError) as error:
        raise JournalError(f"journal fields must be JSON-safe: {error}") from None
    return entry


class MemoryDecisionJournal:
    """An in-memory journal for tests and short-lived tools."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []

    def append(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            prev = self._entries[-1]["entry_hash"] if self._entries else GENESIS_HASH
            entry = _link(fields, len(self._entries) + 1, prev, utc_timestamp(self._clock() if self._clock else None))
            self._entries.append(entry)
            return dict(entry)

    def entries(self) -> Iterator[dict[str, Any]]:
        with self._lock:
            snapshot = [dict(entry) for entry in self._entries]
        return iter(snapshot)

    def head(self) -> tuple[int, str]:
        with self._lock:
            return len(self._entries), (self._entries[-1]["entry_hash"] if self._entries else GENESIS_HASH)


class JsonlDecisionJournal:
    """An append-only JSONL file (mode ``0o600``, parent directories ``0o700``), fsynced per entry."""

    def __init__(self, path: str | os.PathLike[str], clock: Callable[[], datetime] | None = None) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.close(os.open(self.path, os.O_RDWR | os.O_CREAT | _O_BINARY, 0o600))
            with contextlib.suppress(OSError):
                os.chmod(self.path, 0o600)
        except OSError as error:
            raise JournalError(f"could not open the journal: {type(error).__name__}: {error}") from None

    def append(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        try:
            with self._lock:
                descriptor = os.open(self.path, os.O_RDWR | os.O_APPEND | _O_BINARY)
                try:
                    if fcntl is not None:
                        fcntl.flock(descriptor, fcntl.LOCK_EX)
                    count, prev = self._tail(descriptor)
                    entry = _link(fields, count + 1, prev, utc_timestamp(self._clock() if self._clock else None))
                    os.write(descriptor, (canonical_json(entry) + "\n").encode("utf-8"))
                    os.fsync(descriptor)
                    return entry
                finally:
                    os.close(descriptor)  # closing releases the advisory lock
        except OSError as error:
            raise JournalError(f"could not write the journal: {type(error).__name__}: {error}") from None

    def entries(self) -> Iterator[dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise JournalError(f"could not read the journal: {type(error).__name__}: {error}") from None
        return iter([json.loads(line) for line in lines if line.strip()])

    def head(self) -> tuple[int, str]:
        try:
            descriptor = os.open(self.path, os.O_RDONLY | _O_BINARY)
        except OSError as error:
            raise JournalError(f"could not read the journal: {type(error).__name__}: {error}") from None
        try:
            return self._tail(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _tail(descriptor: int) -> tuple[int, str]:
        """``(seq, entry_hash)`` of the last entry, read from the end of the file."""
        size = os.lseek(descriptor, 0, os.SEEK_END)
        if size == 0:
            return 0, GENESIS_HASH
        data = b""
        position = size
        while position > 0 and data.count(b"\n") < 2:
            step = min(_TAIL_BLOCK, position)
            position -= step
            os.lseek(descriptor, position, os.SEEK_SET)
            data = os.read(descriptor, step) + data
        lines = [line for line in data.split(b"\n") if line.strip()]
        if not lines:
            return 0, GENESIS_HASH
        try:
            last = json.loads(lines[-1])
            seq, tip = int(last["seq"]), str(last["entry_hash"])
        except (ValueError, KeyError, TypeError):
            raise JournalError("the journal tail is not a valid entry") from None
        if entry_hash(last) != tip:
            raise JournalError("the journal tail does not match its hash")
        return seq, tip


@dataclass(frozen=True)
class JournalVerification:
    """The result of checking a chain. ``bad_seq`` is the first entry that fails, when there is one."""

    ok: bool
    count: int
    head: str
    bad_seq: int | None = None
    problem: str | None = None


def verify_journal(
    source: str | os.PathLike[str] | Iterable[str],
    *,
    expected_head: str | None = None,
    expected_count: int | None = None,
) -> JournalVerification:
    """Check every link of a journal file (or an iterable of JSONL lines). Never raises on bad content."""
    try:
        if isinstance(source, (str, os.PathLike)):
            lines: Sequence[str] = Path(source).read_text(encoding="utf-8").splitlines()
        else:
            lines = list(source)
    except (OSError, UnicodeDecodeError) as error:
        return JournalVerification(False, 0, GENESIS_HASH, None, f"could not read the journal: {type(error).__name__}")
    prev, count = GENESIS_HASH, 0
    for line in lines:
        if not line.strip():
            continue
        number = count + 1
        try:
            entry = json.loads(line)
        except ValueError:
            return JournalVerification(False, count, prev, number, "entry is not valid JSON")
        if not isinstance(entry, dict):
            return JournalVerification(False, count, prev, number, "entry is not an object")
        if entry.get("schema") != SCHEMA:
            return JournalVerification(False, count, prev, number, "entry has an unknown schema")
        if entry.get("seq") != number or isinstance(entry.get("seq"), bool):
            return JournalVerification(False, count, prev, number, "entry sequence is out of order")
        if entry.get("prev_hash") != prev:
            return JournalVerification(False, count, prev, number, "entry does not chain to the previous entry")
        try:
            expected = entry_hash(entry)
        except (TypeError, ValueError):
            return JournalVerification(False, count, prev, number, "entry cannot be hashed")
        if entry.get("entry_hash") != expected:
            return JournalVerification(False, count, prev, number, "entry hash does not match its content")
        prev, count = expected, number
    if expected_count is not None and count != expected_count:
        return JournalVerification(False, count, prev, None, f"expected {expected_count} entries, found {count}")
    if expected_head is not None and prev != expected_head:
        return JournalVerification(False, count, prev, None, "the head hash differs from the expected head")
    return JournalVerification(True, count, prev)


def main(argv: Sequence[str] | None = None, *, prog: str = "python -m ramen_foundry.core.journal") -> int:
    parser = argparse.ArgumentParser(prog=prog, description="Verify a decision journal.")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="check the hash chain of a journal file")
    verify.add_argument("path")
    verify.add_argument("--head", help="the head hash recorded elsewhere")
    verify.add_argument("--count", type=int, help="the entry count recorded elsewhere")
    arguments = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    result = verify_journal(arguments.path, expected_head=arguments.head, expected_count=arguments.count)
    if result.ok:
        print(f"OK: {result.count} entries, head {result.head}")
        return 0
    where = f" at entry {result.bad_seq}" if result.bad_seq else ""
    print(f"FAILED{where}: {result.problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
