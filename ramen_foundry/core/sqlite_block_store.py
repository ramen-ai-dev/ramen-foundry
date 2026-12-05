"""SQLite block candidate store: one row per distinct block, merged by fingerprint and similarity.

Standard library only. The database file is created with mode ``0o600`` (its WAL and shared-memory
files follow it) and new directories with ``0o700``. Column and export field names match the ramen ai
``block-candidates`` ingestion contract. Scrubbed argument values are stored verbatim; keep the file
on storage with matching access controls.

Importing this module does not load LangGraph.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from .block_store import (
    DEFAULT_MAX_TEXT_BYTES,
    DEFAULT_SHINGLE_SIZE,
    DEFAULT_SIMILARITY_THRESHOLD,
    MAX_OCCURRENCE_COUNT,
    MAX_BATCH_BODY_BYTES,
    MAX_BATCH_LINES,
    NORMALIZER_VERSION,
    SCHEMA,
    BlockObservation,
    BlockStoreError,
    PreparedBlock,
    RecordResult,
    Scrubber,
    batch_lines,
    best_match,
    cloud_problem,
    is_trial_line,
    pack_shingles,
    prepare,
    scrub_for_storage,
    unpack_shingles,
    utc_timestamp,
    validate_threshold,
)
from .scrub import scrub

USER_VERSION = 2
DEFAULT_MAX_CANDIDATES = 10_000
DEFAULT_MAX_BUCKET_SCAN = 64
# Short on purpose: a store lives next to a safety verdict, so lock contention must fail fast.
DEFAULT_BUSY_TIMEOUT_SECONDS = 0.25
_SIDECARS = ("-wal", "-shm", "-journal")
_PAGE_SIZE = 256

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS block_candidates (
    candidate_id TEXT PRIMARY KEY,
    block_fingerprint TEXT NOT NULL,
    bundle_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    layer INTEGER NOT NULL CHECK (layer IN (1, 2)),
    argument_keys TEXT NOT NULL,
    anchor_or_finding TEXT NOT NULL,
    steering_stem TEXT NOT NULL,
    steering_directive TEXT,
    statutory_anchors TEXT NOT NULL,
    finding TEXT,
    scrubbed_evaluated_text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    shingles BLOB NOT NULL,
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    last_receipt_id TEXT,
    receipt_class TEXT,
    receipt TEXT
);
CREATE INDEX IF NOT EXISTS idx_block_fingerprint ON block_candidates (block_fingerprint, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_block_last_seen ON block_candidates (last_seen_at);
"""

_SELECT_COLUMNS = (
    "candidate_id, block_fingerprint, bundle_id, tool_name, layer, scrubbed_evaluated_text, "
    "steering_directive, statutory_anchors, finding, occurrence_count, first_seen_at, last_seen_at, "
    "receipt_class, last_receipt_id, receipt"
)


class SqliteBlockStore:
    """A :class:`~ramen_foundry.core.block_store.BlockStore` backed by one SQLite file.

    ``record`` scrubs the observation, fingerprints it, and either merges it into the candidate it
    matches (same fingerprint and an identical normalized text, or a Jaccard similarity of at least
    ``similarity_threshold``) or inserts a new candidate. The first occurrence stays the canonical
    text. At most ``max_candidates`` rows are kept; the least recently seen are evicted first.
    Thread-safe; several processes may share one file.

    ``busy_timeout`` (seconds, default 0.25) bounds how long a write waits for another process's
    lock. A timeout raises ``sqlite3.OperationalError`` from :meth:`record`; the governed nodes catch
    it, log a scrubbed warning and never let it change a verdict.

    ``store_receipts`` keeps the signed receipt of a production layer 2 block (off by default for
    privacy). ``source_id`` is a persistent uuid4 in the ``meta`` table that identifies this store to
    the cloud so a replayed export is not counted twice. Do not copy a store file to a second host
    without calling :meth:`reset_source_id` there.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
        max_bucket_scan: int = DEFAULT_MAX_BUCKET_SCAN,
        max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
        extra_secrets: Iterable[str | None] = (),
        scrubber: Scrubber = scrub,
        clock: Callable[[], datetime] | None = None,
        busy_timeout: float = DEFAULT_BUSY_TIMEOUT_SECONDS,
        store_receipts: bool = False,
    ) -> None:
        self.similarity_threshold = validate_threshold(similarity_threshold)
        if max_candidates < 1 or max_bucket_scan < 1 or shingle_size < 1 or max_text_bytes < 256:
            raise ValueError(
                "max_candidates, max_bucket_scan and shingle_size must be >= 1; max_text_bytes >= 256"
            )
        if isinstance(busy_timeout, bool) or not isinstance(busy_timeout, (int, float)) or busy_timeout < 0:
            raise ValueError("busy_timeout must be a non-negative number of seconds")
        self.max_candidates = max_candidates
        self._max_bucket_scan = max_bucket_scan
        self._max_text_bytes = max_text_bytes
        self._shingle_size = shingle_size
        self._secrets = tuple(secret for secret in extra_secrets if secret)
        self._scrubber = scrubber
        self._clock = clock
        self._store_receipts = bool(store_receipts)
        self._lock = threading.Lock()
        self.path = Path(path)
        self._source_id = ""
        self._conn: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            os.close(descriptor)
            self._restrict()
            conn = sqlite3.connect(
                str(self.path), timeout=float(busy_timeout), isolation_level=None, check_same_thread=False
            )
            self._conn = conn
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._initialize(conn)
            self._restrict()
        except (OSError, sqlite3.Error) as error:
            self._discard()
            raise BlockStoreError(
                f"could not open the block store: {type(error).__name__}: {error}"
            ) from None
        except BlockStoreError:
            self._discard()
            raise

    # -- BlockStore --------------------------------------------------------------------------

    @property
    def source_id(self) -> str:
        """The persistent uuid4 that identifies this store in cloud batches."""
        return self._source_id

    def reset_source_id(self) -> str:
        """Give this store a new ``source_id`` and return it.

        Use it on a copied store file. Counts that were already reported under the old id are
        reported again under the new one, so do not call it on the original after uploading.
        """
        fresh = str(uuid.uuid4())
        with self._lock:
            self._require().execute("UPDATE meta SET value = ? WHERE key = 'source_id'", (fresh,))
            self._source_id = fresh
        return fresh

    def record(self, observation: BlockObservation) -> RecordResult | None:
        prepared = prepare(
            observation,
            secrets=self._secrets,
            scrubber=self._scrubber,
            shingle_size=self._shingle_size,
            max_text_bytes=self._max_text_bytes,
        )
        if prepared is None:
            return None
        seen_at = prepared.observed_at or utc_timestamp(self._clock() if self._clock else None)
        with self._lock:
            conn = self._require()
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = self._merge_or_insert(conn, prepared, seen_at)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            return result

    def export_candidates(
        self,
        destination: str | os.PathLike[str] | TextIO,
        *,
        min_occurrences: int = 1,
        layer: int | None = None,
        since: datetime | None = None,
        exclude_trial: bool = False,
        include_receipts: bool = False,
    ) -> int:
        """Write candidates as JSONL, oldest first. A path destination must not exist yet.

        Lines use the ingestion contract's field names and carry no ``source_id`` (the backend takes
        it once per batch; see :meth:`export_batches`). A trial row keeps ``receipt_class: "trial"``;
        ``exclude_trial=True`` leaves trial rows out. ``include_receipts`` adds the stored signed
        receipt to layer 2 lines (it exists only for stores opened with ``store_receipts=True``).
        """
        clauses, params = self._filters(min_occurrences, layer, since)
        if exclude_trial:
            clauses.append("(receipt_class IS NULL OR receipt_class != 'trial')")
            clauses.append("(last_receipt_id IS NULL OR lower(last_receipt_id) NOT LIKE 'trial\\_%' ESCAPE '\\')")
        if isinstance(destination, (str, os.PathLike)):
            descriptor = os.open(os.fspath(destination), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                return self._export(clauses, params, handle, include_receipts)
        return self._export(clauses, params, destination, include_receipts)

    def export_batches(
        self,
        *,
        min_occurrences: int = 1,
        layer: int | None = None,
        since: datetime | None = None,
        include_receipts: bool = False,
        max_lines: int = MAX_BATCH_LINES,
        max_bytes: int = MAX_BATCH_BODY_BYTES,
        now: datetime | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield ingestion batches: ``{"schema", "source_id", "candidates"}`` (no network is used).

        Trial rows are always left out, and so is any line :func:`~.block_store.cloud_problem`
        rejects (for example a joined bundle id, a residual credential shape or a candidate older
        than 30 days), so a batch holds only lines the backend can accept. Batches stay within
        ``max_lines`` (at most 25) lines and ``max_bytes`` (at most 512 KiB) each.
        """
        clauses, params = self._filters(min_occurrences, layer, since)

        def eligible() -> Iterator[dict[str, Any]]:
            for line in self._iter_lines(clauses, params, include_receipts):
                if not is_trial_line(line) and cloud_problem(line, now=now) is None:
                    yield line

        return batch_lines(eligible(), self._source_id, max_lines=max_lines, max_bytes=max_bytes)

    def close(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                conn.close()
        self._restrict()

    # -- extras ------------------------------------------------------------------------------

    def count(self) -> int:
        """Number of stored candidates."""
        with self._lock:
            row = self._require().execute("SELECT COUNT(*) FROM block_candidates").fetchone()
        return int(row[0])

    def __enter__(self) -> SqliteBlockStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SqliteBlockStore(path={str(self.path)!r}, threshold={self.similarity_threshold})"

    # -- internals ---------------------------------------------------------------------------

    def _require(self) -> sqlite3.Connection:
        if self._conn is None:
            raise BlockStoreError("the block store is closed")
        return self._conn

    def _discard(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def _restrict(self) -> None:
        """Keep the database and its sidecar files owner-only."""
        for suffix in ("", *_SIDECARS):
            target = Path(f"{self.path}{suffix}")
            if target.exists():
                with contextlib.suppress(OSError):  # platforms without POSIX modes
                    os.chmod(target, 0o600)

    def _initialize(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > USER_VERSION:
                raise BlockStoreError(
                    f"the block store has schema version {version}; this release reads {USER_VERSION}"
                )
            self._migrate_v1(conn)
            for statement in filter(None, (part.strip() for part in _TABLES.split(";"))):
                conn.execute(statement)
            expected = {
                "shingle_size": str(self._shingle_size),
                "normalizer_version": str(NORMALIZER_VERSION),
            }
            for key, value in expected.items():
                row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
                if row is None:
                    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, value))
                elif row[0] != value:
                    raise BlockStoreError(f"the block store was created with {key}={row[0]}, not {value}")
            row = conn.execute("SELECT value FROM meta WHERE key = 'source_id'").fetchone()
            if row is None:
                self._source_id = str(uuid.uuid4())
                conn.execute("INSERT INTO meta (key, value) VALUES ('source_id', ?)", (self._source_id,))
            else:
                try:
                    self._source_id = str(uuid.UUID(str(row[0])))
                except ValueError:
                    raise BlockStoreError("the block store has an unusable source_id") from None
            if version < USER_VERSION:
                conn.execute(f"PRAGMA user_version = {USER_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _migrate_v1(conn: sqlite3.Connection) -> None:
        """Upgrade a version 1 file (``fingerprint``, ``steering``) in place, inside the caller's transaction."""
        columns = {row[1] for row in conn.execute("PRAGMA table_info(block_candidates)")}
        if not columns or "block_fingerprint" in columns:
            return
        if sqlite3.sqlite_version_info < (3, 25, 0):  # RENAME COLUMN
            raise BlockStoreError("upgrading this block store needs SQLite 3.25 or newer")
        conn.execute("ALTER TABLE block_candidates RENAME COLUMN fingerprint TO block_fingerprint")
        conn.execute("ALTER TABLE block_candidates RENAME COLUMN steering TO steering_directive")
        conn.execute("ALTER TABLE block_candidates ADD COLUMN finding TEXT")
        conn.execute("ALTER TABLE block_candidates ADD COLUMN receipt TEXT")
        # Version 1 kept the primary finding only inside anchor_or_finding. It is the finding exactly
        # when the row has no anchors; otherwise the finding was never stored and stays null.
        conn.execute("UPDATE block_candidates SET finding = anchor_or_finding WHERE statutory_anchors = '[]' AND anchor_or_finding != 'none'")

    def _merge_or_insert(self, conn: sqlite3.Connection, block: PreparedBlock, seen_at: str) -> RecordResult:
        existing = conn.execute(
            "SELECT receipt_class FROM block_candidates WHERE candidate_id = ?", (block.candidate_id,)
        ).fetchone()
        target: tuple[str, float] | None = (block.candidate_id, 1.0) if existing else None
        if target is None:
            rows = conn.execute(
                "SELECT candidate_id, text_sha256, shingles FROM block_candidates WHERE block_fingerprint = ? "
                "ORDER BY last_seen_at DESC, rowid DESC LIMIT ?",
                (block.fingerprint, self._max_bucket_scan),
            ).fetchall()
            target = best_match(
                block,
                ((row[0], row[1], unpack_shingles(row[2])) for row in rows),
                self.similarity_threshold,
            )
        receipt_json = (
            json.dumps(block.receipt, sort_keys=True, separators=(",", ":"))
            if self._store_receipts and block.receipt is not None
            else None
        )
        if target is not None:
            candidate_id, similarity = target
            current = conn.execute(
                "SELECT receipt_class FROM block_candidates WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()[0]
            # A trial observation never replaces the receipt fields of a production one.
            keep_receipt = block.receipt_id is None or (block.receipt_class == "trial" and current == "production")
            conn.execute(
                "UPDATE block_candidates SET occurrence_count = occurrence_count + 1, "
                "last_seen_at = MAX(last_seen_at, ?) WHERE candidate_id = ?",
                (seen_at, candidate_id),
            )
            if not keep_receipt:
                conn.execute(
                    "UPDATE block_candidates SET last_receipt_id = ?, receipt_class = ?, "
                    "receipt = COALESCE(?, receipt) WHERE candidate_id = ?",
                    (block.receipt_id, block.receipt_class, receipt_json, candidate_id),
                )
            count = int(
                conn.execute(
                    "SELECT occurrence_count FROM block_candidates WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()[0]
            )
            return RecordResult(candidate_id, count, False, similarity)
        conn.execute(
            "INSERT INTO block_candidates (candidate_id, block_fingerprint, bundle_id, tool_name, layer, "
            "argument_keys, anchor_or_finding, steering_stem, steering_directive, statutory_anchors, finding, "
            "scrubbed_evaluated_text, text_sha256, shingles, occurrence_count, first_seen_at, "
            "last_seen_at, last_receipt_id, receipt_class, receipt) VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)",
            (
                block.candidate_id,
                block.fingerprint,
                block.bundle_id,
                block.tool_name,
                block.layer,
                json.dumps(list(block.argument_keys)),
                block.anchor_or_finding,
                block.steering_stem,
                block.steering,
                json.dumps(list(block.statutory_anchors)),
                block.finding,
                block.text,
                block.text_sha256,
                pack_shingles(block.shingles),
                seen_at,
                seen_at,
                block.receipt_id,
                block.receipt_class,
                receipt_json,
            ),
        )
        self._evict(conn)
        return RecordResult(block.candidate_id, 1, True, None)

    def _evict(self, conn: sqlite3.Connection) -> None:
        total = int(conn.execute("SELECT COUNT(*) FROM block_candidates").fetchone()[0])
        if total > self.max_candidates:
            conn.execute(
                "DELETE FROM block_candidates WHERE candidate_id IN (SELECT candidate_id FROM block_candidates "
                "ORDER BY last_seen_at ASC, rowid ASC LIMIT ?)",
                (total - self.max_candidates,),
            )

    @staticmethod
    def _filters(min_occurrences: int, layer: int | None, since: datetime | None) -> tuple[list[str], list[Any]]:
        clauses: list[str] = ["occurrence_count >= ?"]
        params: list[Any] = [min_occurrences]
        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer)
        if since is not None:
            clauses.append("last_seen_at >= ?")
            params.append(utc_timestamp(since))
        return clauses, params

    def _line(self, row: tuple[Any, ...], include_receipt: bool) -> dict[str, Any]:
        # Scrubbing is idempotent; running it again on the way out keeps a file that was edited or
        # written by an older release from leaking.
        def clean(value: str) -> str:
            return scrub_for_storage(value, self._secrets, scrubber=self._scrubber)

        line: dict[str, Any] = {
            "schema": SCHEMA,
            "candidate_id": row[0],
            "block_fingerprint": row[1],
            "bundle_id": row[2],
            "tool_name": row[3],
            "layer": row[4],
            "scrubbed_evaluated_text": clean(row[5]),
            "steering_directive": None if row[6] is None else clean(row[6]),
            "statutory_anchors": [clean(item) for item in json.loads(row[7])],
            "finding": None if row[8] is None else clean(row[8]),
            "occurrence_count": min(int(row[9]), MAX_OCCURRENCE_COUNT),
            "first_seen_at": row[10],
            "last_seen_at": row[11],
            "normalizer_version": NORMALIZER_VERSION,
            "receipt_class": row[12],
            "last_receipt_id": row[13],
        }
        if include_receipt and row[14] and row[4] == 2:
            line["receipt"] = json.loads(row[14])
        return line

    def _query(self, clauses: list[str]) -> str:
        # The WHERE clause is assembled from the literal fragments above; every value is a parameter.
        return (
            f"SELECT {_SELECT_COLUMNS} FROM block_candidates WHERE {' AND '.join(clauses)} "  # noqa: S608
            "ORDER BY first_seen_at, candidate_id"
        )

    def _export(self, clauses: list[str], params: list[Any], handle: TextIO, include_receipts: bool) -> int:
        written = 0
        with self._lock:
            cursor = self._require().execute(self._query(clauses), params)
            while rows := cursor.fetchmany(_PAGE_SIZE):
                for row in rows:
                    handle.write(json.dumps(self._line(row, include_receipts), sort_keys=True) + "\n")
                    written += 1
        return written

    def _iter_lines(self, clauses: list[str], params: list[Any], include_receipts: bool) -> Iterator[dict[str, Any]]:
        """Read lines page by page (keyset paging), releasing the lock between pages."""
        after: tuple[str, str] | None = None
        while True:
            page_clauses = list(clauses)
            page_params = list(params)
            if after is not None:
                page_clauses.append("(first_seen_at, candidate_id) > (?, ?)")
                page_params.extend(after)
            with self._lock:
                rows = self._require().execute(
                    f"{self._query(page_clauses)} LIMIT {_PAGE_SIZE}", page_params  # noqa: S608
                ).fetchall()
            if not rows:
                return
            for row in rows:
                yield self._line(row, include_receipts)
            after = (rows[-1][10], rows[-1][0])
