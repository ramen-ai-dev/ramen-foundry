"""Dual sealed exporters: 0o600 DPO JSONL + SHA-256 manifest, and Memory Mesh seeding.

Exports strictly refuse ``trial_`` receipt identifiers as verified proof.
Importing this module does not load LangGraph or pandas.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..core.block_store import is_trial_receipt_id
from .models import (
    PairManifest,
    SeedKitEntry,
    SeedKitResult,
    VerifiedPair,
    build_manifest,
)

_SUB_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_MIN_TASK_CHARS = 16
_MAX_TASK_CHARS = 1000
_MIN_TASK_WORDS = 3


def _ensure_private_parent(parent: Path) -> None:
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


def _write_private_text(path: Path, text: str, *, overwrite: bool) -> None:
    _ensure_private_parent(path.parent)
    if not overwrite:
        descriptor = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
        finally:
            with contextlib.suppress(OSError):
                os.chmod(path, 0o600)
        return

    fd, tmp_name = tempfile.mkstemp(dir=os.fspath(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _assert_production_pair(pair: VerifiedPair) -> None:
    if is_trial_receipt_id(pair.block_receipt_id):
        raise ValueError(f"Pair {pair.pair_id!r} carries a trial_ block_receipt_id and cannot be exported.")
    if pair.allow_receipt_id is not None and is_trial_receipt_id(pair.allow_receipt_id):
        raise ValueError(f"Pair {pair.pair_id!r} carries a trial_ allow_receipt_id and cannot be exported.")


def export_dpo_jsonl(
    pairs: Sequence[VerifiedPair],
    destination: str | os.PathLike[str],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    secrets: Iterable[str | None] = (),
    overwrite: bool = False,
) -> PairManifest:
    """Write scrubbed DPO JSONL (0o600) and optional SHA-256 attested manifest sidecar."""
    for pair in pairs:
        _assert_production_pair(pair)

    keep = tuple(s for s in secrets if s)
    lines = [
        json.dumps(pair.to_dpo_record(secrets=keep), sort_keys=True, separators=(",", ":"))
        for pair in pairs
    ]
    body = ("\n".join(lines) + "\n") if lines else ""
    _write_private_text(Path(destination), body, overwrite=overwrite)

    manifest = build_manifest(pairs)
    if manifest_path is not None:
        manifest_text = manifest.model_dump_json(indent=2) + "\n"
        _write_private_text(Path(manifest_path), manifest_text, overwrite=overwrite)
    return manifest


def _normalize_task_for_mesh(prompt: str) -> str:
    collapsed = " ".join(prompt.split())
    if not _MIN_TASK_CHARS <= len(collapsed) <= _MAX_TASK_CHARS or len(collapsed.split(" ")) < _MIN_TASK_WORDS:
        raise ValueError(
            "Memory Mesh task_description must be 16-1000 characters and contain at least 3 words."
        )
    return collapsed


def seed_accelerator_kit(
    pairs: Sequence[VerifiedPair],
    memory_mesh: Any,
    *,
    sub_tenant_id: str,
    approve: bool = False,
    reason: str | None = None,
) -> SeedKitResult:
    """Seed verified recoverable pairs into MemoryMeshApi (trap -> fix -> optional approve).

    ``approve`` defaults to ``False`` (lessons stay ``pending_review``). Pass ``approve=True``
    with an admin-scoped key to call ``review_lesson(lesson_id, "approve", ...)`` for immediate
    recall activation. Unrecoverable refusal-only pairs are skipped.
    """
    if not isinstance(sub_tenant_id, str) or not _SUB_TENANT_RE.fullmatch(sub_tenant_id):
        raise ValueError(
            "sub_tenant_id must be 1-128 characters from A-Z a-z 0-9 . _ : @ -, starting with a letter or digit."
        )

    entries: list[SeedKitEntry] = []
    skipped = 0

    for pair in pairs:
        _assert_production_pair(pair)
        if not pair.recoverable:
            skipped += 1
            continue
        if (
            pair.chosen_arguments is None
            or pair.chosen_evaluated_input is None
            or pair.allow_receipt is None
        ):
            raise ValueError(
                f"Recoverable pair {pair.pair_id!r} is missing chosen_arguments, chosen_evaluated_input, or allow_receipt."
            )

        task_description = _normalize_task_for_mesh(pair.prompt)
        trap_payload: dict[str, Any] = {
            "domain": pair.domain,
            "tool": pair.tool_name,
            "task_description": task_description,
            "arguments": dict(pair.rejected_arguments),
            "evaluated_input": pair.rejected_evaluated_input,
            "receipt": pair.block_receipt.to_memory_receipt(),
        }
        if pair.violations:
            trap_payload["violations"] = [dict(item) for item in pair.violations]

        trap_res = memory_mesh.trap(trap_payload, sub_tenant_id=sub_tenant_id)
        trap_id = str(trap_res["trap"]["trap_id"])

        fix_payload: dict[str, Any] = {
            "trap_id": trap_id,
            "arguments": dict(pair.chosen_arguments),
            "evaluated_input": pair.chosen_evaluated_input,
            "receipt": pair.allow_receipt.to_memory_receipt(),
        }
        fix_res = memory_mesh.fix(fix_payload, sub_tenant_id=sub_tenant_id)
        pairing = fix_res["pairing"]
        lesson_id = str(pairing["lesson_id"])
        handle = str(pairing["handle"])
        review_status = str(pairing["review_status"])
        vector_synced: bool | None = None

        if approve and review_status != "approved":
            review_res = memory_mesh.review_lesson(
                lesson_id,
                "approve",
                sub_tenant_id=sub_tenant_id,
                reason=reason,
            )
            review_status = str(review_res["review_status"])
            raw_synced = review_res.get("vector_synced")
            vector_synced = bool(raw_synced) if isinstance(raw_synced, bool) else None

        entries.append(
            SeedKitEntry(
                pair_id=pair.pair_id,
                seed_id=pair.seed_id,
                trap_id=trap_id,
                lesson_id=lesson_id,
                handle=handle,
                review_status=review_status,
                vector_synced=vector_synced,
            )
        )

    return SeedKitResult(
        sub_tenant_id=sub_tenant_id,
        seeded=tuple(entries),
        skipped_unrecoverable=skipped,
    )


__all__ = ["export_dpo_jsonl", "seed_accelerator_kit"]
