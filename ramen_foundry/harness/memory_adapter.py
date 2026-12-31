"""MemoryPort adapter wiring SqliteBlockStore and optional ramen-ai-core MemoryMeshApi.

Scrubs credentials before writing to BlockStore and ensures recalled lessons remain
procedural only — never copying entity, account, or PII values into arguments.
Importing this module does not load LangGraph.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from ..core.block_store import BlockObservation, BlockStore, scrub_for_storage
from ..core.scrub import REDACTED, scrub
from ..security.secret_scanner import redact_secrets
from .contracts import PolicyDecision, ProposedAction

_PII_RE = re.compile(
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b|\b\d{8,16}\b)"
)


def _sanitize_lesson(text: str, secrets: Sequence[str], *, limit: int = 180) -> str:
    cleaned = redact_secrets(scrub(text, secrets))
    cleaned = _PII_RE.sub(REDACTED, cleaned)
    return " ".join(cleaned.split())[:limit]


class FoundryMemoryPort:
    """``MemoryPort`` backed by ``SqliteBlockStore`` and optional ``MemoryMeshApi``."""

    def __init__(
        self,
        block_store: BlockStore,
        *,
        bundle_id: str = "default",
        domain: str = "general",
        memory_mesh: Any | None = None,
        sub_tenant_id: str | None = None,
        secrets: Iterable[str | None] = (),
        store_argument_values: bool = False,
    ) -> None:
        self._block_store = block_store
        self._bundle_id = bundle_id
        self._domain = domain
        self._memory_mesh = memory_mesh
        self._sub_tenant_id = sub_tenant_id
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)
        self._store_argument_values = store_argument_values

    def record_block(self, action: ProposedAction, decision: PolicyDecision) -> None:
        """Record a blocked Layer 1 or Layer 2 decision after scrubbing secrets and PII."""
        if decision.allowed or decision.layer not in (1, 2):
            return

        if self._store_argument_values:
            raw_payload: dict[str, Any] = {
                "tool": action.action_type,
                "object_id": action.object_id,
                "arguments": action.arguments,
            }
        else:
            raw_payload = {
                "tool": action.action_type,
                "argument_keys": sorted(action.arguments.keys()),
            }

        scrubbed_text = scrub_for_storage(json.dumps(raw_payload, sort_keys=True, default=str), self._secrets)
        scrubbed_text = _PII_RE.sub(REDACTED, redact_secrets(scrubbed_text))

        steering = _sanitize_lesson(decision.steering, self._secrets, limit=500) if decision.steering else None
        receipt_id = decision.receipt.receipt_id if decision.receipt is not None else None
        raw_receipt: Mapping[str, str] | None = None
        if decision.receipt is not None and isinstance(decision.receipt.raw, Mapping):
            candidate = {
                k: str(v)
                for k, v in decision.receipt.raw.items()
                if k in ("kid", "signature", "canonical_payload") and isinstance(v, str)
            }
            if len(candidate) == 3:
                raw_receipt = candidate

        bundle = (
            decision.receipt.bundle_id
            if decision.receipt is not None and decision.receipt.bundle_id
            else self._bundle_id
        )

        self._block_store.record(
            BlockObservation(
                bundle_id=bundle,
                tool_name=action.action_type,
                layer=decision.layer,
                evaluated_text=scrubbed_text,
                verdict="BLOCK",
                steering=steering,
                finding=decision.code or None,
                receipt_id=receipt_id,
                receipt=raw_receipt,
            )
        )

    def recall(self, domain_query: str, *, limit: int = 3) -> Sequence[str]:
        """Return scrubbed, procedural-only steering lessons (never argument/PII values)."""
        if limit <= 0:
            return ()

        lessons: list[str] = []
        seen: set[str] = set()

        def _add(raw_directive: object) -> None:
            if not isinstance(raw_directive, str) or not raw_directive.strip():
                return
            cleaned = _sanitize_lesson(raw_directive, self._secrets)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                lessons.append(cleaned)

        if self._memory_mesh is not None and self._sub_tenant_id:
            query_text = _sanitize_lesson(domain_query, self._secrets, limit=500)
            result = self._memory_mesh.recall(
                {
                    "domain": self._domain,
                    "tool": "*",
                    "task_description": query_text,
                    "arguments": {},
                },
                sub_tenant_id=self._sub_tenant_id,
            )
            if isinstance(result, Mapping) and result.get("match") and isinstance(result.get("lesson"), Mapping):
                # Procedural directive only — never copy compliant_arguments or entity values.
                _add(result["lesson"].get("steering_directive"))

        if len(lessons) < limit:
            buf = io.StringIO()
            self._block_store.export_candidates(buf)
            for line in buf.getvalue().splitlines():
                if len(lessons) >= limit:
                    break
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                _add(record.get("steering_directive"))

        return tuple(lessons[:limit])

    def flush_batches(
        self,
        *,
        min_occurrences: int = 1,
        layer: int | None = None,
        since: datetime | None = None,
        include_receipts: bool = False,
    ) -> Mapping[str, Any]:
        """Upload local ``SqliteBlockStore.export_batches()`` via ``MemoryMeshApi.ingest_block_batches``."""
        if self._memory_mesh is None or not self._sub_tenant_id:
            raise ValueError("flush_batches requires both memory_mesh and sub_tenant_id")
        export_batches = getattr(self._block_store, "export_batches", None)
        if export_batches is None:
            raise TypeError("block_store does not implement export_batches()")
        batches = export_batches(
            min_occurrences=min_occurrences,
            layer=layer,
            since=since,
            include_receipts=include_receipts,
        )
        return self._memory_mesh.ingest_block_batches(batches, sub_tenant_id=self._sub_tenant_id)


__all__ = ["FoundryMemoryPort"]
