"""Session taint ledger protocol for cross-boundary provenance tracking (standard library only).

Implementations persist only SHA-256 digests and provenance tags, never raw secrets, tokens,
private keys, or raw external document text.
"""
from __future__ import annotations

from collections.abc import Collection
from typing import Literal, Protocol, runtime_checkable

from ramen_foundry.core._sqlite import ApprovalUnavailable, DuplicateRequest, LedgerError, StaleSnapshot

from .models import (
    EgressAllowlistRecord,
    SessionActionRecord,
    SessionActionRequest,
    SessionSnapshot,
    TaintOrigin,
    TaintRecord,
    UserIntentRecord,
)


@runtime_checkable
class SessionTaintLedger(Protocol):
    """Track per-session trusted user intent, untrusted external reads, egress allowlists, and actions."""

    def record_user_intent(
        self,
        session_id: str,
        *,
        authorized_targets: Collection[str],
        tool_scope: str = "*",
    ) -> tuple[UserIntentRecord, ...]: ...

    def record_external_read(
        self,
        session_id: str,
        *,
        source_id: str,
        source_type: str = "external_document",
        content: str | None = None,
        content_sha256: str | None = None,
        extracted_targets: Collection[str] = (),
    ) -> TaintRecord: ...

    def put_egress_allowlist(
        self,
        host_pattern: str,
        *,
        active: bool = True,
    ) -> EgressAllowlistRecord: ...

    def session_snapshot(self, request: SessionActionRequest) -> SessionSnapshot: ...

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
    ) -> SessionActionRecord: ...

    def finalize_session_action(
        self,
        request_id: str,
        *,
        status: Literal["executed", "void"],
        execution_ref: str | None = None,
    ) -> SessionActionRecord: ...

    def close(self) -> None: ...


__all__ = [
    "ApprovalUnavailable",
    "DuplicateRequest",
    "LedgerError",
    "SessionTaintLedger",
    "StaleSnapshot",
]
