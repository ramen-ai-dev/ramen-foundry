"""The legal ledger contract: system-of-record facts for legal-workflow governance gates.

Standard library only. Implementations persist only SHA-256 digests for client, matter, counterparty,
assignee, and destination identifiers — never raw privileged matter text.
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from ramen_foundry.core._sqlite import ApprovalUnavailable, DuplicateRequest, LedgerError, StaleSnapshot

from .models import (
    BindingActionRecord,
    BindingActionRequest,
    BindingActionSnapshot,
    LegalFilingRecord,
    LegalFilingRequest,
    LegalFilingSnapshot,
    MatterDataRecord,
    MatterDataRequest,
    MatterDataSnapshot,
)


@runtime_checkable
class LegalLedger(Protocol):
    """Read consistent snapshots and perform atomic two-phase reserve/finalize for legal governance gates."""

    def legal_filing_snapshot(
        self,
        request: LegalFilingRequest,
        *,
        token_jti: str | None = None,
        counsel_id: str | None = None,
    ) -> LegalFilingSnapshot: ...

    def reserve_legal_filing(
        self,
        request: LegalFilingRequest,
        snapshot: LegalFilingSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token_jti: str | None,
        shadow_override: bool = False,
    ) -> LegalFilingRecord: ...

    def finalize_legal_filing(
        self,
        request_id: str,
        *,
        status: Literal["submitted", "void"],
        execution_ref: str | None = None,
    ) -> LegalFilingRecord: ...

    def matter_data_snapshot(
        self,
        request: MatterDataRequest,
        *,
        counsel_token_jti: str | None = None,
        counsel_id: str | None = None,
    ) -> MatterDataSnapshot: ...

    def reserve_matter_data(
        self,
        request: MatterDataRequest,
        snapshot: MatterDataSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        payload_sha256: str | None,
        consume_counsel_jti: str | None = None,
        shadow_override: bool = False,
    ) -> MatterDataRecord: ...

    def finalize_matter_data(
        self,
        request_id: str,
        *,
        status: Literal["completed", "void"],
        execution_ref: str | None = None,
    ) -> MatterDataRecord: ...

    def binding_action_snapshot(
        self,
        request: BindingActionRequest,
        *,
        counsel_token_jti: str | None = None,
        counsel_id: str | None = None,
        client_token_jti: str | None = None,
        signatory_id: str | None = None,
    ) -> BindingActionSnapshot: ...

    def reserve_binding_action(
        self,
        request: BindingActionRequest,
        snapshot: BindingActionSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_counsel_jti: str | None = None,
        consume_client_jti: str | None = None,
        shadow_override: bool = False,
    ) -> BindingActionRecord: ...

    def finalize_binding_action(
        self,
        request_id: str,
        *,
        status: Literal["executed", "void"],
        execution_ref: str | None = None,
    ) -> BindingActionRecord: ...

    def close(self) -> None: ...


__all__ = [
    "ApprovalUnavailable",
    "DuplicateRequest",
    "LedgerError",
    "LegalLedger",
    "StaleSnapshot",
]
