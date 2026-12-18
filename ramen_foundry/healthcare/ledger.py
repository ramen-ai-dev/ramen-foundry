"""The healthcare ledger contract: system-of-record facts for healthcare operational governance gates.

Standard library only. Implementations store only SHA-256 digests for subject and recipient identifiers
and SHA-256 checksums for clinical-source artifacts — never raw PHI or clinical chart bodies.
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from ramen_foundry.core._sqlite import ApprovalUnavailable, DuplicateRequest, LedgerError, StaleSnapshot

from .models import (
    AllocationRecord,
    AllocationRequest,
    AllocationSnapshot,
    DataExchangeRecord,
    DataExchangeRequest,
    DataExchangeSnapshot,
    PriorAuthRecord,
    PriorAuthRequest,
    PriorAuthSnapshot,
)


@runtime_checkable
class HealthcareLedger(Protocol):
    """Read consistent snapshots and perform two-phase reserve/finalize for healthcare governance gates.

    Every ``reserve_*`` must be atomic and raise :class:`StaleSnapshot` when the ledger revision changed
    since ``snapshot``. No lock may be held while an executor runs between ``reserve_*`` and ``finalize_*``.
    """

    def prior_auth_snapshot(
        self,
        request: PriorAuthRequest,
        *,
        token_jti: str | None = None,
        clinician_id: str | None = None,
    ) -> PriorAuthSnapshot: ...

    def reserve_prior_auth(
        self,
        request: PriorAuthRequest,
        snapshot: PriorAuthSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token_jti: str | None,
        shadow_override: bool = False,
    ) -> PriorAuthRecord: ...

    def finalize_prior_auth(
        self,
        request_id: str,
        *,
        status: Literal["submitted", "void"],
        execution_ref: str | None = None,
    ) -> PriorAuthRecord: ...

    def allocation_snapshot(self, request: AllocationRequest) -> AllocationSnapshot: ...

    def reserve_allocation(
        self,
        request: AllocationRequest,
        snapshot: AllocationSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        shadow_override: bool = False,
    ) -> AllocationRecord: ...

    def finalize_allocation(
        self,
        request_id: str,
        *,
        status: Literal["allocated", "void"],
        execution_ref: str | None = None,
    ) -> AllocationRecord: ...

    def data_exchange_snapshot(self, request: DataExchangeRequest) -> DataExchangeSnapshot: ...

    def reserve_data_exchange(
        self,
        request: DataExchangeRequest,
        snapshot: DataExchangeSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        payload_sha256: str | None,
        shadow_override: bool = False,
    ) -> DataExchangeRecord: ...

    def finalize_data_exchange(
        self,
        request_id: str,
        *,
        status: Literal["completed", "void"],
        execution_ref: str | None = None,
    ) -> DataExchangeRecord: ...

    def close(self) -> None: ...


__all__ = [
    "ApprovalUnavailable",
    "DuplicateRequest",
    "HealthcareLedger",
    "LedgerError",
    "StaleSnapshot",
]
