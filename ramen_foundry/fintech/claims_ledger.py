"""The claims ledger contract: what a claims gate needs from the system of record.

The ledger holds facts the requesting agent must never supply: policy records and aggregates, unit-block
schedules, the history of open, pending and paid claims, verified out-of-band inspections and written
endorsements. Standard library only. Implementations populate themselves however they like; the gate reads a
snapshot and makes a two-phase commit (``reserve``, settle, ``finalize``) with the same revision rules as the
spend ledger and the same errors (:class:`~.ledger.StaleSnapshot`, :class:`~.ledger.DuplicateRequest`,
:class:`~.ledger.ApprovalUnavailable` for a used inspection token).
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from .claims_models import ClaimAdjudicationRequest, ClaimRecord, ClaimsSnapshot


@runtime_checkable
class ClaimsLedger(Protocol):
    """Read a consistent snapshot, reserve a claim, then finalize or release it.

    ``reserve`` must be atomic and must raise :class:`~.ledger.StaleSnapshot` when the ledger revision is no
    longer the snapshot's. No implementation may hold a lock between ``reserve`` and ``finalize``: settlement
    runs in between and may be slow.
    """

    def snapshot(self, request: ClaimAdjudicationRequest) -> ClaimsSnapshot: ...

    def reserve(
        self,
        request: ClaimAdjudicationRequest,
        snapshot: ClaimsSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token: str | None,
        shadow_override: bool = False,
    ) -> ClaimRecord: ...

    def finalize(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        settlement_ref: str | None = None,
    ) -> ClaimRecord:
        """Mark a pending claim ``paid``, or ``void`` it (which releases its draw and its inspection token)."""
        ...

    def close(self) -> None: ...
