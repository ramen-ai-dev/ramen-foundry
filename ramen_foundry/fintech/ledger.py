"""The spend ledger contract: what a payment gate needs from the system of record.

The ledger holds facts the requesting agent must never supply: budget clearances, platform limits,
vendor master records, the history of open, pending and paid payments, and verified approvals.
Standard library only. Implementations populate themselves however they like (an ERP sync, a
database view); the gate only reads a snapshot and makes a two-phase commit.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from .models import LedgerSnapshot, PaymentRecord, PaymentRequest


class LedgerError(RuntimeError):
    """The ledger could not be opened or used. Raised for an unusable path or a closed ledger."""


class StaleSnapshot(LedgerError):
    """The ledger changed after the snapshot was read; the facts the decision rests on are out of date."""


class DuplicateRequest(LedgerError):
    """A payment with this ``request_id`` is already recorded."""


class ApprovalUnavailable(LedgerError):
    """An approval was already used, is unknown, or was released since the snapshot."""


@runtime_checkable
class SpendLedger(Protocol):
    """Read a consistent snapshot, reserve a payment, then finalize or release it.

    ``reserve`` must be atomic and must raise :class:`StaleSnapshot` when the ledger revision is no longer
    the snapshot's. No implementation may hold a lock between ``reserve`` and ``finalize``: the signer runs
    in between and may be slow.
    """

    def snapshot(self, request: PaymentRequest, *, window_hours: float | None = None) -> LedgerSnapshot: ...

    def reserve(
        self,
        request: PaymentRequest,
        snapshot: LedgerSnapshot,
        *,
        clearance_id: str | None,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_tokens: Sequence[str] = (),
        shadow_override: bool = False,
    ) -> PaymentRecord: ...

    def finalize(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        execution_ref: str | None = None,
    ) -> PaymentRecord:
        """Mark a pending payment ``paid``, or ``void`` it (which releases its reservation and approvals)."""
        ...

    def close(self) -> None: ...
