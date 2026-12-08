"""The banking ledger contract: what the wire and adverse-action gates need from the system of record.

The ledger holds facts the requesting agent must never supply: the beneficiary master records, the corridor
limits, the rolling wire history, the callbacks verified out of band, the registered models and the notices
already issued. Standard library only. Implementations populate themselves however they like; a gate reads a
snapshot and makes a two-phase commit (``reserve``, execute, ``finalize``) with the same revision rules as the
spend ledger and the same errors (:class:`~.ledger.StaleSnapshot`, :class:`~.ledger.DuplicateRequest`,
:class:`~.ledger.ApprovalUnavailable` for a used callback token).
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from .banking_models import NoticeRecord, NoticeRequest, NoticeSnapshot, WireRecord, WireRequest, WireSnapshot


@runtime_checkable
class BankingLedger(Protocol):
    """Read a consistent snapshot, reserve a wire or a notice, then finalize or release it.

    Every ``reserve_*`` must be atomic and must raise :class:`~.ledger.StaleSnapshot` when the ledger revision is no
    longer the snapshot's. No implementation may hold a lock between ``reserve_*`` and ``finalize_*``: the executor
    runs in between and may be slow.
    """

    def wire_snapshot(self, request: WireRequest, *, window_hours: float = 24.0) -> WireSnapshot: ...

    def reserve_wire(
        self,
        request: WireRequest,
        snapshot: WireSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        consume_token: str | None,
        shadow_override: bool = False,
    ) -> WireRecord: ...

    def finalize_wire(
        self,
        request_id: str,
        *,
        status: Literal["paid", "void"],
        execution_ref: str | None = None,
    ) -> WireRecord:
        """Mark a pending wire ``paid``, or ``void`` it (which releases its callback token)."""
        ...

    def notice_snapshot(self, request: NoticeRequest) -> NoticeSnapshot: ...

    def reserve_notice(
        self,
        request: NoticeRequest,
        snapshot: NoticeSnapshot,
        *,
        receipt_id: str | None,
        payload_hash: str | None,
        shadow_override: bool = False,
    ) -> NoticeRecord: ...

    def finalize_notice(
        self,
        request_id: str,
        *,
        status: Literal["issued", "void"],
        notice_ref: str | None = None,
    ) -> NoticeRecord:
        """Mark a pending notice ``issued``, or ``void`` it."""
        ...

    def close(self) -> None: ...
