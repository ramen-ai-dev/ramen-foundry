"""Layer 1 holds shared by ledger-backed gates (standard library only).

A hold is a decision made from ledger facts alone, before any evaluation request. ``final`` holds describe
the ledger itself (a missing record, a duplicate request, an unloaded or stale ledger) and stay blocks in
shadow mode; the others are policy holds that shadow mode logs and lets through.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

INVALID_REQUEST = "INVALID_REQUEST"
DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
LEDGER_NOT_SEEDED = "LEDGER_NOT_SEEDED"
LEDGER_STALE = "LEDGER_STALE"
AMOUNT_NOT_REPRESENTABLE = "AMOUNT_NOT_REPRESENTABLE"
LEDGER_UNAVAILABLE = "LEDGER_UNAVAILABLE"
JOURNAL_UNAVAILABLE = "JOURNAL_UNAVAILABLE"
TRIAL_RECEIPT = "TRIAL_RECEIPT"
UNSPECIFIED_RULE = "UNSPECIFIED_RULE"


@dataclass(frozen=True)
class Hold:
    """A Layer 1 decision. ``detail`` is fixed text and never echoes a request value."""

    code: str
    detail: str
    final: bool = False

    @property
    def overridable(self) -> bool:
        """True when shadow mode may log this hold and let the request through."""
        return not self.final


def state_hold(
    *,
    duplicate_request: bool,
    synced_through: str | None,
    require_synced: bool,
    max_ledger_age: timedelta | None,
    now: datetime,
) -> Hold | None:
    """The holds every ledger-backed gate applies first: a repeated request, an unloaded or a stale ledger."""
    if duplicate_request:
        return Hold(DUPLICATE_REQUEST, "A request with this id is already recorded.", final=True)
    if require_synced and synced_through is None:
        return Hold(LEDGER_NOT_SEEDED, "The ledger has not been marked as loaded from the system of record.", final=True)
    if max_ledger_age is not None and synced_through is not None:
        if now - datetime.fromisoformat(synced_through) > max_ledger_age:
            return Hold(LEDGER_STALE, "The ledger was last loaded longer ago than the allowed age.", final=True)
    return None
