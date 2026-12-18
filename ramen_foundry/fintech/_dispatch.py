"""Re-exports of the shared stage runner from :mod:`ramen_foundry.core._dispatch`."""
from __future__ import annotations

from ramen_foundry.core._dispatch import (
    Kind,
    Marker,
    StageOutcome,
    VerdictCapture,
    capturing,
    classify_stage,
    evaluated_payload,
    journal_fields,
    static_steering,
)

__all__ = [
    "Kind",
    "Marker",
    "StageOutcome",
    "VerdictCapture",
    "capturing",
    "classify_stage",
    "evaluated_payload",
    "journal_fields",
    "static_steering",
]
