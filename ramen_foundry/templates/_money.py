"""Exact decimal reading of validated amounts, shared by the gate templates."""

from __future__ import annotations

from decimal import Decimal


def exact_usd(value: float) -> Decimal:
    """Exact decimal reading of a validated, finite amount.

    ``repr`` gives the shortest string that round-trips the float, which is the decimal the caller
    wrote, so sums and differences compare without binary rounding error (``0.1 + 0.2 <= 0.3``) and
    without precision loss at large magnitudes (``1e16 + 1 > 1e16``). Comparing two single amounts
    gives the same answer as comparing the floats; only arithmetic differs.
    """

    return Decimal(repr(value))
