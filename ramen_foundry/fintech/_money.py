"""Exact decimal money helpers for the fintech package (standard library only).

``ramen_foundry.templates`` loads LangGraph when it is imported, so this package keeps its own copy of
the ``Decimal(repr(x))`` reading that ``templates/_money.py`` uses. A parity test pins the two together.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation


def to_decimal(value: object) -> Decimal:
    """Exact, finite decimal reading of a caller amount (``Decimal``, ``int``, ``float`` or ``str``).

    ``repr`` of a float is the shortest string that round-trips, which is the decimal the caller wrote.
    Booleans, NaN and infinities are refused.
    """
    if isinstance(value, bool):
        raise TypeError("an amount must be a number, not a bool")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(repr(value))
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError("an amount string must be a plain decimal number") from None
    else:
        raise TypeError("an amount must be a Decimal, int, float or str")
    if not result.is_finite():
        raise ValueError("an amount must be finite")
    return result


def checked_amount(name: str, value: object, *, positive: bool = False) -> Decimal:
    """:func:`to_decimal` that also refuses a negative amount (and zero when ``positive``), naming the field."""
    amount = to_decimal(value)
    if amount < 0 or (positive and amount == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return amount


def decimal_text(value: Decimal) -> str:
    """Canonical fixed-point text of ``value`` (never scientific notation)."""
    return format(value, "f")


def exact_float(value: Decimal) -> float:
    """The float whose ``repr`` reads back as exactly ``value``; ``ValueError`` when none does.

    The 0.3.0 evidence contract carries floats. A figure that cannot round-trip would change meaning on
    the way into the gate, so the caller must fail closed instead.
    """
    candidate = float(value)
    if Decimal(repr(candidate)) != value:
        raise ValueError("an amount cannot be represented exactly in the evidence contract")
    return candidate
