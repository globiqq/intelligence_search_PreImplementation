"""Decimal-safe handling of commercial fields (prices, quantities) and unit/currency comparability guards.

Source values are decimal *strings* (``"1.000"``, ``"187.103"``). They are parsed with :class:`decimal.Decimal` directly from
the string; nothing is routed through ``float``. A missing value stays ``None`` (never silently ``0``). This is only the
small research subset needed to build projections and benchmark scopes; the full commercial-eligibility engine belongs
to a later notebook.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

PRICE_QUANTUM = Decimal("0.0001")


def parse_decimal(value) -> Decimal | None:
    """``None``/empty/non-numeric/non-finite -> ``None``; strings and ints parse exactly; floats go through ``repr``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = Decimal(repr(value) if isinstance(value, float) else str(value).strip())
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def unit_price(price: dict | None, unit: str | None) -> Decimal | None:
    """Price per ONE listing unit, or ``None`` when it cannot be stated honestly.

    ``None`` when the amount or basis quantity is missing/non-positive, or when the basis unit differs from the listing
    unit (no unit conversion is attempted). Currency is *not* converted either; callers compare ``currency`` separately.
    """
    if not price:
        return None
    amount, basis = parse_decimal(price.get("amount")), parse_decimal(price.get("basis_quantity"))
    if amount is None or basis is None or basis <= 0 or amount < 0:
        return None
    if unit is None or price.get("basis_unit") != unit:
        return None
    return (amount / basis).quantize(PRICE_QUANTUM)


def format_decimal(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def is_positive(value) -> bool | None:
    """``True``/``False`` for a parseable quantity, ``None`` when the value is missing (unknown is not zero)."""
    number = parse_decimal(value)
    return None if number is None else number > 0


def same_price_basis(a: dict, b: dict) -> bool:
    """Two prices are comparable only when currency and basis unit agree (no FX, no unit conversion)."""
    return (a.get("currency") is not None and a.get("currency") == b.get("currency")
            and a.get("basis_unit") is not None and a.get("basis_unit") == b.get("basis_unit"))
