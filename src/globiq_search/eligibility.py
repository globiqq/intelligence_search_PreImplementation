"""NB07. Evaluate mandatory constraints against a single authorized snapshot."""
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from operator import lt, le, gt, ge, eq
from typing import Mapping

from .commercial import parse_decimal
from .understanding import Request

COMPARE = dict(lt=lt, le=le, gt=gt, ge=ge, eq=eq)


class State(StrEnum):
    ELIGIBLE = "ELIGIBLE"
    INELIGIBLE = "INELIGIBLE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Verdict:
    state: State
    reasons: tuple[str, ...] = ()


def assess(row: Mapping, q: Request, revision: str, *, authorized: bool, units=None) -> Verdict:
    if not authorized:
        return Verdict(State.INELIGIBLE, ("outside_scope",))
    if not revision or row.get("release_id") != revision:
        return Verdict(State.UNKNOWN, ("stale_revision",))
    if q.unsupported or q.ambiguity:
        return Verdict(State.UNKNOWN, q.unsupported + q.ambiguity)
    failed, unknown = [], []
    grain = row.get("grain")
    if grain != q.target_grain:
        return Verdict(State.INELIGIBLE, ("grain",))
    if grain == "listing":
        status = row.get("status")
        if status not in ("active", "out_of_stock", "inactive"):
            unknown.append("status")
        elif status == "inactive" or (status != "active" and (q.active or q.quantity)):
            failed.append("availability")
        if row.get("catalog_visible") is not True:
            unknown.append("visibility")
    if q.markets or q.excluded:
        market = row.get("market_code")
        if market is None:
            unknown.append("market")
        elif (q.markets and market not in q.markets) or market in q.excluded:
            failed.append("market")
    def factor(source):
        target = row.get("unit")
        if source == target:
            return Decimal(1)
        allowed = row.get("allowed_uoms") or ()
        if (not units or source not in allowed or target not in allowed
                or source not in units or target not in units
                or units[source]["dimension"] != units[target]["dimension"]):
            return None
        return Decimal(units[source]["factor"]) / Decimal(units[target]["factor"])

    for key in ("role", "business_type", "unit"):
        expected = getattr(q, key)
        if expected:
            observed = "supplier" if grain == "listing" and key == "role" else row.get(key)
            if not observed:
                unknown.append(key)
            elif observed != expected and (key != "unit" or factor(expected) is None):
                failed.append(key)
    if grain != "listing" and (q.price or q.quantity or q.stock or q.moq or q.active):
        unknown.append("requires_listing")
    def converted(bound):
        scale = factor(bound.unit)
        if scale is None:
            unknown.append("unit_conversion")
            return None
        value = Decimal(bound.value)
        if units and bound.unit in units and row.get("unit") in units:
            for v, u in [(value,bound.unit), (value*scale,row["unit"])]:
                if v.scaleb(units[u]["precision"]) % 1:
                    unknown.append("quantity_precision")
                    return None
        return value * scale
    def number(key, positive=False):
        raw = row.get(key)
        n = parse_decimal(raw) if isinstance(raw, (str, int)) else None
        if n is None or n < 0 or (positive and not n):
            unknown.append(key)
            return None
        return n
    for key in ("stock", "moq"):
        b = getattr(q, key)
        if b:
            n = number(key)
            target = converted(b)
            if n is not None and target is not None and not COMPARE[b.operator](n, target):
                failed.append(key)
    if q.quantity:
        qty = converted(q.quantity)
        if qty is None:
            return Verdict(State.UNKNOWN,tuple(unknown))
        for key, check in (("stock", ge), ("moq", le), ("maximum_order_quantity", ge)):
            if key == "maximum_order_quantity" and key in row and row[key] is None:
                continue
            n = number(key)
            if n is not None and not check(n, qty):
                failed.append(key)
        inc = number("quantity_increment", True)
        if inc is not None and qty % inc:
            failed.append("increment")
    if q.price:
        b = q.price
        basis_factor = factor(row.get("price_basis_unit"))
        requested_factor = factor(b.unit)
        if row.get("price_currency") != b.currency or not basis_factor or not requested_factor:
            unknown.append("currency_or_basis")
        else:
            amount, basis = number("price_amount"), number("price_basis_quantity", True)
            if amount is not None and basis is not None and not COMPARE[b.operator](
                    amount * requested_factor, parse_decimal(b.value) * basis * basis_factor):
                failed.append("price")
    return Verdict(State.INELIGIBLE if failed else State.UNKNOWN if unknown else State.ELIGIBLE,
                   tuple(dict.fromkeys(failed + unknown)))
