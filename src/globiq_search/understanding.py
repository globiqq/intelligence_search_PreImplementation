"""NB05: deterministic raw-text interpretation. No evaluation data imports."""
from dataclasses import dataclass, field
from decimal import Decimal
import re
import unicodedata

from .textnorm import normalize_arabic

UNITS = {
    "KG": "kg kilograms kilogram كيلو كجم كيلوجرام",
    "G": "g gram grams جرام", "TONNE": "tonne tonnes طن", "ML": "ml millilitre millilitres",
    "PCS": "piece pieces pcs pc قطعة قطع",
    "L": "litre litres liter liters l لتر",
    "M": "metre metres meter meters m متر",
    "M2": "m2", "M3": "m3", "SET": "set sets",
}
ALIASES = {word: key for key, words in UNITS.items() for word in words.split()}
ALIASES.update({"square metre": "M2", "square meter": "M2", "cubic metre": "M3"})
UNIT = "|".join(sorted(ALIASES, key=len, reverse=True))
NUM = r"\d+(?:[.,]\d+)?"
OPS = {"lt": r"under|below|less than|أقل من|اقل من|<",
       "le": r"at most|up to|no more than|حد أقصى|<=|≤",
       "ge": r"at least|no less than|على الأقل|>=|≥",
       "gt": r"over|above|more than|أكثر من|>",
       "eq": r"exactly|="}
OP = "|".join(f"(?P<{k}>{v})" for k, v in OPS.items())
CURRENCY = r"USD|dollars?|\$|دولار|EUR|€|GBP|£"
UNSUPPORTED = {
    "certification": r"\b(?:iso(?:\s*\d+)?|certifi\w+|halal|حلال|شهادة)\b",
    "reliability": r"\b(?:reliable|trusted|verified|موثوق)\b",
    "lead_time": r"\b(?:deliver\w*|lead time|توصيل|شحن)(?: within \d+ days?)?",
    "packaging": r"\b(?:cartons?|packag\w*|boxes)(?: of \d+ \w+)?\b",
    "sort": r"\b(?:cheapest|lowest price|أرخص)\b",
    "origin": r"\b(?:made in|originating in|origin|منشأ)\b",
    "total_price": r"\b(?:budget|total|إجمالي)\b",
    "preference": r"\b(?:preferably|prefer|ideally|يفضل)\b",
}


@dataclass(frozen=True)
class Bound:
    value: str
    unit: str
    operator: str = "eq"
    currency: str | None = None

    def __post_init__(self):
        if (not isinstance(self.value, str) or not re.fullmatch(r"\d{1,15}(?:\.\d{1,8})?", self.value)
                or Decimal(self.value) <= 0 or self.unit not in UNITS or self.operator not in OPS
                or self.currency not in (None, "USD", "EUR", "GBP")):
            raise ValueError("Invalid commercial bound")


@dataclass
class Request:
    raw: str
    semantic_query: str
    target_grain: str
    intent: str
    exact_identifier: str | None = None
    role: str | None = None
    business_type: str | None = None
    unit: str | None = None
    markets: tuple[int, ...] = ()
    excluded: tuple[int, ...] = ()
    quantity: Bound | None = None
    moq: Bound | None = None
    stock: Bound | None = None
    price: Bound | None = None
    active: bool = False
    unsupported: tuple[str, ...] = ()
    ambiguity: tuple[str, ...] = ()
    spans: list[tuple[str, int, int]] = field(default_factory=list)

    def __post_init__(self):
        if self.target_grain not in {"product", "company", "listing"}:
            raise ValueError("Unknown target")
        if self.unit and self.unit not in UNITS:
            raise ValueError("Unknown unit")
        if self.role not in (None, "supplier", "importer"):
            raise ValueError("Unknown role")
        if self.price and not self.price.currency:
            raise ValueError("Currency required")
        if self.quantity and self.quantity.operator != "eq":
            raise ValueError("Purchase quantity must be exact")
        if any(not 0 <= a < b <= len(self.raw) for _, a, b in self.spans):
            raise ValueError("Invalid source span")


def parse(raw: str, markets: dict[str, int], names=None, broad=()) -> Request:
    """Offsets refer to original characters, including Arabic digits and repeated spaces."""
    text = "".join(unicodedata.normalize("NFKC", c) if len(unicodedata.normalize("NFKC", c)) == 1
                   else c for c in raw).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
    rest, spans, issues, unsupported = list(text), [], set(), set()
    values = {}
    def matches(pattern):
        return list(re.finditer(pattern, "".join(rest), re.I))

    def take(key, m):
        spans.append((key, *m.span()))
        rest[m.start():m.end()] = " " * len(m[0])

    def put(key, value):
        if key in values and value != values[key]:
            issues.add("conflicting_" + key)
        values[key] = value

    for key, pattern in UNSUPPORTED.items():
        for m in matches(pattern):
            unsupported.add(key)
            take(key, m)
    for m in matches(r"\b(?:cmp|lst)-\d+\b|\b(?:hs\s*)?\d{4}\.\d{2}\b|\bhs\s*\d+\b"):
        if "." in m[0] and (re.search(r"[$€£]\s*$", text[:m.start()]) or
                            re.match(rf"\s*(?:{CURRENCY}|{UNIT})\b", text[m.end():], re.I)):
            continue
        code = re.sub(r"^hs\s*|\.", "", m[0], flags=re.I).upper()
        if not re.fullmatch(r"(?:CMP|LST)-\d{6}|\d{4}(?:\d{2})?", code):
            issues.add("malformed_identifier")
        put("exact_identifier", code)
        take("exact_identifier", m)
    for m in matches(r"^\s*(\d{4,})\s*$"):
        if len(m[1]) not in (4, 6):
            issues.add("malformed_identifier")
        put("exact_identifier", m[1])
        take("exact_identifier", m)

    for m in matches(r"\b(?:suppliers?|exporters?|buyers?|importers?|مورد(?:ين|و|ون)?|مستورد(?:ين|و|ون)?)\b"):
        put("role", "importer" if re.match("buyer|importer|مستورد", m[0], re.I) else "supplier")
        take("role", m)
    for m in matches(r"\bwholesale distributor\b"):
        put("business_type", "wholesale_distributor")
        take("business_type", m)
    for m in matches(r"\bin stock\b|متوفر"):
        put("active", True)
        take("active", m)

    amounts = rf"(?<!\w)(?:(?P<kind>MOQ|minimum order|stock)\s*)?(?:(?:{OP})\s*)?(?P<pre>{CURRENCY})?\s*(?P<num>{NUM})\s*(?P<post>{CURRENCY})?\s*(?P<basis>per\s+|/|لل)?(?P<u>{UNIT})?(?!\w)"
    for m in matches(amounts):
        d = m.groupdict()
        op = next((k for k in OPS if d[k]), "eq")
        curr = d["pre"] or d["post"]
        unit = ALIASES.get((d["u"] or "").lower())
        kind = (d["kind"] or "").lower()
        key = "price" if curr or d["basis"] else ("stock" if kind == "stock" else "moq" if kind else "quantity")
        if not unit or (key == "price" and not curr):
            issues.add("missing_currency_or_unit")
            continue
        if (not re.fullmatch(r"\d{1,15}(?:\.\d{1,8})?", d["num"]) or Decimal(d["num"]) <= 0 or
                (key == "quantity" and op != "eq") or (curr and not d["basis"]) or
                (d["pre"] and d["post"])):
            issues.add("ambiguous_amount")
            continue
        if curr:
            curr = {"€": "EUR", "£": "GBP"}.get(curr, curr.upper())
            if curr not in ("EUR", "GBP"):
                curr = "USD"
            if curr != "USD":
                unsupported.add("currency")
        put(key, Bound(d["num"], unit, op, curr))
        put("unit", unit)
        take(key, m)
    for m in matches(rf"\bsold (?:per|by) ({UNIT})\b"):
        put("unit", ALIASES[m[1].lower()])
        take("unit", m)

    positive, negative = set(), set()
    aliases = {normalize_arabic(k.casefold()): v for k, v in markets.items()}
    for name in sorted(aliases, key=len, reverse=True):
        pattern = r"(?<!\w)(?P<neg>not\s+|except\s+|outside\s+|غير\s+)?(?:(?:based in|from|in|من|في)\s+)?" + re.escape(name) + r"(?!\w)"
        for m in matches(pattern):
            (negative if m["neg"] else positive).add(aliases[name])
            take("excluded" if m["neg"] else "markets", m)
    if positive & negative or len(positive) > 1:
        issues.add("conflicting_markets")
    remaining = " ".join("".join(rest).split())
    if re.search(r"\b(?:from|based in|except|outside|من|في)\b", remaining, re.I):
        issues.add("unresolved_location")
    if re.search(r"\b(?:not|without|excluding|غير|بدون)\b", remaining, re.I):
        unsupported.add("negation")
    if re.search(r"\b(?:under|below|above|at most|at least|MOQ|minimum order|less than|more than|USD|EUR)\b|[<>$€£]", remaining, re.I):
        issues.add("unresolved_comparison")
    buying = re.search(r"\b(?:buy|purchase|order|need|عايز|محتاج)\b", raw, re.I)
    semantic = re.sub(r"^(?:I want to buy|buy|need|عايز|محتاج|of|for)\s+", "", remaining, flags=re.I)
    semantic = re.sub(r"\b(?:with|and|of|for|و)$", "", semantic, flags=re.I).strip(" ,")
    code = values.get("exact_identifier", "")
    name_grain = (names or {}).get(raw.strip().casefold())
    if code:
        grain = "company" if code.startswith("CMP-") else "listing" if code.startswith("LST-") else "product"
        intent = "code_lookup"
        if remaining or set(values) - {"exact_identifier"} or positive or negative:
            issues.add("compound_identifier")
    elif name_grain:
        grain, intent = name_grain, "name_lookup"
    elif buying or set(values) & {"price", "quantity", "moq", "stock", "active"}:
        grain, intent = "listing", "listing_search"
    elif "role" in values or "business_type" in values:
        grain, intent = "company", "supplier_search"
    elif positive or negative:
        grain, intent = "listing", "listing_search"
    else:
        grain, intent = "product", "product_search"
    if not raw.strip() or (not semantic and not values and not positive and not negative):
        issues.add("missing_subject")
    if semantic.casefold() in broad and not code and not name_grain and not values and not positive and not negative:
        issues.add("broad_product")
        intent = "explore_ambiguous"
    if grain == "listing" and "role" in values and values["role"] != "supplier":
        issues.add("buyer_or_listing")
    if re.search(r"\b(?:in|في)\s+\S", remaining, re.I) and "role" in values:
        issues.add("unresolved_location")
    if re.search(r"\b(?:stock|available|availability|مخزون)\b", remaining, re.I):
        issues.add("availability")
    if re.search(r"\b(?:hs|cmp|lst)[ -]?\d", remaining, re.I):
        issues.add("malformed_identifier")
    if re.search(r"\b(?:or|أو)\b", remaining, re.I) and (positive or negative) and re.search(r"\b(?:from|in|من)\b",remaining,re.I):
        issues.add("ambiguous_market_union")
    if re.search(r"\b(?:and|or)\s+(?:under|over|below)|\b(?:more|less)\s+than", remaining, re.I):
        issues.add("comparison")
    if re.search(r"\b(?:buy|need|purchase|عايز|محتاج)\s+\d+\b", remaining, re.I):
        issues.add("quantity_unit")
    return Request(raw, semantic, grain, intent, markets=tuple(sorted(positive)),
                   excluded=tuple(sorted(negative)), ambiguity=tuple(sorted(issues)),
                   unsupported=tuple(sorted(unsupported)), spans=sorted(spans), **values)
