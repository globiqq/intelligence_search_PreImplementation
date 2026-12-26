"""Separate searchable projections for the product, listing and company grains.

Each projection row carries
* ``entity_id`` (canonical UUID) and ``entity_code`` (human-facing code, kept as a string),
* named text *fields* (``name``, ``description``, ``spec``, ``spec_lite``) so that representations can be
  composed and field-boosted by the retrieval code,
* structured (non-text) columns that remain structured filters (status, market, unit, price, stock, MOQ...),
* provenance (release id, synthetic flag).

Representations
---------------
A      name only
B      name + reference description
C      name + reference description + specification/tag text
C_lite same as C but without the templated saleable-unit sentence (isolates boilerplate impact)
D      (experimental) Structured Semantic Text: deterministic ``Label: value`` lines built only from verified descriptive
       canonical fields; commercial attributes stay structured columns. See ``D_SPEC`` for the field-level provenance.

A, B, C and C_lite are frozen: their definitions, composition code and outputs are unchanged. D is additive.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

from .commercial import format_decimal, is_positive, unit_price
from .textnorm import strip_boilerplate

REPRESENTATIONS: dict[str, list[str]] = {
    "A": ["name"],
    "B": ["name", "description"],
    "C": ["name", "description", "spec"],
    "C_lite": ["name", "description", "spec_lite"],
}
CATALOG_VISIBLE_STATUSES = ("active", "out_of_stock")   # documented policy: inactive listings are out of catalog
ALL_REPRESENTATIONS = [*REPRESENTATIONS, "D"]

# --------------------------------------------------------------------------- Representation D specification
# Single source of truth for BOTH construction (order = serialisation order) and documentation (provenance).
D_SPEC: dict[str, list[dict]] = {
    "product": [
        {"label": "Product", "key": "name", "source": "products.commercial_specification.display_name",
         "transform": "templated prefix 'Synthetic trade sample for' removed (textnorm.strip_boilerplate)",
         "missing": "line omitted"},
        {"label": "Description", "key": "description", "source": "products.reference_description",
         "transform": "verbatim (whitespace collapsed); contains the HS-style heading as its prefix",
         "missing": "line omitted"},
        {"label": "Physical form", "key": "physical_form", "source": "products.commercial_specification.physical_form",
         "transform": "underscores -> spaces", "missing": "line omitted"},
        {"label": "Tags", "key": "tags", "source": "listings.tags aggregated over the product's listings (canonical join on product_external_id)",
         "transform": "union, sorted alphabetically, underscores -> spaces, comma separated", "missing": "line omitted (no listings => no tags)"},
    ],
    "listing": [
        {"label": "Product", "key": "name", "source": "listings.title",
         "transform": "templated prefix removed", "missing": "line omitted"},
        {"label": "Description", "key": "description", "source": "products.reference_description via listings.product_external_id",
         "transform": "inherited verbatim from the canonical product", "missing": "line omitted"},
        {"label": "Physical form", "key": "physical_form", "source": "listings.physical_form",
         "transform": "underscores -> spaces", "missing": "line omitted"},
        {"label": "Tags", "key": "tags", "source": "listings.tags",
         "transform": "sorted, underscores -> spaces, comma separated", "missing": "line omitted"},
    ],
    "company": [
        {"label": "Company", "key": "name", "source": "companies.name", "transform": "verbatim", "missing": "line omitted"},
        {"label": "Role", "key": "role", "source": "company_roles.role via companies.external_id", "transform": "verbatim",
         "missing": "line omitted"},
        {"label": "Business type", "key": "business_type", "source": "companies.business_type", "transform": "underscores -> spaces",
         "missing": "line omitted"},
        {"label": "Portfolio focus", "key": "portfolio_focus", "source": "companies.portfolio_focus (fallback: industry_group)",
         "transform": "verbatim; industry_group used only when portfolio_focus is absent", "missing": "line omitted"},
        {"label": "Portfolio", "key": "portfolio", "source": "products.reference_description heading of each company_products.source_product_code",
         "transform": "headings in product-code order, case-insensitive de-duplication, '; ' separated", "missing": "line omitted"},
    ],
}
D_EXCLUDED = {
    "all grains": "canonical IDs, display codes, product codes, supplier IDs, markets/countries, prices, currencies, price bases, stock, MOQ, "
                  "quantity increments, units and status stay STRUCTURED columns and are never serialised into text",
    "boilerplate": "saleable-unit definition sentence, 'Synthetic demo listing/supplier ...' descriptions and the templated display-name prefix",
    "absent in release": "material, category taxonomy, certification, lead time, packaging - not present, therefore not fabricated",
    "applicability": "product: primary; listing: inherits all text from its product (carries no listing-specific text - ranks products, "
                     "listings are separated by structured fields); company: portfolio-derived",
}
LEGACY_PROVENANCE = {
    "A": "name (templated prefix stripped)",
    "B": "name + reference description (listing: inherited from product; company: portfolio descriptions joined with ' ; ')",
    "C": "B + spec: physical form, unit word, tag words, templated saleable-unit sentence (company: role, business type, industry group, country, cleaned description)",
    "C_lite": "C without the templated saleable-unit sentence",
}


# Columns of the Wave-1 projections (before NB01 hardening). Downstream notebooks may rely on all of them; hardening only ADDS columns.
WAVE1_COLUMNS: dict[str, list[str]] = {
    "company": [
        "entity_id",
        "entity_code",
        "grain",
        "name_raw",
        "name",
        "brand",
        "description",
        "portfolio_headings",
        "spec_lite",
        "spec",
        "role",
        "business_type",
        "industry_group",
        "market_code",
        "market_name",
        "portfolio_codes",
        "portfolio_size",
        "visible_listing_count",
        "profile_language",
        "verification_status",
        "is_synthetic",
        "release_id",
        "text_A",
        "text_B",
        "text_C",
        "text_C_lite"
    ],
    "listing": [
        "entity_id",
        "entity_code",
        "grain",
        "product_id",
        "product_code",
        "supplier_id",
        "supplier_name",
        "market_code",
        "market_name",
        "name_raw",
        "name",
        "description",
        "listing_description",
        "spec_lite",
        "spec",
        "tags",
        "language",
        "status",
        "catalog_visible",
        "commercially_active",
        "unit",
        "price_amount",
        "price_currency",
        "price_basis_quantity",
        "price_basis_unit",
        "price_per_unit",
        "stock",
        "moq",
        "quantity_increment",
        "maximum_order_quantity",
        "is_synthetic",
        "release_id",
        "text_A",
        "text_B",
        "text_C",
        "text_C_lite"
    ],
    "product": [
        "entity_id",
        "entity_code",
        "grain",
        "name_raw",
        "name",
        "heading",
        "description",
        "spec_lite",
        "spec",
        "unit",
        "physical_form",
        "allowed_uoms",
        "tags",
        "listing_count",
        "visible_listing_count",
        "active_listing_count",
        "is_synthetic",
        "release_id",
        "text_A",
        "text_B",
        "text_C",
        "text_C_lite"
    ]
}


def representation_provenance() -> dict:
    return {"frozen_legacy": LEGACY_PROVENANCE, "experimental_D": {"status": "experimental, additive; not a selected representation (selection is deferred to NB04)",
            "serialisation": "one 'Label: value' line per present field, joined by LF, fixed field order per grain, whitespace collapsed, no trailing newline",
            "fields": D_SPEC, "excluded": D_EXCLUDED}}


# ----------------------------------------------------------------------------- encoding repair (projection layer only)
_MOJIBAKE = re.compile("Ã|Â|â€")


def repair_mojibake(value):
    """Deterministic, reversible repair of UTF-8 text that was decoded as Latin-1 (``TÃ¼rkiye`` -> ``Türkiye``).

    Applied ONLY while building search projections; canonical records are never modified. Returns ``(text, repaired)``.
    The repair is accepted only if (a) the text re-encodes to Latin-1 bytes that are valid UTF-8, (b) the result no longer
    contains a mojibake marker and (c) re-encoding the result to UTF-8 and reading it as Latin-1 reproduces the input
    exactly (reversibility). Anything else is returned unchanged and is left to be documented, never guessed.
    """
    if not isinstance(value, str) or not _MOJIBAKE.search(value):
        return value, False
    try:
        fixed = value.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return value, False
    if _MOJIBAKE.search(fixed) or fixed.encode("utf-8").decode("latin-1") != value:
        return value, False
    return fixed, True


def _words(value: str) -> str:
    return value.replace("_", " ").strip()


def _clean(value) -> str:
    return "" if value is None else " ".join(str(value).split())


def serialize_d(grain: str, values: dict) -> str:
    """Deterministic Representation D text. Fields appear in ``D_SPEC`` order; empty/missing fields are omitted."""
    lines = []
    for field in D_SPEC[grain]:
        value = values.get(field["key"])
        if isinstance(value, (list, tuple)):
            value = ", ".join(_clean(v) for v in value if _clean(v))
        value = _clean(value)
        if value:
            lines.append(f"{field['label']}: {value}")
    return "\n".join(lines)


def heading_of(reference_description: str) -> str:
    """Category heading = text before the first colon of the trade-reference description."""
    return reference_description.split(":", 1)[0].strip()


def compose(row: pd.Series, fields: list[str]) -> str:
    parts, seen = [], set()
    for field in fields:
        value = (row[field] or "").strip()
        if value and value.casefold() not in seen:
            parts.append(value)
            seen.add(value.casefold())
    return " . ".join(parts)


def add_texts(df: pd.DataFrame, grain: str | None = None, d_values: pd.Series | None = None) -> pd.DataFrame:
    for rep, fields in REPRESENTATIONS.items():
        df[f"text_{rep}"] = df.apply(lambda r, f=fields: compose(r, f), axis=1)
    if grain is not None:                                           # additive experimental representation (last column)
        df["text_D"] = [serialize_d(grain, v) for v in d_values]
    return df


# ----------------------------------------------------------------------------- products
def build_product_projection(tables: dict[str, pd.DataFrame], release_id: str) -> pd.DataFrame:
    products, listings = tables["products"], tables["listings"]
    by_product = listings.groupby("product_external_id")
    tags = by_product["tags"].apply(lambda s: sorted({t for tl in s for t in tl}))
    n_total = by_product.size()
    n_visible = listings[listings["status"].isin(CATALOG_VISIBLE_STATUSES)].groupby("product_external_id").size()
    n_active = listings[listings["status"] == "active"].groupby("product_external_id").size()
    rows = []
    for p in products.itertuples(index=False):
        spec = p.commercial_specification
        ref = p.reference_description
        tag_words = " ".join(_words(t) for t in tags.get(p.external_id, []))
        lite = " ".join(x for x in (_words(spec["physical_form"]), p.unit.lower(), tag_words) if x)
        definition = strip_boilerplate(spec["saleable_unit_definition"])
        rows.append({
            "entity_id": p.external_id, "entity_code": p.source_product_code, "grain": "product",
            "name_raw": spec["display_name"], "name": strip_boilerplate(spec["display_name"]),
            "heading": heading_of(ref), "description": ref,
            "spec_lite": lite, "spec": f"{lite} . {definition}" if definition else lite,
            "unit": p.unit, "physical_form": spec["physical_form"], "allowed_uoms": list(spec["allowed_uoms"]),
            "tags": tags.get(p.external_id, []),
            "listing_count": int(n_total.get(p.external_id, 0)),
            "visible_listing_count": int(n_visible.get(p.external_id, 0)),
            "active_listing_count": int(n_active.get(p.external_id, 0)),
            "is_synthetic": bool(p.is_synthetic), "release_id": release_id,
        })
    df = pd.DataFrame(rows)
    d_values = [{"name": r["name"], "description": r["description"], "physical_form": _words(r["physical_form"]),
                 "tags": [_words(t) for t in r["tags"]]} for r in rows]
    return _finish(df, "product", d_values)


def _finish(df: pd.DataFrame, grain: str, d_values: list[dict]) -> pd.DataFrame:
    """Attach D (computed row-aligned BEFORE sorting) and return the canonical-ID-ordered projection."""
    df = df.copy()
    df["text_D_values"] = d_values
    df = df.sort_values("entity_id").reset_index(drop=True)
    d_sorted = df.pop("text_D_values")
    return add_texts(df, grain, d_sorted)


# ----------------------------------------------------------------------------- listings
def build_listing_projection(tables: dict[str, pd.DataFrame], release_id: str) -> pd.DataFrame:
    listings = tables["listings"]
    products = tables["products"].set_index("external_id")
    companies = tables["companies"].set_index("external_id")
    markets = tables["markets"].set_index("code")
    rows, d_values = [], []
    for l in listings.itertuples(index=False):
        product = products.loc[l.product_external_id]
        price = l.price
        per_unit = unit_price(price, l.unit)             # Decimal; None if basis unit != listing unit or values missing
        tag_words = " ".join(_words(t) for t in l.tags)
        lite = " ".join(x for x in (_words(l.physical_form), l.unit.lower(), tag_words) if x)
        definition = strip_boilerplate(l.description)
        positive = is_positive(l.stock)                  # None when stock is missing (unknown is not zero)
        name = strip_boilerplate(l.title)
        rows.append({
            "entity_id": l.external_id, "entity_code": l.display_code, "grain": "listing",
            "product_id": l.product_external_id, "product_code": l.source_product_code,
            "supplier_id": l.supplier_external_id, "supplier_name": companies.loc[l.supplier_external_id, "name"],
            "market_code": int(l.market_code), "market_name": markets.loc[l.market_code, "name"],
            "name_raw": l.title, "name": name,
            "description": product["reference_description"],          # inherited from product by canonical key
            "listing_description": definition,
            "spec_lite": lite, "spec": f"{lite} . {definition}" if definition else lite,
            "tags": list(l.tags), "language": l.language,
            "status": l.status,
            "catalog_visible": l.status in CATALOG_VISIBLE_STATUSES,
            "commercially_active": l.status == "active" and positive is True,
            "has_positive_stock": positive,
            "unit": l.unit, "price_amount": price["amount"], "price_currency": price["currency"],
            "price_basis_quantity": price["basis_quantity"], "price_basis_unit": price["basis_unit"],
            "price_per_unit": format_decimal(per_unit),
            "stock": l.stock, "moq": l.moq, "quantity_increment": l.quantity_increment,
            "maximum_order_quantity": l.maximum_order_quantity,                  # nulls preserved
            "is_synthetic": bool(l.is_synthetic), "release_id": release_id,
        })
        d_values.append({"name": name, "description": product["reference_description"],
                         "physical_form": _words(l.physical_form), "tags": [_words(t) for t in sorted(l.tags)]})
    return _finish(pd.DataFrame(rows), "listing", d_values)


# ----------------------------------------------------------------------------- companies
def build_company_projection(tables: dict[str, pd.DataFrame], release_id: str) -> pd.DataFrame:
    companies, roles = tables["companies"], tables["company_roles"].set_index("company_external_id")
    cp = tables["company_products"]
    products = tables["products"].set_index("source_product_code")
    markets = tables["markets"].set_index("code")
    portfolio = cp.groupby("company_external_id")["source_product_code"].apply(lambda s: sorted(set(s)))
    listings = tables["listings"]
    n_listings = listings[listings["status"].isin(CATALOG_VISIBLE_STATUSES)].groupby("supplier_external_id").size()
    rows, d_values, repairs = [], [], []
    for c in companies.itertuples(index=False):
        codes = portfolio.get(c.external_id, [])
        headings = [heading_of(products.loc[code, "reference_description"]) for code in codes]
        descriptions = [products.loc[code, "reference_description"] for code in codes]
        role = roles.loc[c.external_id, "role"]
        country_raw = markets.loc[c.market_code, "name"]
        country, fixed_country = repair_mojibake(country_raw)
        if fixed_country:
            repairs.append({"grain": "company", "entity_code": c.display_code, "entity_id": c.external_id,
                            "source": "markets.name", "projection_fields": ["market_name", "spec", "text_C"],
                            "raw": country_raw, "repaired": country, "rule": "latin-1 -> utf-8 round-trip (reversible)"})
        description, _ = repair_mojibake(c.description)   # its mojibake sits in the templated sentence removed below
        cleaned = strip_boilerplate(description)
        lite = " ".join([role, _words(c.business_type)])
        rows.append({
            "entity_id": c.external_id, "entity_code": c.display_code, "grain": "company",
            "name_raw": c.name, "name": c.name, "brand": c.brand,
            "description": " ; ".join(descriptions),                    # portfolio product reference descriptions
            "portfolio_headings": " ; ".join(headings),
            "spec_lite": lite, "spec": " ".join(x for x in (lite, _words(c.industry_group), country, cleaned) if x),
            "role": role, "business_type": c.business_type, "industry_group": c.industry_group,
            "market_code": int(c.market_code), "market_name": country,
            "portfolio_codes": codes, "portfolio_size": len(codes),
            "visible_listing_count": int(n_listings.get(c.external_id, 0)),
            "profile_language": c.profile_language, "verification_status": c.verification_status,
            "is_synthetic": bool(c.is_synthetic), "release_id": release_id,
        })
        seen_headings, ordered = set(), []
        for h in headings:                                   # product-code order, case-insensitive de-duplication
            if h and h.casefold() not in seen_headings:
                seen_headings.add(h.casefold()); ordered.append(h)
        focus = getattr(c, "portfolio_focus", None) or _words(getattr(c, "industry_group", "") or "")
        d_values.append({"name": c.name, "role": role, "business_type": _words(c.business_type), "portfolio_focus": focus,
                         "portfolio": "; ".join(ordered)})
    out = _finish(pd.DataFrame(rows), "company", d_values)
    out.attrs["encoding_repairs"] = repairs
    return out


def build_all_projections(tables: dict[str, pd.DataFrame], release_id: str) -> dict[str, pd.DataFrame]:
    return {"product": build_product_projection(tables, release_id),
            "listing": build_listing_projection(tables, release_id),
            "company": build_company_projection(tables, release_id)}


# ----------------------------------------------------------------------------- join audit
def join_audit(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Row-level audit of every canonical join used by the projections (orphans, multiplication, agreement)."""
    P, C, L = tables["products"], tables["companies"], tables["listings"]
    M, R, CP = tables["markets"], tables["company_roles"], tables["company_products"]
    results = []

    def many_to_one(name, child, child_key, parent, parent_key):
        orphans = int((~child[child_key].isin(parent[parent_key])).sum())
        multiplied = None
        try:
            merged = child.merge(parent[[parent_key]], left_on=child_key, right_on=parent_key, how="left",
                                 validate="many_to_one", suffixes=("", "_p"))
            multiplied = len(merged) - len(child)
        except Exception as error:  # pragma: no cover - reported, not raised
            multiplied = f"ERROR: {error}"
        results.append({"join": name, "child_rows": len(child), "orphans": orphans,
                        "row_multiplication": multiplied, "parent_key_unique": bool(parent[parent_key].is_unique)})

    many_to_one("listings.product_external_id -> products.external_id", L, "product_external_id", P, "external_id")
    many_to_one("listings.supplier_external_id -> companies.external_id", L, "supplier_external_id", C, "external_id")
    many_to_one("listings.market_code -> markets.code", L, "market_code", M, "code")
    many_to_one("listings.supplier_role_external_id -> company_roles.external_id", L, "supplier_role_external_id", R, "external_id")
    many_to_one("listings.supplier_product_association_external_id -> company_products.external_id", L,
                "supplier_product_association_external_id", CP, "external_id")
    many_to_one("company_products.source_product_code -> products.source_product_code", CP, "source_product_code", P, "source_product_code")
    many_to_one("company_products.company_external_id -> companies.external_id", CP, "company_external_id", C, "external_id")
    many_to_one("company_products.role_external_id -> company_roles.external_id", CP, "role_external_id", R, "external_id")
    many_to_one("company_products.source_market_code -> markets.code", CP, "source_market_code", M, "code")
    many_to_one("companies.market_code -> markets.code", C, "market_code", M, "code")
    many_to_one("company_roles.company_external_id -> companies.external_id", R, "company_external_id", C, "external_id")

    # semantic agreement checks (not only key existence)
    assoc = CP.set_index("external_id")
    la = L.join(assoc[["company_external_id", "source_product_code", "role_external_id"]], on="supplier_product_association_external_id",
                rsuffix="_assoc")
    prod_code = P.set_index("external_id")["source_product_code"]
    agreements = {
        "listing.source_product_code == product.source_product_code": int((L["source_product_code"] != L["product_external_id"].map(prod_code)).sum()),
        "listing.supplier == association.company": int((la["supplier_external_id"] != la["company_external_id"]).sum()),
        "listing.source_product_code == association.source_product_code": int((la["source_product_code"] != la["source_product_code_assoc"]).sum()),
        "listing.supplier_role == association.role": int((la["supplier_role_external_id"] != la["role_external_id"]).sum()),
        "listing.market_code == supplier company.market_code": int((L["market_code"] != L["supplier_external_id"].map(C.set_index("external_id")["market_code"])).sum()),
    }
    for name, violations in agreements.items():
        results.append({"join": "AGREEMENT " + name, "child_rows": len(L), "orphans": violations,
                        "row_multiplication": 0, "parent_key_unique": True})
    return pd.DataFrame(results)


# ----------------------------------------------------------------------------- deterministic artifact writer / CLI
def _write_jsonl_lf(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_projections(projections: dict[str, pd.DataFrame], outdir: Path, release_id: str, research_release_fingerprint: str) -> dict:
    """Write the three projections + manifest. Output bytes depend only on the data (no timestamps, UTF-8, LF, sorted keys,
    canonical-ID row order), so independent runs are byte-identical."""
    outdir = Path(outdir)
    manifest = {"release_id": release_id, "research_release_fingerprint": research_release_fingerprint, "projections": {},
                "representations": representation_provenance(),
                "encoding_repairs": [r for g in ("product", "listing", "company") for r in projections[g].attrs.get("encoding_repairs", [])]}
    for grain in ("product", "listing", "company"):
        df = projections[grain]
        rows = json.loads(df.to_json(orient="records", force_ascii=False))
        path = outdir / f"{grain}_projection.jsonl"
        _write_jsonl_lf(path, rows)
        manifest["projections"][grain] = {"file": path.name, "rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                          "columns": list(df.columns)}
    text = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with open(outdir / "projection_manifest.json", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return manifest


def inventory_hashes(directory: Path) -> dict[str, str]:
    """{relative posix path: sha256} for every file below ``directory`` (used to prove byte-identical regeneration)."""
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def main(argv: list[str] | None = None) -> int:
    """``python -m globiq_search.projections --out DIR``: independent, read-only regeneration of the projections."""
    from . import config as cfg, loader, release
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[argv.index("--out") + 1])
    config = cfg.load_config()
    root = cfg.resolve_data_root(config)
    report = release.verify_release(root, config, validate_schema=False)
    tables = loader.load_release_tables(root, config)
    write_projections(build_all_projections(tables, config["documented_release_id"]), out, report["release_id"],
                      report["research_release_fingerprint"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
