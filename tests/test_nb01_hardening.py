"""NB01 hardening: release/relational integrity, Representation D, Decimal safeguards, quality statistics, determinism."""
import copy
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from globiq_search import commercial, projections as P, quality, release
from globiq_search.config import WORKSPACE_ROOT
from globiq_search.constraints import candidate_scope, row_violations
from globiq_search.release import FOREIGN_KEYS, PRIMARY_KEYS, relational_checks

SRC = WORKSPACE_ROOT / "src"


# ------------------------------------------------------------------ release / relational integrity
@pytest.fixture(scope="module")
def records(tables):
    return {m: df.to_dict("records") for m, df in tables.items()}


def test_relational_checks_pass_on_real_release(records):
    checks = relational_checks(records)
    assert len(checks) == len(PRIMARY_KEYS) + 4 + len(FOREIGN_KEYS)
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]


def test_duplicate_primary_key_is_detected(records):
    broken = copy.deepcopy(records)
    broken["products"].append(dict(broken["products"][0]))
    failed = [c["check"] for c in relational_checks(broken) if not c["passed"]]
    assert "pk_unique[products.external_id]" in failed
    assert any(f.startswith("fk[") for f in failed)          # parent key no longer unique => join would multiply rows


def test_orphan_foreign_key_is_detected(records):
    broken = copy.deepcopy(records)
    broken["listings"][0]["supplier_external_id"] = "00000000-0000-0000-0000-000000000000"
    failed = [c["check"] for c in relational_checks(broken) if not c["passed"]]
    assert failed == ["fk[listings.supplier_external_id -> companies.external_id]"]


def test_verify_release_reports_layers_separately(data_root, config):
    report = release.verify_release(data_root, config)
    assert report["all_passed"] and set(report["layers"]) == {"raw_bytes_match_manifest", "lf_normalized_content_matches_manifest",
                                                              "consumer_side_all_checks_passed"}
    assert report["layers"]["lf_normalized_content_matches_manifest"] is True
    assert report["research_release_fingerprint"] == json.loads(
        (WORKSPACE_ROOT / "artifacts/release/release_fingerprint.json").read_text(encoding="utf-8"))["research_release_fingerprint"]


# ------------------------------------------------------------------ Decimal / commercial safeguards
def test_parse_decimal_preserves_precision_and_missing():
    assert commercial.parse_decimal("187.103") == Decimal("187.103")
    assert commercial.parse_decimal("0.1") + commercial.parse_decimal("0.2") == Decimal("0.3")      # float would give 0.30000000000000004
    assert commercial.parse_decimal(None) is None and commercial.parse_decimal("") is None and commercial.parse_decimal("n/a") is None
    assert commercial.parse_decimal("NaN") is None and commercial.parse_decimal("Infinity") is None
    assert commercial.parse_decimal("1.000") == commercial.parse_decimal("1")


def test_missing_stock_is_unknown_not_zero():
    assert commercial.is_positive(None) is None and commercial.is_positive("0.000") is False and commercial.is_positive("0.001") is True


def test_unit_price_refuses_incompatible_basis():
    ok = {"amount": "4.50", "currency": "USD", "basis_quantity": "1.000", "basis_unit": "KG"}
    assert commercial.unit_price(ok, "KG") == Decimal("4.5000")
    assert commercial.unit_price({**ok, "basis_quantity": "100"}, "KG") == Decimal("0.0450")
    assert commercial.unit_price(ok, "PCS") is None                                    # basis unit != listing unit: no conversion
    assert commercial.unit_price({**ok, "basis_quantity": "0"}, "KG") is None
    assert commercial.unit_price({**ok, "amount": None}, "KG") is None
    assert commercial.unit_price(None, "KG") is None


def test_price_bases_comparable_only_when_currency_and_unit_agree():
    a = {"currency": "USD", "basis_unit": "KG"}
    assert commercial.same_price_basis(a, {"currency": "USD", "basis_unit": "KG"})
    assert not commercial.same_price_basis(a, {"currency": "EUR", "basis_unit": "KG"})
    assert not commercial.same_price_basis(a, {"currency": "USD", "basis_unit": "M"})


def test_listing_projection_money_fields_are_exact_strings(projections, tables):
    listing = projections["listing"].set_index("entity_id")
    raw = tables["listings"].set_index("external_id")
    for ident in list(raw.index[:50]):
        price = raw.loc[ident, "price"]
        assert listing.loc[ident, "price_amount"] == price["amount"] and isinstance(listing.loc[ident, "price_amount"], str)
        expected = commercial.unit_price(price, raw.loc[ident, "unit"])
        assert Decimal(listing.loc[ident, "price_per_unit"]) == expected
    assert listing["stock"].map(type).eq(str).all()


def test_price_filter_uses_decimal_threshold_boundary():
    row = pd.Series({"price_per_unit": "4.5000", "price_currency": "USD", "unit": "KG"})
    assert row_violations(row, {"max_unit_price_usd": "4.5"}, "listing") == []                    # equal is allowed
    assert row_violations(row, {"max_unit_price_usd": "4.4999"}, "listing") == ["max_unit_price_usd"]
    assert row_violations(row.copy().set_axis(row.index).where(row.index != "price_per_unit", None), {"max_unit_price_usd": "5"}, "listing") \
        == ["max_unit_price_usd"]                                                                  # missing price never passes


def test_stock_and_moq_filters_treat_missing_as_violation():
    base = {"stock": None, "moq": None}
    assert row_violations(pd.Series(base), {"min_stock": "1"}, "listing") == ["min_stock"]
    assert row_violations(pd.Series(base), {"max_moq": "100"}, "listing") == ["max_moq"]
    assert row_violations(pd.Series({"stock": "0.000", "moq": "5"}), {"min_stock": "0"}, "listing") == []
    with pytest.raises(ValueError):
        row_violations(pd.Series({"stock": "1", "moq": "1"}), {"min_stock": "lots"}, "listing")


def test_listing_status_visibility_and_eligibility_are_distinct(projections):
    L = projections["listing"]
    inactive_positive = L[(L["status"] == "inactive") & (L["has_positive_stock"] == True)]          # noqa: E712
    assert len(inactive_positive) == 22 and not inactive_positive["catalog_visible"].any() and not inactive_positive["commercially_active"].any()
    oos = L[L["status"] == "out_of_stock"]
    assert oos["catalog_visible"].all() and not oos["commercially_active"].any()
    assert L[L["commercially_active"]]["status"].eq("active").all() and L[L["commercially_active"]]["has_positive_stock"].all()
    assert int(candidate_scope(L, "listing", None).sum()) == 888                                    # inactive never in scope


def test_product_codes_survive_json_roundtrip_as_strings(projections):
    for grain in ("product", "listing"):
        col = "entity_code" if grain == "product" else "product_code"
        rows = json.loads(projections[grain].to_json(orient="records"))
        assert all(isinstance(r[col], str) and len(r[col]) == 6 for r in rows)


# ------------------------------------------------------------------ Representation D
def test_legacy_representations_are_unchanged():
    assert list(P.REPRESENTATIONS) == ["A", "B", "C", "C_lite"]
    assert P.REPRESENTATIONS["B"] == ["name", "description"]
    assert P.ALL_REPRESENTATIONS == ["A", "B", "C", "C_lite", "D"]


# SHA-256 over (entity_id, text_A, text_B, text_C, text_C_lite, price_per_unit, commercially_active) of the projections shipped BEFORE
# NB01 hardening (Wave 1 artifacts). Representations A/B/C/C_lite and existing commercial fields must reproduce them exactly.
FROZEN_LEGACY_DIGEST = {'product': 'f7abd73efb64b1770741ad8b92561728eba7e078fb0d0ac84bca8811958b6a33', 'listing': '1d9f0153f5ac044cb3fdf56ad7d80ff5a97de01ae12084884d07953b29c61b70', 'company': 'b1da54fb80dec61e0cdafc70aa05e2150625dc94959a9436d4b83ec4b7fd1957'}


def _legacy_digest(df):
    import hashlib
    h = hashlib.sha256()
    for r in json.loads(df.to_json(orient="records", force_ascii=False)):
        for k in ("entity_id", "text_A", "text_B", "text_C", "text_C_lite", "price_per_unit", "commercially_active"):
            if k in r:
                h.update((k + "=" + json.dumps(r[k]) + chr(10)).encode())
    return h.hexdigest()


def test_legacy_representations_and_commercial_fields_reproduce_wave1_outputs(projections):
    """Frozen A/B/C/C_lite outputs reproduce exactly. The ONLY sanctioned difference is the documented, reversible encoding repair
    of the two company rows (text_C): undoing it with the recorded raw value must give back the Wave-1 digest bit for bit."""
    company = projections["company"].copy()
    for rec in company.attrs["encoding_repairs"]:
        mask = company["entity_id"] == rec["entity_id"]
        company.loc[mask, "text_C"] = company.loc[mask, "text_C"].str.replace(rec["repaired"], rec["raw"], regex=False)
    digests = {g: _legacy_digest(df) for g, df in {**projections, "company": company}.items()}
    assert digests == FROZEN_LEGACY_DIGEST
    assert _legacy_digest(projections["company"]) != FROZEN_LEGACY_DIGEST["company"]          # the repair is real, not a no-op


def test_representation_d_exists_for_every_grain_with_fixed_field_order(projections):
    for grain, df in projections.items():
        assert "text_D" in df.columns and df["text_D"].str.len().gt(0).all()
        labels = [f["label"] for f in P.D_SPEC[grain]]
        for text in df["text_D"].head(200):
            seen = [line.split(": ", 1)[0] for line in text.split("\n")]
            assert seen == [l for l in labels if l in seen], (grain, seen)                  # order preserved, subset allowed


def test_representation_d_excludes_structured_commercial_and_identifier_content(projections):
    L, P_, C_ = projections["listing"], projections["product"], projections["company"]
    for df, id_col in ((L, "entity_code"), (P_, "entity_code"), (C_, "entity_code")):
        assert not any(code in text for code, text in zip(df[id_col], df["text_D"]))
    for col in ("price_amount", "market_name", "supplier_name"):
        assert not any(str(v) in t for v, t in zip(L[col], L["text_D"]) if len(str(v)) > 5)
    forbidden = ("saleable item", "Synthetic demo", "Synthetic trade sample", "USD", "MOQ")      # "rolling stock" is a genuine product phrase
    for df in projections.values():
        assert not df["text_D"].str.contains("|".join(forbidden), case=True).any()
    assert not C_.apply(lambda r: r["market_name"] in r["text_D"], axis=1).any()               # country stays structured


def test_serialize_d_omits_missing_fields_and_never_fabricates():
    text = P.serialize_d("product", {"name": "Cotton Fabric", "description": None, "physical_form": "", "tags": []})
    assert text == "Product: Cotton Fabric"
    assert P.serialize_d("product", {}) == ""
    full = P.serialize_d("product", {"name": " Cotton   Fabric ", "description": "Lightweight woven cotton fabric.",
                                     "physical_form": "woven fabric", "tags": ["Cotton", "Textile"]})
    assert full == "Product: Cotton Fabric\nDescription: Lightweight woven cotton fabric.\nPhysical form: woven fabric\nTags: Cotton, Textile"
    assert P.serialize_d("product", {"name": "X", "colour": "red"}) == "Product: X"             # unknown keys are ignored, not invented


def test_d_values_come_only_from_canonical_fields(projections, tables):
    prod = projections["product"].set_index("entity_id")
    raw = tables["products"].set_index("external_id")
    for ident in list(raw.index[:40]):
        text = prod.loc[ident, "text_D"]
        assert raw.loc[ident, "reference_description"] in text
        assert raw.loc[ident, "commercial_specification"]["physical_form"].replace("_", " ") in text
    listing_tags = tables["listings"].groupby("product_external_id")["tags"].apply(lambda s: {t for tl in s for t in tl})
    for ident in list(prod.index[:40]):
        tags = {t.replace("_", " ") for t in listing_tags.get(ident, set())}
        line = [l for l in prod.loc[ident, "text_D"].split("\n") if l.startswith("Tags: ")]
        assert (set(line[0][6:].split(", ")) == tags) if line else not tags


def test_grains_stay_separate_with_canonical_ids_and_cardinality(projections, tables):
    assert {g: len(d) for g, d in projections.items()} == {"product": 279, "listing": 932, "company": 500}
    assert set(projections["listing"]["product_id"]) <= set(projections["product"]["entity_id"])
    assert set(projections["product"]["entity_id"]) == set(tables["products"]["external_id"])
    for d in projections.values():
        assert d["entity_id"].is_unique and d["entity_id"].is_monotonic_increasing


def test_listing_d_is_inherited_from_product_so_siblings_share_text(projections):
    L = projections["listing"]
    assert L.groupby("product_id")["text_D"].nunique().max() == 1


# ------------------------------------------------------------------ quality statistics
def test_duplicate_stats_hand_checked():
    s = pd.Series(["a", "a", "a", "b", "c", "c", "d"])
    stats = quality.duplicate_stats(s)
    assert stats["unique_texts"] == 4 and stats["duplicate_groups"] == 2 and stats["records_in_duplicate_groups"] == 5
    assert stats["largest_duplicate_group"] == 3 and stats["singleton_texts"] == 2 and stats["distinct_ratio"] == 0.5714


def test_duplicate_kind_separates_sibling_listings_from_distinct_entities():
    df = pd.DataFrame({"t": ["x", "x", "y", "y", "z"], "parent": ["p1", "p1", "p2", "p3", "p4"]})
    kind = quality.duplicate_kind(df, "t", "parent")
    assert kind["groups_same_parent_legitimate"] == 1 and kind["groups_across_distinct_entities"] == 1
    assert quality.duplicate_kind(df, "t", None)["groups_same_parent_legitimate"] == 0


def test_rounded_mean_similarity_does_not_imply_every_record_duplicates():
    texts = pd.Series(["red cotton shirt"] * 9 + ["blue steel pipe"])
    nn = quality.nn_similarity(texts)["nearest_neighbour"]
    assert nn["mean"] == 0.9 and nn["min"] == 0.0 and nn["share_identical_text_neighbour_pct"] == 90.0     # mean ~1 would round up; min exposes the exception


def test_nn_similarity_excluding_same_parent():
    texts = pd.Series(["alpha beta", "alpha beta", "gamma delta"])
    nn = quality.nn_similarity(texts, parents=pd.Series(["p", "p", "q"]))
    assert nn["nearest_neighbour"]["max"] == 1.0 and nn["nearest_neighbour_other_parent"]["max"] == 0.0


def test_script_scan_scope_is_explicit_and_detects_arabic_and_mojibake():
    tables = {"t": pd.DataFrame({"a": ["plain", "مرحبا", "TÃ¼rkiye"], "b": [["x"], {"k": "y"}, None]})}
    r = quality.script_scan(tables).iloc[0]
    assert r["cells_with_arabic"] == 1 and r["cells_with_mojibake_marker"] == 1 and r["string_cells_inspected"] == 5
    assert quality.script_scan({}).empty


def test_real_release_arabic_absence_is_scoped_to_inspected_tables(tables):
    scan = quality.script_scan(tables)
    assert set(scan["table"]) == set(tables) and scan["cells_with_arabic"].sum() == 0
    assert (scan["string_cells_inspected"] > 0).all()


def test_field_presence_counts_missing_and_empty():
    df = pd.DataFrame({"d": ["x", "", None, "  "], "tags": [["a"], [], ["b"], ["c"]]})
    out = quality.field_presence(df, {"description": "d", "tags": "tags"}).set_index("field")
    assert out.loc["description", "present"] == 1 and out.loc["tags", "missing"] == 1


# ------------------------------------------------------------------ deterministic regeneration (independent processes)
def _generate(outdir: Path, hashseed: str) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONHASHSEED": hashseed, "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "-m", "globiq_search.projections", "--out", str(outdir)], check=True, env=env, cwd=outdir.parent)
    return P.inventory_hashes(outdir)


def test_independent_generation_is_byte_identical(tmp_path):
    one, two = _generate(tmp_path / "run_a", "1"), _generate(tmp_path / "run_b", "2")
    assert one.keys() == two.keys() == {"product_projection.jsonl", "listing_projection.jsonl", "company_projection.jsonl",
                                        "projection_manifest.json"}
    assert one == two
    for path in (tmp_path / "run_a").iterdir():
        assert b"\r\n" not in path.read_bytes()                                                  # LF only


def test_shipped_projection_artifacts_match_fresh_generation(tmp_path):
    fresh = _generate(tmp_path / "fresh", "7")
    shipped = P.inventory_hashes(WORKSPACE_ROOT / "artifacts" / "projections")
    for name, digest in fresh.items():
        assert shipped[name] == digest, name


def test_source_repository_unchanged_after_generation(data_root, tmp_path):
    before = release.repo_file_hashes(data_root)
    _generate(tmp_path / "x", "3")
    assert release.diff_hashes(before, release.repo_file_hashes(data_root)) == {"added": [], "removed": [], "modified": []}


def test_manifest_documents_every_representation_and_field(tmp_path):
    _generate(tmp_path / "m", "4")
    manifest = json.loads((tmp_path / "m" / "projection_manifest.json").read_text(encoding="utf-8"))
    reps = manifest["representations"]
    assert set(reps["frozen_legacy"]) == {"A", "B", "C", "C_lite"}
    for grain, fields in reps["experimental_D"]["fields"].items():
        assert all({"label", "source", "transform", "missing"} <= set(f) for f in fields), grain
    assert "text_D" in manifest["projections"]["product"]["columns"]
