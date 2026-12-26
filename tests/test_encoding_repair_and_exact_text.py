"""Mojibake repair (projection layer only) and exact-equality evidence for identical listing texts."""
import hashlib

import pandas as pd

from globiq_search import projections as P, quality, textnorm

MOJI = "T\u00c3\u00bcrkiye"      # 'TÃ¼rkiye'
GOOD = "T\u00fcrkiye"            # 'Türkiye'


def test_repair_recovers_intended_text_and_is_reversible():
    fixed, ok = P.repair_mojibake(MOJI)
    assert ok and fixed == GOOD
    assert fixed.encode("utf-8").decode("latin-1") == MOJI          # reversible


def test_repair_leaves_clean_unrecoverable_and_non_string_values_alone():
    for value in ("plain", GOOD, "Caf\u00e9", "", None, 3):
        assert P.repair_mojibake(value) == (value, False)
    undecodable = "x\u00c3("                                             # marker present but not valid UTF-8 when re-read
    assert P.repair_mojibake(undecodable) == (undecodable, False)
    assert P.repair_mojibake("\u00e2\u20ac") == ("\u00e2\u20ac", False)    # cp1252 form: not latin-1 encodable -> documented, not guessed


def test_repair_is_confined_to_projections_and_documented(tables, projections):
    assert tables["markets"]["name"].eq(MOJI).sum() == 1                  # canonical table still holds the raw defect
    company = projections["company"]
    assert not company[["market_name", "spec", "text_C"]].apply(lambda c: c.str.contains(MOJI, regex=False)).any().any()
    repairs = company.attrs["encoding_repairs"]
    assert sorted(r["entity_code"] for r in repairs) == ["CMP-000105", "CMP-000106"]
    assert all(r["raw"] == MOJI and r["repaired"] == GOOD for r in repairs)
    for grain in ("product", "listing"):
        assert not projections[grain].attrs.get("encoding_repairs")


def test_repair_only_changes_text_C_and_only_removes_the_spurious_token(projections):
    company = projections["company"].set_index("entity_code")
    for code in ("CMP-000105", "CMP-000106"):
        for rep in ("A", "B", "C_lite", "D"):                                   # never contained the country: character-identical
            text = company.loc[code, f"text_{rep}"]
            assert text == text.replace(GOOD, MOJI)
        repaired = company.loc[code, "text_C"]
        raw = repaired.replace(GOOD, MOJI)
        for n in textnorm.NORMALIZATIONS.values():                              # NFKC turns the stray quarter sign into '1⁄4' -> tokens '1', '4rkiye'
            assert set(textnorm.tokenize(raw, n)) ^ set(textnorm.tokenize(repaired, n)) == {"1", "4rkiye", "rkiye"}


def test_exact_text_evidence_uses_equality_not_similarity():
    df = pd.DataFrame({"t": ["a b", "a b", "a b ", "c", "c"], "p": [1, 1, 1, 2, 3]})
    ev = quality.exact_text_evidence(df, "t", "p")
    assert ev["distinct_texts_by_hash"] == ev["distinct_texts_by_string"] == 3 and ev["hash_equals_string_equality"]
    assert ev["records_with_identical_text_twin"] == 4 and ev["records_without_twin"] == 1     # 'a b ' differs by one space: cosine would call it identical
    assert ev["parents_with_several_texts"] == 1 and ev["hashes_spanning_several_parents"] == 1 and ev["records_in_cross_parent_hash_groups"] == 2


def test_real_listing_texts_are_exactly_identical_within_each_product(projections):
    listing = projections["listing"]
    listing = listing[listing["catalog_visible"]].reset_index(drop=True)
    assert len(listing) == 888
    for rep, distinct, spanning in (("A", 208, 48), ("B", 279, 0), ("C", 279, 0), ("C_lite", 279, 0), ("D", 279, 0)):
        col = listing[f"text_{rep}"]
        hashes = col.map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
        assert hashes.nunique() == col.nunique() == distinct
        assert (hashes.groupby(listing["product_id"]).nunique() == 1).all()          # one text per product, exact equality
        assert (hashes.map(hashes.value_counts()) > 1).all()                          # every listing has an exact twin
        assert (listing["product_id"].groupby(hashes).nunique() > 1).sum() == spanning
