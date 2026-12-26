FILENAME = "01_search_data_analysis.ipynb"
CELLS = []
def md(t): CELLS.append(("md", t))
def code(t): CELLS.append(("code", t))


md(r"""
# Notebook 01 — Search Data Analysis (corrected & hardened)
**Wave 1 · Globiq Search & Intelligent Retrieval research** · offline research only (no production service, no API contract)

> **Research direction.** The primary line of this research is **semantic search with embedding models**. Lexical methods are evaluation baselines
> and possible complementary retrieval mechanisms. This notebook therefore studies the *text* that any retriever — lexical or embedding — will see,
> and keeps every commercial attribute out of that text. **No embedding model is downloaded or run here**; TF-IDF cosine is used only as a descriptive
> diagnostic of repetition and says nothing about how well an embedding model would separate documents.

## Research question
> Which fields and entity grains of the synthetic marketplace release provide **reliable searchable representations**?

## Why this notebook comes first
Every later retrieval result (lexical, semantic, hybrid) is only as meaningful as the *text* we index and the *structured filters* we keep out of that text.
Before judging any algorithm we must know exactly what the data contains, what it does **not** contain, and where it repeats itself.

## Hypotheses (stated before looking at results)
| # | Hypothesis | How it is tested |
|---|---|---|
| H1 | The release is internally consistent: unique primary keys, every foreign key resolves, no orphans, no join row multiplication. | §1.2, §4 |
| H2 | Listing titles are much less informative than product reference descriptions (many listings share generic titles). | §9 |
| H3 | Adding the reference description (B) raises distinctiveness a lot; adding specification/tag text (C) adds little and mostly repeats templates. | §9 |
| H4 | The inspected tables and fields contain no Arabic text. | §7 (scope stated explicitly) |
| H5 | Catalog visibility, activity status and commercial eligibility are different things, and the projections must keep them apart. | §6 |
| H6 | A structured, labelled representation built only from verified descriptive fields (**D**) carries no commercial/identifier content and is at least as distinctive as C. | §9 |

## Scope and guard-rails
* Reads the immutable release **read-only**; a before/after SHA-256 audit of the whole data repository is recorded in §12.
* Builds three **separate** projections (product / listing / company); never merged into one table.
* Commercial values (price, stock, MOQ, …) stay **structured** and are compared with `Decimal`; nothing is invented for absent fields.
* Representations **A, B, C, C_lite are frozen**; **D is experimental and additive**. No final representation is chosen here (that is Notebook 04's job).
* All records are **synthetic**; conclusions describe this fixture, not real-world marketplaces.
""")

code(r"""
import os, sys, json, subprocess, time, hashlib
from pathlib import Path
sys.path.insert(0, os.path.abspath("../src"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from globiq_search import config as cfgmod, release, loader, projections as proj, textnorm, plotstyle, quality, commercial
from globiq_search.envinfo import environment_record

plotstyle.apply()
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 110); pd.set_option("display.max_columns", 40)
FIG = cfgmod.REPORTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)

C = cfgmod.load_config()
np.random.seed(C["seed"])
DATA_ROOT = cfgmod.resolve_data_root(C)
ENV = environment_record()
cfgmod.write_json(cfgmod.artifact_dir("release") / "environment_nb01.json", ENV)
print("research workspace :", cfgmod.WORKSPACE_ROOT)
print("data repository    :", DATA_ROOT, "(read-only)")
print("python             :", ENV["python"].split()[0], "|", ENV["platform"], "|", ENV["logical_cpus"], "logical CPUs")
print({k: v for k, v in ENV["packages"].items()})
print("seed               :", C["seed"], "| models downloaded:", ENV["models_downloaded"], "| network used:", ENV["network_used"])
""")
md(r"""
## 1. Input validation — which data are we actually using?
We first discover the **actual** local clone and its Git revision (never assume it matches the documentation), then record a
SHA-256 baseline of *every* file in the data repository so §12 can prove nothing was modified.
""")
code(r"""
GIT = release.git_info(DATA_ROOT)
BEFORE = release.repo_file_hashes(DATA_ROOT)
print(json.dumps(GIT, indent=2))
print(f"\nbaseline hashes recorded for {len(BEFORE)} data-repository files")
""")


md(r"""
### 1.1 The data repository's own validator — diagnosed, not bypassed
The research plan names `python -m src.synthetic.marketplace_release validate`. We run it **exactly as documented** against the working tree, and then —
to separate *causes* — against an **exact export of the committed bytes** made in a temporary directory. Nothing inside the data repository is written,
edited or "fixed" to make a validator pass.
""")
code(r"""
DIAG = release.diagnose_official_validator(DATA_ROOT)
OFFICIAL = {"command": DIAG["command"], "cwd": str(DATA_ROOT), **DIAG["working_tree"]}
print(json.dumps({k: v for k, v in DIAG.items() if k != "files_committed_with_crlf"}, indent=2))
print("\nfiles COMMITTED with CRLF in the data repository:", DIAG["files_committed_with_crlf"])
""")
md(r"""
**Root-cause analysis (each point is evidence from the cell above or from the scratch experiment recorded in the report).**

1. **Line endings (this checkout).** `core.autocrlf=true` makes the Windows working tree CRLF, while the pinned hashes of the *planning* artifacts
   were produced from LF bytes. The first official failure (`planning artifact hash or size mismatch`) is therefore a raw-byte mismatch only: the same
   three planning files match their pinned SHA-256 **and** size after CRLF→LF folding (§1.2 shows the same pattern for all eleven release artifacts).
2. **The pins mix line-ending conventions in the source repository itself.** `schemas/company_stage.proposed.schema.json` (and 14 other tracked files) are
   committed **with CRLF**, and the validator pins that schema's hash against its CRLF bytes. No single line-ending convention can satisfy both pins, so even
   a pure-LF export (`pure_lf_export` above) fails at the *next* check (`canonical schema SHA-256`), while an export of the committed bytes (`committed_bytes_export`) passes both pins.
3. **Missing upstream dependency.** With the committed bytes exactly reproduced, the validator proceeds past the planning and schema checks and then stops
   because `data/processed/analytics/trade_intelligence_release.json` does not exist: `data/processed` is git-ignored and was never part of this clone.
   The official validator **cannot complete on any local checkout that lacks those regenerated upstream artifacts**.

**Status:** official validation = **FAILED / cannot run to completion here** (unresolved; requires the upstream Trade-Intelligence artifacts or a repository fix).
It is a finding about the checkout and the validator's byte-level pinning, **not** evidence that the release content is wrong. The release is validated
independently below, and the three layers are reported separately.
""")


code(r"""
REPORT = release.verify_release(DATA_ROOT, C)
checks = pd.DataFrame(REPORT["checks"])
checks["group"] = checks["check"].str.extract(r"^([a-z_]+)")[0]
display(checks.groupby("group", sort=False).agg(checks=("passed", "size"), passed=("passed", "sum")).assign(failed=lambda d: d.checks - d.passed))
print("total checks:", len(checks), "| failed:", REPORT["failed_checks"])
arts = pd.DataFrame(REPORT["artifacts"])[["artifact", "lf_hash_matches", "raw_hash_matches", "size_matches_lf", "expected_size", "size_lf"]]
display(arts)
LAYERS = pd.DataFrame([
    ("1. Official validator (src.synthetic.marketplace_release validate)", "FAIL" if OFFICIAL["returncode"] else "PASS", "cannot complete: CRLF pins + missing git-ignored upstream inputs (§1.1)"),
    ("2. Raw-byte integrity (working-tree bytes vs manifest SHA-256)", "PASS" if REPORT["layers"]["raw_bytes_match_manifest"] else "FAIL", f"{int(arts.raw_hash_matches.sum())}/{len(arts)} artifacts match raw"),
    ("3. Normalised-content integrity (CRLF folded to LF)", "PASS" if REPORT["layers"]["lf_normalized_content_matches_manifest"] else "FAIL", f"{int((arts.lf_hash_matches & arts.size_matches_lf).sum())}/{len(arts)} artifacts match hash and size"),
    ("4. Consumer-side validation (schema, counts, PK/FK, cardinality)", "PASS" if REPORT["layers"]["consumer_side_all_checks_passed"] else "FAIL", f"{int(checks.passed.sum())}/{len(checks)} checks"),
], columns=["validation layer", "status", "evidence"])
display(LAYERS)
""")
md(r"""
`raw_hash_matches = False` for every file while `lf_hash_matches = True` is the signature of `core.autocrlf=true`: every release artifact reproduces the **manifest's SHA-256 and size
exactly** once CRLF is folded to LF. JSON parsing is unaffected. The consumer-side layer adds what the plan asks for beyond hashes: **JSON-Schema validity of all ten modules, primary-key uniqueness,
foreign-key integrity (21 references) and many-to-one join cardinality**, so a duplicate parent key (which would multiply rows) is reported as a failure, not silently accepted.
""")
code(r"""
FINGERPRINT = {
    "release_id": REPORT["release_id"], "documented_release_id": C["documented_release_id"],
    "release_id_matches_documentation": REPORT["release_id"] == C["documented_release_id"],
    "pointer_sha256_lf": REPORT["pointer_sha256_lf"], "deterministic_content_fingerprint": REPORT["deterministic_content_fingerprint"],
    "research_release_fingerprint": REPORT["research_release_fingerprint"], "data_repo_git_head": GIT["head"],
    "data_repo_untracked_or_modified": GIT["status_porcelain"], "official_validator": OFFICIAL, "official_validator_diagnosis": DIAG,
    "validation_layers": LAYERS.to_dict("records"),
    "independent_verification_passed": REPORT["all_passed"], "line_ending_note": "CRLF working tree; hashes verified after CRLF->LF folding",
}
cfgmod.write_json(cfgmod.artifact_dir("release") / "release_fingerprint.json", {**FINGERPRINT, "verification": REPORT})
display(pd.Series({k: v for k, v in FINGERPRINT.items() if k not in ("official_validator", "official_validator_diagnosis", "validation_layers")}, name="release fingerprint"))
""")

md(r"""
## 2. Load the release and confirm counts
Expected counts come from the documented release (`research_config.json`); we **verify** rather than trust them.
""")
code(r"""
T = loader.load_release_tables(DATA_ROOT, C)
exp = C["expected_counts"]
counts = pd.DataFrame({"table": list(T), "rows": [len(df) for df in T.values()]})
counts["expected"] = counts["table"].map(exp); counts["match"] = np.where(counts["expected"].isna(), "n/a", np.where(counts["rows"] == counts["expected"], "OK", "MISMATCH"))
display(counts)
st = T["listings"]["status"].value_counts()
print("listing status:", st.to_dict(), "| expected:", C["expected_listing_status"], "| match:", st.to_dict() == C["expected_listing_status"])
""")

md(r"""
## 3. Entity grains
Search happens at three **grains**, each with its own identity and text, and they must never be merged into one row set:

| Grain | Row = | Canonical ID | Human code | Searchable text comes from |
|---|---|---|---|---|
| **product** | one catalog product (279) | `products.external_id` | `source_product_code` (6-digit string) | display name + trade-reference description + commercial specification |
| **listing** | one supplier offer of a product (932) | `listings.external_id` | `display_code` (`LST-…`) | listing title + inherited product description + listing description/tags |
| **company** | one organization (500) | `companies.external_id` | `display_code` (`CMP-…`) | name + portfolio product descriptions + role/business attributes |

Company↔product association uses `company_products.source_product_code` (the documented source code), exactly as the plan prescribes.
""")

md(r"## 4. Join audit — orphans, agreement, accidental row multiplication  *(tests H1)*")
code(r"""
AUDIT = proj.join_audit(T)
display(AUDIT)
assert (AUDIT["orphans"] == 0).all() and (AUDIT["row_multiplication"] == 0).all()
print("Every canonical join resolves; no orphan keys; no join multiplies rows; all semantic agreement checks have 0 violations.")
""")
md(r"""
**Result.** H1 holds. The `AGREEMENT` rows go beyond key existence: the listing's source code, supplier, role and market agree with the
product, the eligible association and the supplier's company record. The gate "no unexplained join errors" is met.
""")

md(r"## 5. Field profile — nulls, duplicates, uniqueness")
code(r"""
def profile(df, name):
    rows = []
    for col in df.columns:
        s = df[col]
        hashable = s.map(lambda v: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
        rows.append({"table": name, "field": col, "nulls": int(s.isna().sum()), "null_%": round(100 * s.isna().mean(), 1),
                     "distinct": int(hashable.nunique(dropna=True)), "unique_key": bool(hashable.is_unique)})
    return pd.DataFrame(rows)
PROF = pd.concat([profile(T[n], n) for n in ("products", "listings", "companies")])
display(PROF[PROF["nulls"] > 0])
print("Fields with ANY nulls (everything else is fully populated):", PROF[PROF['nulls'] > 0]['field'].tolist())
dups = {n: int(T[n]["external_id"].duplicated().sum()) for n in ("products", "listings", "companies")}
print("duplicate canonical IDs:", dups, "| duplicate display codes:",
      {"listings": int(T['listings']['display_code'].duplicated().sum()), "companies": int(T['companies']['display_code'].duplicated().sum())})
""")
code(r"""
display(PROF[PROF.table == "listings"].set_index("field")[["null_%", "distinct", "unique_key"]].T)
""")

md(r"""
## 6. Catalog visibility vs. commercial eligibility *(tests H5)*
The documented policy: **inactive** listings are excluded from the catalog; **out-of-stock** listings *remain visible*.
Being visible is **not** the same as being purchasable. These flags are kept distinct in the listing projection
(`catalog_visible`, `commercially_active`). Offline fixtures do not establish production authorization.
""")

code(r"""
P, L, CO = proj.build_all_projections(T, C["documented_release_id"]).values()
L = L.copy()
cross = pd.crosstab(L["status"], [L["catalog_visible"].rename("catalog_visible"), L["has_positive_stock"].rename("stock>0 (Decimal)")])
display(cross)
print("listings with MISSING stock (kept as unknown, never 0):", int(L["has_positive_stock"].isna().sum()))
inactive_pos = (~L.catalog_visible) & (L.has_positive_stock == True)
summary = pd.DataFrame({"count": [len(L), L.catalog_visible.sum(), L.commercially_active.sum(), (~L.catalog_visible).sum(), inactive_pos.sum()]},
                       index=["all listings", "catalog visible (active + out_of_stock)", "commercially active (status active AND stock>0)", "excluded from catalog (inactive)", "inactive WITH positive stock"])
display(summary)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
order = ["active", "out_of_stock", "inactive"]; vals = L["status"].value_counts().reindex(order)
bars = ax.barh(order[::-1], vals.values[::-1], color=[plotstyle.SERIES[i] for i in (7, 3, 0)][::-1], height=0.55)
ax.set_title("Listings by status (inactive = outside the catalog)"); ax.set_xlabel("listings"); plotstyle.label_bars(ax, "{:.0f}", horizontal=True)
ax.grid(axis="y", visible=False); plotstyle.save(fig, FIG / "nb01_status.png"); plt.show()
""")

md(r"""
**Result.** 888 listings (792 active + 96 out-of-stock) are catalog-visible; the 44 inactive ones are outside the catalog, **including 22 that still hold
positive stock** — a status-driven, not stock-driven, exclusion. Out-of-stock listings are visible but never commercially active.
""")


md(r"## 7. Languages, scripts, units, prices and quantity fields")
code(r"""
print("listing languages:", T["listings"]["language"].value_counts().to_dict(), "| company profile languages:", T["companies"]["profile_language"].value_counts().to_dict())
SCAN = quality.script_scan(T)
display(SCAN)
print(f"SCOPE: {len(SCAN)} canonical tables ({', '.join(SCAN.table)}), every string value incl. nested objects -> {int(SCAN.string_cells_inspected.sum())} cells inspected.")
print("cells containing Arabic script in that scope:", int(SCAN.cells_with_arabic.sum()), "| non-Latin letters:", int(SCAN.cells_with_non_latin_letters.sum()))
moji = [(t, c, v) for t in ("markets", "companies") for c in T[t].columns for v in T[t][c].dropna() if isinstance(v, str) and quality.MOJIBAKE.search(v)]
print("cells with UTF-8-read-as-Latin-1 markers (source encoding defects):"); [print("  ", t, c, ascii(v)[:90]) for t, c, v in moji]
# Inspect each cell: which record, what the deterministic repair recovers, and whether it is reversible. Canonical data is NOT modified.
MOJI_ROWS = []
for t in ("markets", "companies"):
    for row in T[t].itertuples(index=False):
        for c in T[t].columns:
            v = getattr(row, c)
            if isinstance(v, str) and quality.MOJIBAKE.search(v):
                fixed, ok = proj.repair_mojibake(v)
                MOJI_ROWS.append({"table": t, "record": getattr(row, "code", None) if t == "markets" else row.display_code, "column": c, "raw": v, "repaired": fixed,
                                  "recovered": ok, "reversible": ok and fixed.encode("utf-8").decode("latin-1") == v, "bytes": v.encode("latin-1").hex(" ") if ok else None})
MOJI_DF = pd.DataFrame(MOJI_ROWS); display(MOJI_DF.drop(columns=["raw", "repaired"]).assign(raw=MOJI_DF.raw.map(ascii).str[:70], repaired=MOJI_DF.repaired.map(ascii).str[:70]))
assert len(MOJI_DF) == len(moji) == 3 and MOJI_DF.recovered.all() and MOJI_DF.reversible.all(), "every mojibake cell must be recoverable and reversible, else document it instead"
assert set(MOJI_DF.repaired.map(lambda x: "Türkiye" in x)) == {True}, "intended text is Türkiye in all three cells"
has_ar = {r.table: int(r.cells_with_arabic) for r in SCAN.itertuples()}
""")
code(r"""
u = L.groupby("unit").agg(listings=("entity_id", "size"))
u["products"] = L.groupby("unit")["product_id"].nunique()
u["basis_unit==unit"] = (L["price_basis_unit"] == L["unit"]).groupby(L["unit"]).all()
u["median_price_per_unit_USD"] = L.groupby("unit")["price_per_unit"].apply(lambda s: float(np.median(s.dropna().astype(float))))   # statistics only: float is fine here
display(u)
no_unit_price = int(L["price_per_unit"].isna().sum())
print("currency:", L["price_currency"].unique(), "| basis-quantity string forms:", L["price_basis_quantity"].value_counts().to_dict())
print("listings whose price cannot be stated per listing unit (basis unit != unit / missing / non-positive):", no_unit_price)
print("price bases comparable across listings (same currency AND same basis unit) only WITHIN a unit:", L.groupby("unit")[["price_currency", "price_basis_unit"]].nunique().max().to_dict())
print("quantity_increment forms:", L["quantity_increment"].value_counts().to_dict(), "| maximum_order_quantity null:", int(L.maximum_order_quantity.isna().sum()), "/", len(L))
D = commercial.parse_decimal
moq_gt_stock = int(sum(1 for m, s, st in zip(L.moq, L.stock, L.status) if st == "active" and D(m) is not None and D(s) is not None and D(m) > D(s)))
print("MOQ > stock among active listings (Decimal comparison):", moq_gt_stock)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for unit, color in zip(["KG", "PCS", "L", "M2", "M"], plotstyle.SERIES):
    v = L.loc[L.unit == unit, "price_per_unit"].dropna().astype(float)                  # float for plotting only
    axes[0].scatter(np.full(len(v), unit), v, s=14, color=color, alpha=0.7, linewidths=0)
axes[0].set_yscale("log"); axes[0].set_title("Price per basis unit (USD, log scale)"); axes[0].set_ylabel("USD per unit")
axes[1].hist(np.log10(L.stock.astype(float).clip(lower=0.5)), bins=24, color=plotstyle.SERIES[0], edgecolor=plotstyle.SURFACE)
axes[1].set_title("Stock per listing (log10; 0 plotted at -0.3)"); axes[1].set_xlabel("log10(stock)")
plotstyle.save(fig, FIG / "nb01_price_stock.png"); plt.show()
""")
md(r"""
**Findings (units / prices).** Prices are USD only; the price basis unit always equals the listing unit; basis quantities are stored in **three string
forms** (`1`, `1.000`, `1.000000`) so they are parsed with `Decimal` from the source string and never compared as text or float. `maximum_order_quantity` is null for all 932 listings
(nulls preserved, not filled). Prices span roughly two orders of magnitude *across* units, so a price filter is only meaningful within one unit and currency — a reason to keep
price **structured** rather than embed it in text. The helper `commercial.unit_price` returns `None` rather than convert units or currencies when the bases differ (none do in this release).

**H4 (scoped).** No Arabic script appears in any string cell of the eight canonical tables inspected above (counts in the scan table); every listing and company profile language tag is `en`.
This does **not** extend to tables or fields outside that scope (for example a future release or free-text user input). Arabic *queries* cannot succeed by lexical matching against this corpus.
**Source encoding defects (3 cells).** The market name `TÃ¼rkiye` and the descriptions of two importer companies (CMP-000105, CMP-000106) are mojibake: UTF-8 bytes `C3 BC` read as Latin-1. The intended text `Türkiye` is recovered
unambiguously (the only valid UTF-8 reading, round-trip identical, no marker left), so the **search projections** apply `projections.repair_mojibake` — deterministic and reversible, recorded in `projection_manifest.json["encoding_repairs"]`.
**Canonical data and the source repository are never modified**; the defect is still reported upstream. Only the market name reaches a projection (company `market_name`, `spec`, `text_C`); the two company descriptions contribute nothing
to any projection because their templated first sentence is removed by `strip_boilerplate` (and they are repaired before that step, for completeness). §14 shows which text changes: only `text_C` of those two companies (the spurious tokens `1` and `4rkiye`, which NFKC derives from the stray `¼`, are replaced by `rkiye`); `text_A`, `text_B`, `text_C_lite` and `text_D` are character-identical, so the frozen configurations (which use B or C_lite) cannot move.
""")

md(r"## 8. Product codes, identifiers and category structure")
code(r"""
codes = P["entity_code"]
print("type:", codes.map(type).unique(), "| lengths:", codes.str.len().value_counts().to_dict(), "| with leading zero:", int(codes.str.startswith('0').sum()))
as_int = codes.astype(int).astype(str)
print("codes that would CHANGE if mistakenly parsed as integers:", int((as_int != codes).sum()), "of", len(codes))
chapter = codes.str[:2]
fig, ax = plt.subplots(figsize=(10, 2.8))
cc = chapter.value_counts().sort_index(); ax.bar(cc.index, cc.values, color=plotstyle.SERIES[0], width=0.7)
ax.set_title("Products per HS chapter (first two code digits)"); ax.set_ylabel("products"); ax.tick_params(axis="x", labelrotation=90, labelsize=7)
plotstyle.save(fig, FIG / "nb01_chapters.png"); plt.show()
print("chapters represented:", chapter.nunique(), "| largest:", cc.sort_values(ascending=False).head(5).to_dict())
""")
md(r"""
**Finding.** Parsing codes as integers would corrupt a large share (every code with a leading zero: food and agriculture chapters 01–24). Codes must stay **strings**
and are indexed through a separate exact-match path, not embedded in free text. The 4-digit prefix (HS heading) is a natural hierarchy for code lookup.
""")

md(r"""
## 9. Text quality and representation comparison *(tests H2, H3)*
### 9.1 Where does the text come from, and how repetitive is it?
""")
code(r"""
def distinct_report(series, label):
    vc = series.value_counts()
    return {"field": label, "rows": len(series), "distinct": int(vc.size), "distinct_ratio": round(vc.size / len(series), 3),
            "most_common_count": int(vc.iloc[0]), "rows_in_repeated_values_%": round(100 * vc[vc > 1].sum() / len(series), 1)}
rep = pd.DataFrame([
    distinct_report(T["products"]["commercial_specification"].map(lambda s: s["display_name"]), "product display_name (raw)"),
    distinct_report(P["name"], "product name (boilerplate stripped)"),
    distinct_report(P["description"], "product reference_description"),
    distinct_report(T["listings"]["title"], "listing title (raw)"),
    distinct_report(L["name"], "listing name (boilerplate stripped)"),
    distinct_report(T["listings"]["description"], "listing description (raw)"),
    distinct_report(L["listing_description"], "listing description (stripped)"),
    distinct_report(CO["name"], "company name"),
    distinct_report(T["companies"]["description"], "company description (raw)"),
])
display(rep)
print("most repeated raw listing descriptions:"); display(T["listings"]["description"].value_counts().head(5).to_frame())
print("most repeated listing names:"); display(L["name"].value_counts().head(6).to_frame())
""")
code(r"""
gen = (P["name_raw"].str.startswith("Synthetic trade sample for")).sum()
print(f"{gen}/{len(P)} products carry the generic template 'Synthetic trade sample for <chapter heading>' as display name;",
      f"{len(P)-gen} have an individually written name.")
share = (L.groupby("name")["entity_id"].transform("size") > 1).mean()
print(f"{100*share:.1f}% of listings share their (cleaned) title with at least one other listing.")
""")


md(r"""
### 9.2 Representations A / B / C / C_lite (frozen) and D (experimental)
Definitions (fields are kept separately in the projection so later notebooks can boost them; full field-level provenance is in `artifacts/projections/projection_manifest.json`):

* **A** = `name` only
* **B** = `name` + reference description (listing grain *inherits* the product description through the canonical product key; company grain uses the portfolio product descriptions)
* **C** = B + specification/tag text (physical form, unit, tags, templated saleable-unit sentence; for companies role/business/industry/country)
* **C_lite** = C without the templated saleable-unit sentence — isolates the effect of boilerplate
* **D (experimental)** = *Structured Semantic Text*: one `Label: value` line per **present** verified descriptive field in a fixed order — product/listing: `Product`, `Description`, `Physical form`, `Tags`;
  company: `Company`, `Role`, `Business type`, `Portfolio focus`, `Portfolio`. Identifiers, product codes, markets/countries, prices, currencies, stock, MOQ, units and status stay **structured columns**.
  Boilerplate (saleable-unit sentence, "Synthetic demo …", the title prefix) is dropped; nothing is inferred, translated or LLM-written; missing fields are omitted, never fabricated.

For each grain we measure **coverage**, **duplicate structure** (distinguishing legitimately inherited text from entities that cannot be told apart), **nearest-neighbour similarity** (TF-IDF cosine, a *lexical diagnostic*), **length and vocabulary diversity**, and **template content**.
""")
code(r"""
PRO = {"product": P, "listing": L[L.catalog_visible].reset_index(drop=True), "company": CO}      # listing grain = 888 catalog-visible listings
PARENT = {"product": None, "listing": "product_id", "company": None}
rows, DUPKIND, EXACT = [], [], []
for grain, df in PRO.items():
    for r in proj.ALL_REPRESENTATIONS:
        texts = df[f"text_{r}"]
        ds = quality.duplicate_stats(texts); nn = quality.nn_similarity(texts, df[PARENT[grain]] if PARENT[grain] else None); ts = quality.text_stats(texts)
        k = quality.duplicate_kind(df, f"text_{r}", PARENT[grain])
        DUPKIND.append({"grain": grain, "rep": r, **k})
        ev = quality.exact_text_evidence(df, f"text_{r}", PARENT[grain]); EXACT.append({"grain": grain, "rep": r, **ev})
        row = {"grain": grain, "rep": r, "coverage_%": round(100 * (texts.str.len() > 0).mean(), 1), "distinct_texts": ds["unique_texts"],
               "distinct_ratio": round(ds["distinct_ratio"], 3), "duplicate_doc_%": ds["records_in_duplicate_groups_pct"], "vocab": ts["vocabulary"],
               "tokens_per_doc": ts["tokens_mean"], "type_token_ratio": round(ts["type_token_ratio"], 3), "mean_max_cosine_to_other": round(nn["nearest_neighbour"]["mean"], 3),
               # additive diagnostics (legacy columns above are unchanged in name, order and meaning)
               "duplicate_groups": ds["duplicate_groups"], "largest_duplicate_group": ds["largest_duplicate_group"], "singleton_texts": ds["singleton_texts"],
               "empty_texts": ds["empty_texts"], "nn_cos_mean": nn["nearest_neighbour"]["mean"], "nn_cos_median": nn["nearest_neighbour"]["median"],
               "nn_cos_p90": nn["nearest_neighbour"]["p90"], "nn_cos_p95": nn["nearest_neighbour"]["p95"], "nn_cos_min": nn["nearest_neighbour"]["min"],
               "nn_cos_ge_0.9999_%": nn["nearest_neighbour"]["share_identical_text_neighbour_pct"],   # cosine diagnostic only (NOT proof of identical text)
               "exact_twin_%": round(100 * ev["records_with_identical_text_twin"] / ev["records"], 1),                    # exact SHA-256 / string equality
               "nn_cos_mean_other_parent": nn.get("nearest_neighbour_other_parent", {}).get("mean"), "nn_cos_p95_other_parent": nn.get("nearest_neighbour_other_parent", {}).get("p95"),
               "chars_mean": ts["chars_mean"], "tokens_median": ts["tokens_median"], "hapax_share_of_vocab": ts["hapax_share_of_vocab"],
               "template_token_share_%": ts["template_token_share_of_text_pct"]}
        rows.append(row)
REPCMP = pd.DataFrame(rows)
DUPKIND = pd.DataFrame(DUPKIND)
LEGACY_COLS = ["grain", "rep", "coverage_%", "distinct_texts", "distinct_ratio", "duplicate_doc_%", "vocab", "tokens_per_doc", "type_token_ratio", "mean_max_cosine_to_other"]
print("Legacy comparison table (definitions unchanged):"); display(REPCMP[LEGACY_COLS])
print("Added diagnostics - duplicates and nearest-neighbour distribution (TF-IDF cosine; diagnostic only):")
display(REPCMP[["grain", "rep", "duplicate_groups", "largest_duplicate_group", "singleton_texts", "nn_cos_mean", "nn_cos_median", "nn_cos_p90", "nn_cos_p95", "nn_cos_min", "nn_cos_ge_0.9999_%", "exact_twin_%"]])
print("Length, vocabulary diversity and template content:"); display(REPCMP[["grain", "rep", "chars_mean", "tokens_median", "vocab", "type_token_ratio", "hapax_share_of_vocab", "template_token_share_%"]])
""")
md(r"""
### Duplicate **text** is not duplicate **entity**
Listings of one product legitimately inherit one text. The split below separates duplicate-text groups whose members share one parent product (*inherited text — expected*) from groups whose members are
**distinct entities** (*the representation cannot tell different products/companies apart*). It also reports how close each listing is to its nearest neighbour **from a different product**.
""")
code(r"""
display(DUPKIND.pivot(index="grain", columns="rep", values=["groups_same_parent_legitimate", "groups_across_distinct_entities"]))
EXACT = pd.DataFrame(EXACT)
LEX_EXACT = EXACT[EXACT.grain == "listing"].set_index("rep")
print("Listing grain - EXACT evidence (SHA-256 of the text; plain string equality cross-checked; no cosine involved):")
display(LEX_EXACT[["records", "distinct_texts_by_hash", "distinct_texts_by_string", "hash_equals_string_equality", "records_with_identical_text_twin", "records_without_twin",
                   "parents", "parents_with_a_single_text", "parents_with_several_texts", "hashes_spanning_several_parents", "records_in_cross_parent_hash_groups"]])
assert LEX_EXACT.hash_equals_string_equality.all() and (LEX_EXACT.parents_with_several_texts == 0).all() and (LEX_EXACT.records_without_twin == 0).all()
lst = REPCMP[REPCMP.grain == "listing"].set_index("rep")
display(lst[["nn_cos_mean", "nn_cos_mean_other_parent", "nn_cos_p95_other_parent"]].rename(columns={"nn_cos_mean": "NN incl. sibling listings", "nn_cos_mean_other_parent": "NN other product (mean)", "nn_cos_p95_other_parent": "NN other product (P95)"}))
""")
code(r"""
cov = []
for grain, fields in {"product": {"name": "name", "reference description": "description", "physical form": "physical_form", "tags (from listings)": "tags", "spec_lite": "spec_lite"},
                      "listing": {"name": "name", "inherited description": "description", "listing description (after boilerplate)": "listing_description", "tags": "tags", "spec_lite": "spec_lite"},
                      "company": {"name": "name", "portfolio descriptions": "description", "portfolio headings": "portfolio_headings", "role": "role", "business type": "business_type"}}.items():
    cov.append(quality.field_presence(PRO[grain], fields).assign(grain=grain))
COVERAGE = pd.concat(cov)[["grain", "field", "present", "missing", "present_pct"]]
display(COVERAGE)
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), sharey=True)
for ax, grain in zip(axes, PRO):
    d = REPCMP[REPCMP.grain == grain].set_index("rep")
    ax.bar(d.index, d["distinct_ratio"], color=[plotstyle.color_for(r) for r in d.index], width=0.62)
    ax.set_title(f"{grain}: distinct text ratio"); ax.set_ylim(0, 1.1); plotstyle.label_bars(ax, "{:.2f}"); ax.grid(axis="x", visible=False)
plotstyle.save(fig, FIG / "nb01_distinct_ratio.png"); plt.show()
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), sharey=True)
for ax, grain in zip(axes, PRO):
    d = REPCMP[REPCMP.grain == grain].set_index("rep")
    col_mean, col_p95 = ("nn_cos_mean_other_parent", "nn_cos_p95_other_parent") if grain == "listing" else ("nn_cos_mean", "nn_cos_p95")
    ax.bar(d.index, d[col_mean], color=[plotstyle.color_for(r) for r in d.index], width=0.62, label="mean")
    ax.scatter(d.index, d[col_p95], marker="D", s=26, color=plotstyle.INK2, zorder=3, label="P95")
    ax.set_title(f"{grain}: nearest-neighbour cosine" + (" (other product)" if grain == "listing" else "")); ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False)
    if grain == "product": ax.legend(loc="upper left", fontsize=8)
plotstyle.save(fig, FIG / "nb01_indistinguishability.png"); plt.show()
""")
md(r"""
**Reading the charts.** *Distinct ratio* (higher = better) is the share of distinct texts; *nearest-neighbour cosine* (lower = documents easier to tell apart; bars = mean, diamonds = 95th percentile) is a **lexical
TF-IDF diagnostic**. For listings the bars use the neighbour from a **different product**, because sibling listings of one product are textually identical by construction (see the duplicate split above).
Neither chart ranks embedding quality. Observations are summarised in §13.

### 9.3 Representative examples and the most repeated phrases
""")
code(r"""
ex_codes = ["330300", "392330", "851830", "020230", "570500"]
for code_ in ex_codes[:3]:
    r = P[P.entity_code == code_].iloc[0]
    print(f"--- product {code_} ---")
    for rep_ in ("A", "B", "C", "D"):
        print(f"[{rep_}] " + r["text_" + rep_][:330].replace("\n", "  |  "))
lst_ = L[L.catalog_visible].sort_values("entity_id").iloc[[0, 400]]
for _, r in lst_.iterrows():
    print(f"--- listing {r.entity_code} (product {r.product_code}, {r.status}) ---")
    for rep_ in ("B", "D"):
        print(f"[{rep_}] " + r["text_" + rep_][:300].replace("\n", "  |  "))
r = CO.iloc[3]; print(f"--- company {r.entity_code} ---"); print("[D] " + r["text_D"].replace("\n", "  |  ")[:400])
for rep_ in ("C", "D"):
    print(f"\nmost repeated 3-word phrases, product grain, representation {rep_}:"); display(quality.repeated_phrases(P[f"text_{rep_}"], 3, 4))
""")

code(r"""
# Zipf-style view of the vocabulary and which tokens are "template" tokens (appear in a large fraction of documents)
from collections import Counter
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for grain, df in PRO.items():
    dfc = Counter(t for text in df["text_C"] for t in set(textnorm.tokenize(text, textnorm.N1)))
    freq = np.array(sorted(dfc.values(), reverse=True))
    axes[0].plot(range(1, len(freq) + 1), freq, color=plotstyle.color_for(grain), label=grain, linewidth=1.6)
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel("token rank"); axes[0].set_ylabel("document frequency"); axes[0].set_title("Document-frequency distribution (representation C)"); axes[0].legend()
dfc = Counter(t for text in PRO["listing"]["text_C"] for t in set(textnorm.tokenize(text, textnorm.N1)))
top = pd.Series(dfc).sort_values(ascending=False).head(12)
axes[1].barh(top.index[::-1], (100 * top / len(PRO["listing"])).values[::-1], color=plotstyle.SERIES[0], height=0.6)
axes[1].set_title("Listing grain: most common tokens (% of docs)"); axes[1].set_xlabel("% of documents")
plotstyle.save(fig, FIG / "nb01_vocab.png"); plt.show()
TEMPLATE_TOKENS = {g: [t for t, n in Counter(t for text in df["text_C"] for t in set(textnorm.tokenize(text, textnorm.N1))).items() if n / len(df) >= 0.25] for g, df in PRO.items()}
print("tokens present in >=25% of documents (template-like, little discriminative value):"); print({g: sorted(v) for g, v in TEMPLATE_TOKENS.items()})
""")

md(r"## 10. Company grain")
code(r"""
print(CO["role"].value_counts().to_dict(), "| business types:", CO["business_type"].value_counts().to_dict())
print("portfolio size:", CO["portfolio_size"].value_counts().sort_index().to_dict())
print("companies with >=1 catalog-visible listing:", int((CO.visible_listing_count > 0).sum()), "(= suppliers:", int((CO.role == 'supplier').sum()), ")")
print("importer listings (should be 0):", int(CO.loc[CO.role == 'importer', 'visible_listing_count'].sum()))
display(CO[["entity_code", "name", "role", "market_name", "portfolio_size"]].head(5))
print("company description raw examples:", T["companies"]["description"].head(2).tolist(), "-> after boilerplate removal:", CO['spec'].head(1).tolist())
""")
md(r"""
Company text is almost entirely template: the descriptions carry only the country and role. **All discriminating product content for a company arrives through its portfolio** (joined by `source_product_code`),
so company-grain search is only as good as that join. Companies are documented as *either* supplier *or* importer, never both.

## 11. Field mapping — what is text, what stays structured, what is provenance
""")
code(r"""
FIELD_MAP = [
 # grain, source field(s), projection role, treatment
 ("product", "products.external_id", "identifier", "canonical entity_id"),
 ("product", "products.source_product_code", "identifier+exact-match key", "string, leading zeros preserved; NOT embedded in text"),
 ("product", "commercial_specification.display_name", "text: name", "boilerplate prefix stripped for text; raw kept as name_raw"),
 ("product", "products.reference_description", "text: description", "verbatim; heading = text before first colon"),
 ("product", "physical_form, unit, listing tags, saleable_unit_definition", "text: spec / spec_lite", "words only; saleable_unit_definition is templated (C only)"),
 ("product", "unit, allowed_uoms", "structured filter", "kept as columns"),
 ("product", "is_synthetic, release_id", "provenance", "carried on every row"),
 ("listing", "listings.external_id / display_code", "identifier / exact-match key", "canonical id; LST- code exact lookup"),
 ("listing", "listings.title", "text: name", "boilerplate stripped; raw kept"),
 ("listing", "product.reference_description (via product_external_id)", "text: description", "inherited by canonical join, documented"),
 ("listing", "listings.description, tags, physical_form", "text: spec", "templated; tags are 13 coarse groups"),
 ("listing", "status", "structured filter + visibility", "catalog_visible / commercially_active flags"),
 ("listing", "market_code, unit", "structured filter", "numeric market key; name only for display"),
 ("listing", "price (amount, currency, basis_quantity, basis_unit)", "structured filter", "strings kept; per-unit price via Decimal"),
 ("listing", "stock, moq, quantity_increment, maximum_order_quantity", "structured filter", "strings kept; nulls preserved"),
 ("listing", "supplier_external_id, product_external_id", "foreign keys", "never embedded in text"),
 ("company", "companies.external_id / display_code / name", "identifier / text: name", "CMP- code exact lookup"),
 ("company", "portfolio product reference descriptions (company_products)", "text: description", "joined via source_product_code"),
 ("company", "role, business_type, industry_group, market (country name)", "text: spec + structured filter", "role/market are also exact filters"),
 ("ALL", "Representation D (experimental): labelled lines from verified descriptive fields", "text: structured semantic text (additive)", "fixed field order per grain, missing fields omitted; field-level provenance in projection_manifest.json"),
 ("ALL", "material / category taxonomy / certifications / lead time / packaging", "ABSENT", "not in the release; NOT fabricated"),
]
FM = pd.DataFrame(FIELD_MAP, columns=["grain", "source", "role_in_search", "treatment"]); display(FM)
""")

md(r"## 12. Write artifacts, prove deterministic regeneration, and prove the source is unchanged")
code(r"""
outdir = cfgmod.artifact_dir("projections")
PROJ = proj.build_all_projections(T, C["documented_release_id"])
manifest = proj.write_projections(PROJ, outdir, REPORT["release_id"], REPORT["research_release_fingerprint"])
cfgmod.write_json(outdir / "field_mapping.json", [dict(zip(["grain", "source", "role_in_search", "treatment"], r)) for r in FIELD_MAP])
REPCMP.to_csv(outdir / "representation_comparison.csv", index=False, lineterminator="\n")
print({g: (v["rows"], v["sha256"][:12]) for g, v in manifest["projections"].items()})
""")
md(r"""
### 12.1 Reproducibility: independent regeneration, compared by file hash
`DataFrame.equals()` cannot prove byte-identical artifacts (it ignores column dtypes, line endings, key order and serialisation). Instead the projections are generated **twice in two separate Python processes**
with different `PYTHONHASHSEED` values into two fresh temporary directories, through the same CLI that any consumer can run, and the **file inventories and SHA-256 hashes** are compared with each other and with the files shipped in `artifacts/projections`.
Only deterministic content is compared: the projection files and manifest contain no timestamps, host data or runtime measurements (those live in `environment_nb01.json`, which is excluded on purpose).
""")
code(r"""
import tempfile
runs = {}
with tempfile.TemporaryDirectory(prefix="globiq_repro_") as tmp:
    for seed in ("11", "22"):
        out = Path(tmp) / f"run_{seed}"
        subprocess.run([sys.executable, "-m", "globiq_search.projections", "--out", str(out)], check=True, cwd=tmp,
                       env={**os.environ, "PYTHONPATH": str(cfgmod.WORKSPACE_ROOT / "src"), "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"})
        runs[seed] = proj.inventory_hashes(out)
shipped = {k: v for k, v in proj.inventory_hashes(outdir).items() if k in runs["11"]}
REPRO = pd.DataFrame({"run A (hashseed 11)": runs["11"], "run B (hashseed 22)": runs["22"], "shipped artifact": shipped})
REPRO["A == B"] = REPRO["run A (hashseed 11)"] == REPRO["run B (hashseed 22)"]
REPRO["A == shipped"] = REPRO["run A (hashseed 11)"] == REPRO["shipped artifact"]
display(REPRO.assign(**{c: REPRO[c].str[:16] for c in REPRO.columns[:3]}))
print("same file inventory:", runs["11"].keys() == runs["22"].keys() == shipped.keys(), "| all hashes equal:", bool(REPRO[["A == B", "A == shipped"]].all().all()))
assert runs["11"] == runs["22"] == shipped, "projection generation is NOT deterministic"
""")
code(r"""
AFTER = release.repo_file_hashes(DATA_ROOT)
DIFF = release.diff_hashes(BEFORE, AFTER)
print("data repository file diff (baseline vs now):", DIFF)
assert not DIFF["added"] and not DIFF["removed"] and not DIFF["modified"], "SOURCE REPOSITORY CHANGED"
""")


md(r"## 13. Findings, recommended candidate representations, limitations")
code(r"""
d = REPCMP.set_index(["grain", "rep"])
lines = []
for g in PRO:
    nn_col = "nn_cos_mean_other_parent" if g == "listing" else "nn_cos_mean"
    lines.append(f"- **{g}** - distinct-text ratio " + ", ".join(f"{r}={d.loc[(g, r), 'distinct_ratio']:.3f}" for r in proj.ALL_REPRESENTATIONS) +
                 f"; nearest-neighbour cosine ({'other product' if g == 'listing' else 'any other document'}) mean " + ", ".join(f"{r}={d.loc[(g, r), nn_col]:.3f}" for r in proj.ALL_REPRESENTATIONS) +
                 f"; template-token share % " + ", ".join(f"{r}={d.loc[(g, r), 'template_token_share_%']:.1f}" for r in proj.ALL_REPRESENTATIONS) + ".")
display(Markdown("**Measured representation effects (from §9.2; lexical diagnostics only):**\n\n" + "\n".join(lines)))
ex = EXACT[EXACT.grain == "listing"].set_index("rep")
display(Markdown("**Listing grain, exact-duplicate evidence (SHA-256 / string equality, not cosine):** " + "; ".join(
    f"{r}: {int(ex.loc[r, 'distinct_texts_by_hash'])} distinct texts, {int(ex.loc[r, 'records_with_identical_text_twin'])}/{int(ex.loc[r, 'records'])} listings have a byte-identical twin, "
    f"{int(ex.loc[r, 'parents_with_a_single_text'])}/{int(ex.loc[r, 'parents'])} products have one text across all their listings, {int(ex.loc[r, 'hashes_spanning_several_parents'])} texts span several products"
    for r in proj.ALL_REPRESENTATIONS) + ". TF-IDF cosine is reported elsewhere only as a lexical diagnostic."))
""")


md(r"""
## 14. Downstream compatibility with Notebook 02 / Notebook 03 — read-only smoke tests
NB02 (provisional judgments) and NB03 (lexical benchmark) bind to this notebook through the **release fingerprint**, the **canonical entity IDs** and the **projection text columns A/B/C/C_lite**.
This section checks those contracts. It does **not** change qrels or splits, does **not** re-tune anything, does **not** re-run the NB03 benchmark, and never reads held-out (test) labels —
the held-out files are only *hash-checked* against the evaluation manifest. The smoke retrieval re-ranks a handful of **development** queries with the frozen configurations and compares them with the stored NB03 results.
""")
code(r"""
from collections import defaultdict
from itertools import permutations
from globiq_search.benchmark import Retriever, RunConfig
EVAL, LEX = cfgmod.ARTIFACTS / "evaluation", cfgmod.ARTIFACTS / "lexical"
EM = json.loads((EVAL / "evaluation_manifest.json").read_text(encoding="utf-8"))
FROZEN = json.loads((LEX / "frozen_lexical_config.json").read_text(encoding="utf-8"))
DEV_Q = cfgmod.read_jsonl(EVAL / "queries_dev.jsonl"); DEV_R = cfgmod.read_jsonl(EVAL / "qrels_dev.jsonl")
compat = []
def add(name, ok, detail=""): compat.append({"check": name, "passed": bool(ok), "detail": detail})

add("NB02 evaluation manifest binds to the current release fingerprint", EM["release_fingerprint"] == REPORT["research_release_fingerprint"], EM["release_fingerprint"][:23])
add("NB02 manifest release id == current release id", EM["release_id"] == REPORT["release_id"])
add("NB03 frozen config binds to the same release fingerprint", FROZEN["release_fingerprint"] == REPORT["research_release_fingerprint"])
add("NB03 frozen config binds to the NB02 dataset fingerprint", FROZEN["dataset_fingerprint"] == EM["dataset_fingerprint"], EM["dataset_fingerprint"][:23])
add("NB02 label/query files unchanged (SHA-256 vs manifest; held-out files hashed only, not read)",
    all(hashlib.sha256((EVAL / n).read_bytes()).hexdigest() == h for n, h in EM["files"].items()))
add("owner approval was not fabricated (no approval.json)", not (EVAL / "approval.json").exists() and EM["owner_approved"] is False)
add("every Wave-1 projection column still exists in every grain (additive-only change)",
    all(set(proj.WAVE1_COLUMNS[g]) <= set(PROJ[g].columns) for g in PROJ), str({g: sorted(set(PROJ[g].columns) - set(proj.WAVE1_COLUMNS[g])) for g in PROJ}))
add("text_A/B/C/C_lite columns present for every grain", all(f"text_{r}" in PROJ[g].columns for g in PROJ for r in proj.REPRESENTATIONS))
ids = {g: set(df["entity_id"]) for g, df in PROJ.items()}
add("every dev qrel entity id exists in a projection (canonical IDs preserved)", all(any(r["entity_id"] in s for s in ids.values()) for r in DEV_R), f"{len(DEV_R)} dev judgments")
add("every frozen-config representation exists in the projections", all(c["representation"] in {f"{r}" for r in proj.ALL_REPRESENTATIONS} for c in FROZEN["configs"].values()))
add("projection cardinality unchanged (279 / 932 / 500)", {g: len(df) for g, df in PROJ.items()} == {"product": 279, "listing": 932, "company": 500})
""")
code(r"""
stored = defaultdict(list)
for r in cfgmod.read_jsonl(LEX / "dev_ranked_results_top10.jsonl"): stored[(r["run"], r["query_id"])].append((r["rank"], r["entity_id"]))
stored_keys = {k for k, _ in stored}
RET = Retriever(PROJ, textnorm.NORMALIZATIONS)
SMOKE_Q = DEV_Q[:20]                                         # first 20 development queries, all frozen configurations
smoke = []
for name, c in FROZEN["configs"].items():
    items = [(k, tuple(v) if isinstance(v, list) else v) for k, v in c["params"].items()]
    cfg = next((RunConfig(c["method"], c["representation"], c["norm"], c["spell"], tuple(c["weights"].items()), tuple(p), c["apply_filters"])
                for p in permutations(items) if RunConfig(c["method"], c["representation"], c["norm"], c["spell"], tuple(c["weights"].items()), tuple(p), c["apply_filters"]).key() in stored_keys), None)
    if cfg is None:
        smoke.append({"config": name, "run_key": None, "queries": 0, "identical_top10": 0}); continue
    same = sum([i for _, i in sorted(stored.get((cfg.key(), q["query_id"]), []))] == [i for i, _ in RET.search(q, cfg, k=100)[:10]] for q in SMOKE_Q)
    smoke.append({"config": name, "run_key": cfg.key(), "queries": len(SMOKE_Q), "identical_top10": same})
SMOKE = pd.DataFrame(smoke); display(SMOKE)
add("frozen configurations round-trip to the stored NB03 run keys", bool(SMOKE.run_key.notna().all()))
add("re-ranking development queries reproduces the stored NB03 top-10 exactly (all 6 frozen configs x 20 queries)", bool((SMOKE.queries == SMOKE.identical_top10).all()), f"{int(SMOKE.identical_top10.sum())}/{int(SMOKE.queries.sum())}")
rawc = {r["entity_id"]: r["raw"] for r in manifest["encoding_repairs"]}
def _raw_form(row, col): return row[col].replace(next(r["repaired"] for r in manifest["encoding_repairs"] if r["entity_id"] == row["entity_id"]), rawc[row["entity_id"]])
cmp_rows = PROJ["company"][PROJ["company"].entity_id.isin(rawc)]
add("encoding repair touches only the documented company rows (2) and their market_name/spec/text_C fields", len(manifest["encoding_repairs"]) == 2 and len(cmp_rows) == 2 and
    all(not quality.MOJIBAKE.search(str(cmp_rows[c].iloc[0])) for c in ("market_name", "spec", "text_C")))
add("text_A/B/C_lite/D are character-identical to their unrepaired form (the repair cannot reach them)", all(_raw_form(row, f"text_{r}") == row[f"text_{r}"] for _, row in cmp_rows.iterrows() for r in ("A", "B", "C_lite", "D")))
# text_C is the ONE changed text: NFKC turns the stray '¼' of the mojibake into '1⁄4', so the raw form tokenizes to the spurious tokens '1' and '4rkiye'; the repaired form gives 'rkiye'.
tok_delta = {n.name: sorted({t for _, row in cmp_rows.iterrows() for t in set(textnorm.tokenize(_raw_form(row, "text_C"), n)) ^ set(textnorm.tokenize(row["text_C"], n))}) for n in textnorm.NORMALIZATIONS.values()}
print("token difference raw vs repaired text_C (2 companies), per normalization:", tok_delta)
add("repair replaces exactly the spurious tokens '1' and '4rkiye' by 'rkiye' in text_C of the 2 companies, under every normalization (N0-N3)", all(v == ["1", "4rkiye", "rkiye"] for v in tok_delta.values()))
add("frozen A/B/C_lite configurations cannot change: none of the six frozen configs uses text_C (they use B or C_lite)", all(c["representation"] in ("B", "C_lite") for c in FROZEN["configs"].values()))
COMPAT = pd.DataFrame(compat); display(COMPAT.assign(passed=COMPAT.passed.map({True: "PASS", False: "FAIL"})))
STALE = [] if COMPAT.passed.all() else COMPAT[~COMPAT.passed].check.tolist()
print("stale / affected downstream results:", STALE or "none - Representation D and the extra projection columns are additive; the encoding repair alters only text_C of two companies (spurious tokens 1 / 4rkiye replaced by rkiye); no frozen configuration uses text_C; no NB02/NB03 input changed.")
""")


md(r"## 15. Acceptance check and report")
code(r"""
ACCEPT = [
    ("Source dataset unchanged", "PASS" if not any(DIFF.values()) else "FAIL", f"{len(AFTER)} data-repository files hashed before/after"),
    ("Official validator status accurately reported", "FAILED (documented, unresolved upstream)", f"rc={OFFICIAL['returncode']}; causes: mixed CRLF/LF pins, missing git-ignored data/processed"),
    ("Release content validated independently", "PASS" if REPORT["all_passed"] else "FAIL", f"{len(checks)} consumer-side checks"),
    ("No unexplained orphans / join multiplication", "PASS" if (AUDIT.orphans == 0).all() and (AUDIT.row_multiplication == 0).all() else "FAIL", "join audit + 21 FK + PK checks"),
    ("Canonical IDs and existing representations preserved", "PASS" if COMPAT.passed.all() else "FAIL", "legacy digest test + compatibility section"),
    ("Representation D implemented and documented", "PASS", "projection_manifest.json -> representations.experimental_D"),
    ("Deterministic projection hashes match", "PASS" if (REPRO[["A == B", "A == shipped"]].all().all()) else "FAIL", "two independent processes + shipped files"),
    ("NB02/NB03 compatibility assessed", "PASS" if COMPAT.passed.all() else "FAIL", f"{int(COMPAT.passed.sum())}/{len(COMPAT)} checks; stale results: {STALE or 'none'}"),
]
ACCEPT = pd.DataFrame(ACCEPT, columns=["criterion", "status", "evidence"]); display(ACCEPT)
quality_report = {
  "release": {"id": REPORT["release_id"], "research_release_fingerprint": REPORT["research_release_fingerprint"], "validation_layers": LAYERS.to_dict("records"),
              "independent_verification_passed": REPORT["all_passed"], "consumer_checks": len(checks), "official_validator_returncode": OFFICIAL["returncode"]},
  "counts": counts.set_index("table")["rows"].to_dict(),
  "joins": {"orphans_total": int(AUDIT["orphans"].sum()), "row_multiplication_total": int(AUDIT["row_multiplication"].astype(int).sum())},
  "status": L["status"].value_counts().to_dict(), "catalog_visible": int(L.catalog_visible.sum()), "commercially_active": int(L.commercially_active.sum()),
  "inactive_with_positive_stock": int(((~L.catalog_visible) & (L.has_positive_stock == True)).sum()),
  "languages": {"listing": T["listings"]["language"].value_counts().to_dict(), "arabic_cells_by_table": has_ar, "scope": SCAN[["table", "string_cells_inspected"]].to_dict("records")},
  "nulls": PROF[PROF.nulls > 0][["table", "field", "nulls"]].to_dict("records"),
  "source_defects": {"cells_with_mojibake": [[t, c, v] for t, c, v in moji], "mojibake_repair": json.loads(MOJI_DF.to_json(orient="records", force_ascii=False)),
                     "mojibake_repair_scope": "search projections only; canonical data unchanged", "encoding_repairs_in_projections": manifest["encoding_repairs"], "basis_quantity_string_forms": L["price_basis_quantity"].value_counts().to_dict(),
                     "generic_product_names": int(gen), "maximum_order_quantity_null": int(L.maximum_order_quantity.isna().sum())},
  "representation_quality": json.loads(REPCMP.to_json(orient="records")), "exact_text_evidence": json.loads(EXACT.to_json(orient="records")), "duplicate_kind": json.loads(DUPKIND.to_json(orient="records")),
  "field_coverage": json.loads(COVERAGE.to_json(orient="records")), "template_tokens": TEMPLATE_TOKENS,
  "reproducibility": {"files": json.loads(REPRO.to_json(orient="index")), "identical": True, "compared": "separate processes, PYTHONHASHSEED 11 vs 22, SHA-256"},
  "downstream_compatibility": {"checks": json.loads(COMPAT.to_json(orient="records")), "stale": STALE, "smoke_retrieval": json.loads(SMOKE.to_json(orient="records"))},
  "acceptance": json.loads(ACCEPT.to_json(orient="records")), "source_unchanged": True, "data_repo_files_hashed": len(AFTER),
}
cfgmod.write_json(cfgmod.REPORTS / "01_data_quality_report.json", quality_report)
print("wrote reports/01_data_quality_report.json")
""")


md(r"""
### Findings (each tied to the numbers above)
1. **Release integrity (H1 ✔).** The consumer-side layer passes all of its checks: documented release ID and pointer hash, every artifact's SHA-256 and size after CRLF→LF folding, all ten JSON Schemas, expected counts, primary-key uniqueness, 21 foreign-key references and many-to-one cardinality. The join audit has zero orphans and zero row multiplication, and the semantic agreement checks have zero violations. The raw-byte layer fails for every artifact (`core.autocrlf=true`), the official validator fails (finding 2); content integrity is unaffected.
2. **The official validator FAILED and the failure is unresolved.** Three independent causes were isolated (§1.1): CRLF working-tree bytes against LF-pinned planning hashes; a source repository whose pins mix LF and CRLF (15 tracked files are committed with CRLF, so a pure-LF checkout fails at the schema pin); and git-ignored upstream inputs (`data/processed/...`) that this clone lacks. Nothing in the data repository was modified to force a pass.
3. **Listing text cannot separate listings of the same product (H2 ✔).** The 888 catalog-visible listings carry only **279 distinct texts** under B, C, C_lite and D (distinct ratio 0.314) and 208 under A (0.234). **Exact string / SHA-256 equality** (not cosine) shows that every one of the 888 listings has at least one byte-identical twin under every representation, and that all listings of one product carry exactly one text (279/279 products). Under B–D each text belongs to exactly one product, so all 279 duplicate groups are sibling listings (legitimate inheritance). Under A, 48 identical-title groups span *different* products (see the exact table above for the listing count), which is a genuine loss of information. Ordering inside a product must therefore come from structured fields, never from text.
4. **Product grain: the reference description is the load-bearing text; specification text adds repetition (H3 partly refuted).** With A, 48 duplicate groups (largest 5) contain 119 of 279 products (42.7%) that cannot be told apart by name; B, C, C_lite and D make all 279 texts unique. Mean nearest-neighbour cosine is lowest for B (0.486), then D (0.520), C_lite (0.521), C (0.565), A (0.612). The 95th percentile is about 0.96 for B–D, so a minority of products still have a near-twin (sibling HS headings). C raises the share of template-like tokens to 53.0% (B: 22.9%).
5. **Representation D (H6 ✔, scoped).** D contains no identifier, market, price, stock, MOQ, unit or status content (automated tests, §9.2 exclusion list). On the TF-IDF diagnostic it is less repetitive than C at every grain (product 0.520 vs 0.565; listing, neighbour from another product, 0.514 vs 0.558; company 0.742 vs 0.865), about equal to C_lite at product and listing grain, and **not** better than B at product or listing grain (0.486 and 0.482). At company grain D is shorter (median 28 tokens vs 51 for B; vocabulary 898 vs 1,636) because it carries portfolio *headings*, not full descriptions. Caveat: D's own labels (`Product`, `Description`, …) are tokens in almost every document, so its template-token share (product 48.4%, company 60.7%) overstates boilerplate. **Whether D helps an embedding model is not tested here** and is deferred to Notebook 04.
6. **Company text.** The company name alone (A) is distinctive (nearest-neighbour 0.271) but carries no product meaning; all descriptive content arrives through the portfolio join. Company descriptions themselves are templated boilerplate (country and role only).
7. **Arabic (H4 ✔, scoped).** Zero cells with Arabic script in any string cell of the eight inspected canonical tables (counts in the §7 scan table); every language tag is `en`. This statement does not extend beyond those tables and fields. Lexical search cannot serve Arabic queries on this corpus.
8. **Visibility, activity and eligibility are distinct (H5 ✔).** 888 listings are catalog-visible, 792 are commercially active (status active **and** positive stock, compared with `Decimal`), and 22 inactive listings still hold positive stock. No listing has a missing stock value (a missing value would be kept as unknown, never as zero).
9. **Structured fields stay structured and exact.** Prices, stock and MOQ are decimal strings parsed with `Decimal`; basis quantity appears in three string forms (`1`, `1.000`, `1.000000`); `maximum_order_quantity` is null for all 932 listings; product codes are strings and 6-digit codes with leading zeros would be corrupted by integer parsing; per-unit prices are returned only when basis unit equals listing unit.
10. **Coverage and source defects.** No product, listing or company is missing a description, specification word, tag or name, and no representation is empty. Listing "descriptions" are only 23 distinct templated sentences. 233 of 279 product names are generic templates. Mojibake (`TÃ¼rkiye`) appears in one market name and in the descriptions of two importer companies (CMP-000105, CMP-000106). The intended text `Türkiye` is recovered deterministically and reversibly **in the search projections only** (manifest `encoding_repairs`; affects company `market_name`, `spec` and `text_C` for those two companies; the only token effect is that spurious `1` and `4rkiye` become `rkiye` in `text_C`; A, B, C_lite and D are character-identical). The canonical records stay untouched and the defect is still reported upstream. A duplicated word (`Synthetic Synthetic`) appears in one product name and three listing titles; it is a source defect, not corrected here.

### Candidate representations for the next phase (not a selection)
* **Product:** B (name + reference description) as the primary candidate; D and C_lite as the competing structured/specification variants; A as a lower bound; C mainly as a boilerplate control. Product codes via a separate exact-match path.
* **Listing:** B or D with the *inherited* product description; keep status/market/price/stock/MOQ as structured filters. Text ranks products; structure orders their listings.
* **Company:** B (portfolio descriptions) and D (compact, portfolio headings); role and country are better as exact filters than as text.
* The choice is **not** made here. Notebook 04 must decide with relevance labels and embedding models, not with the diagnostics above.

### Limitations
* Entirely synthetic and template-generated: vocabulary and text diversity are far narrower than a real catalog; nothing here generalises to real-world quality.
* Product names derive from HS chapter headings, so lexical similarity partly mirrors the HS hierarchy.
* TF-IDF nearest-neighbour similarity is a lexical repetition diagnostic; it is **not** a measure of embedding quality or retrieval quality.
* Price, stock and MOQ distributions are synthetic. Historical trade counts were not used (no reputation or demand inference).
* Material, category taxonomy, certification, lead time and packaging do not exist in the release; none were inferred.
* Byte-identical reproducibility covers the projection files and manifest only; `environment_nb01.json` (timestamps, host data) is excluded by design.
* The official validator remains unresolved on this checkout; consumer-side validation substitutes for, but is not identical to, the repository's own pipeline checks.
""")
