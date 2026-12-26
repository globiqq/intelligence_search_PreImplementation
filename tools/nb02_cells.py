FILENAME = "02_search_evaluation_dataset.ipynb"
CELLS = []
def md(t): CELLS.append(("md", t))
def code(t): CELLS.append(("code", t))

md(r"""
# Notebook 02 — Search Evaluation Dataset (v2 hardening, English-first)
**Wave 1 · depends on Notebook 01 (latest verified projections)** · every judgment in this notebook is **PROVISIONAL** until the owner approves it.

**Scope of this version.** Current research direction: *English-first semantic search with embedding models*. Arabic, Egyptian-dialect, mixed-language and cross-lingual evaluation are **deferred** to a separate pre-release phase. Existing Arabic / mixed queries are **preserved but excluded** (`eval_scope = deferred_non_english`); they are not translated, expanded or scored here.
The marketplace is a functional demonstration layer, so the dataset favours quality and independent query families over volume.

## Research question
> How will we judge retrieval quality **independently of the algorithm** being judged — and can we trust the labels?

## Hypotheses
| # | Hypothesis | Test |
|---|---|---|
| H1 | With only 279 products, relevance can be judged **exhaustively**, so no algorithm influences the truth — *if* the author's concept maps are right. | §3, §5 |
| H2 | The 239 lexical-pool pairs flagged in Wave 1 are mostly noise, but a few are genuinely missing marginal neighbours and a few existing grades are wrong. | §5.1–§5.2 |
| H3 | Semantic relevance and commercial eligibility can be separated, with explicit strict/inclusive boundaries, negation and unverifiable constraints. | §7 |
| H4 | Dev/test can be separated by **semantic cluster** (shared relevant products), not just by topic label. | §8 |
| H5 | Every judgment can be re-derived from canonical data independently of the projections. | §10 |

## Non-negotiable principles
* **No algorithm rank, score or allocated offer is ever used as relevance truth.**
* **Unjudged ≠ irrelevant.** An entity with an explicit grade-0 row is *judged irrelevant*; an entity with no row is *unjudged* and is treated as non-relevant only under the query's declared exhaustive scope (§5.3).
* **Dev and held-out test are separated by query family and by semantic cluster.** No retrieval method is tuned on held-out judgments.
* Test labels are **not frozen and not approved**; all rows are drafts for the owner's manual review (§14).
* Synthetic evaluation does **not** establish real-world retrieval quality.
""")

code(r"""
import os, sys, json, hashlib
from collections import Counter
sys.path.insert(0, os.path.abspath("../src"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from decimal import Decimal
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from globiq_search import config as cfgmod, release, loader, projections as proj, textnorm, plotstyle, evalset as E, query_bank as qb, metrics as M
plotstyle.apply()
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 100); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 120)
FIG = cfgmod.REPORTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
C = cfgmod.load_config(); np.random.seed(C["seed"])
DATA_ROOT = cfgmod.resolve_data_root(C)
EVAL_DIR = cfgmod.artifact_dir("evaluation")
BEFORE = release.repo_file_hashes(DATA_ROOT)
print("seed:", C["seed"], "| data root:", DATA_ROOT)
""")

md(r"""
## 1. Input validation (dependency on Notebook 01)
We re-verify the release fingerprint and check that the projection artifacts written by Notebook 01 belong to the **same** release.
""")
code(r"""
REPORT = release.verify_release(DATA_ROOT, C)
NB01 = json.loads((cfgmod.artifact_dir("release") / "release_fingerprint.json").read_text(encoding="utf-8"))
PM = json.loads((cfgmod.artifact_dir("projections") / "projection_manifest.json").read_text(encoding="utf-8"))
assert REPORT["all_passed"], REPORT["failed_checks"]
assert REPORT["research_release_fingerprint"] == NB01["research_release_fingerprint"] == PM["research_release_fingerprint"], "release changed since Notebook 01"
for g, m in PM["projections"].items():
    p = cfgmod.artifact_dir("projections") / m["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == m["sha256"], f"projection {g} changed"
print("release verified:", REPORT["release_id"]); print("release fingerprint:", REPORT["research_release_fingerprint"])
print("projection artifacts verified against Notebook 01 manifest:", {g: m["rows"] for g, m in PM["projections"].items()})
print("latest NB01 company projection sha256:", PM["projections"]["company"]["sha256"][:16], "| NB01 encoding repairs recorded:", len(PM.get("encoding_repairs", [])), "(search projections only)")
assert len(PM.get("encoding_repairs", [])) == 2, "expected the NB01 final-checks projections"
T = loader.load_release_tables(DATA_ROOT, C)
PRO = proj.build_all_projections(T, C["documented_release_id"])
""")

md(r"""
## 2. Evaluation design
### 2.1 Graded relevance rubric (0–3)
| Grade | Name | Operational definition |
|---|---|---|
| **3** | highly relevant | The entity *is* what the query asks for (exact product / exact listing of it, correct under every explicit constraint). |
| **2** | relevant | Clearly within the request (e.g. another product of the same requested family, or one of several plausible readings of an ambiguous query). |
| **1** | marginal | Related neighbour or substitute a reasonable buyer might glance at, but not what was asked. |
| **0** | irrelevant | Not relevant, **or** topically relevant but violating a **mandatory** constraint, **or** an inactive listing outside the catalog. Explicit *hard negatives* (near-neighbours deliberately written out) are always grade 0. |

Binary metrics treat grade ≥ 2 as relevant (sensitivity to ≥ 1 is reported in Notebook 03). Grain-specific rules:
* **product** — the concept map below.  * **listing** — derived: the product's grade, forced to 0 if the listing is inactive or violates an explicit constraint.
* **company** — derived: best grade among portfolio products (join by source code), forced to 0 if role/market constraints fail.
""")
code(r"""
for g in (0, 1, 2, 3): pass
display(pd.DataFrame({"grade": [3, 2, 1, 0], "name": [E.GRADE_NAMES[g] for g in (3, 2, 1, 0)]}))
# Worked metric examples on a tiny hand-made ranking: shows exactly how each metric is computed
grades = {"A": 3, "B": 2, "C": 1}
ranked = ["B", "Z", "A", "C"]
print("ranking:", ranked, "| grades:", grades)
print("P@2 =", M.precision_at_k(ranked, grades, 2), "(only B is grade>=2 in the top 2)   P@4 =", M.precision_at_k(ranked, grades, 4))
print("R@2 =", M.recall_at_k(ranked, grades, 2, n_relevant=2), "(2 relevant exist: A, B)   RR =", M.reciprocal_rank(ranked, grades))
print("nDCG@4 =", round(M.ndcg_at_k(ranked, grades, 4), 4), "(gain 2^g-1, discount log2(rank+1))")
""")
md(r"""
### 2.2 Metric definitions and edge cases (applied in Notebook 03)
| Metric | Definition here | Edge-case rule |
|---|---|---|
| Precision@K | relevant in top-K ÷ **K** | divides by K even if fewer results are returned (returning nothing is not rewarded) |
| Recall@K | relevant in top-K ÷ number of relevant **in the candidate scope** | undefined when a query has no relevant entity (grade ≥ 2) → excluded and counted separately |
| MRR (cutoff 10) | 1 ÷ rank of first relevant | 0 if none in top 10 |
| nDCG@K | gain 2^grade−1, log2 discount, ideal built from in-scope judged items | **undefined (None) unless the query has a relevant (≥ 2) item** — marginal-only queries no longer get an nDCG |
| No-match / no-relevant behaviour | `query_kind` ∈ {relevant, marginal_only, no_relevant}; only `relevant` queries enter P/R/MRR/nDCG averages; the others are scored with `judged_distractor@K` and a false-positive rate | see §9 |
| Ambiguous queries | expected behaviour `clarification`; broad judgments exist only for diagnosis; reported as a separate slice | |
| Constraint violations | share of top-10 results violating an explicit supported constraint | reported per run, filters on/off |
| Unjudged | share of top-K never judged (`unjudged@K`) | 0 by construction for exhaustive queries; conservative non-relevant otherwise |
| Latency | p50/p95 over warm repeated runs; cold pass reported separately | recorded hardware in Notebook 03 |
""")

md(r"""
## 3. How relevance is established without algorithm bias
1. The author read **all 279 catalog products** (code, full reference description, unit, form) before writing any query (Wave 1), and re-read every flagged or suspicious pair in v2 (§5).
2. Each *concept* (e.g. "frozen tuna") is mapped **by hand** to product codes with grades 0–3 (`src/globiq_search/query_bank.py`, the single reviewable source of truth). Hard negatives (nearest wrong products) are listed explicitly.
3. Listing/company judgments are *computed from the product map plus explicit constraints* with Decimal arithmetic; no retrieval system is involved.
4. A **lexical pooling audit** (§5.1) scans full descriptions for products that share a concept's head noun yet were not graded; every flagged pair is now resolved by reading it (never automatically).

Because the corpus is tiny the judgment scope for every query is declared `exhaustive_catalog_review_provisional`: all unlisted entities are irrelevant. This claim is **only as good as the author's review** and is flagged for the owner (§10).
""")
code(r"""
codes = PRO["product"].set_index("entity_code")
def show_concept(cid):
    fam, label, grades, hard = qb.CONCEPTS[cid]
    rows = [(c, g, codes.loc[c, "heading"][:50], codes.loc[c, "description"][:90]) for c, g in sorted(grades.items(), key=lambda kv: (-kv[1], kv[0]))]
    rows += [(c, 0, codes.loc[c, "heading"][:50], "(hard negative) " + codes.loc[c, "description"][:70]) for c in hard]
    print(f"concept {cid!r} family={fam!r} label={label!r}"); display(pd.DataFrame(rows, columns=["code", "grade", "heading", "description"]))
for cid in ("tuna_frozen", "olive_oil", "leather_handbags", "amb_tubes"): show_concept(cid)
""")

md(r"""
## 4. Build the v2 dataset
`E.build_v2` is a pure function of the release tables, the query bank (`query_bank.py`, `pool_review.py`) and the frozen Wave-1 baseline (`artifacts/evaluation/baseline_v1/`).
Query ids `Q001–Q159` keep their ids and wording; **new queries are appended (`Q160+`)**. Existing splits are pinned wherever they stay valid (§8). Structured values (market, price, MOQ, stock) are resolved from the *actual listings*.
""")
code(r"""
BASE_DIR = EVAL_DIR / "baseline_v1"
BASE = json.loads((BASE_DIR / "baseline_stats.json").read_text(encoding="utf-8"))
for name, h in BASE["files_sha256"].items(): assert hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() == h, f"baseline file {name} changed"
BQ = [r for n in ("queries_dev", "queries_test") for r in cfgmod.read_jsonl(BASE_DIR / f"{n}.jsonl")]
BR = [r for n in ("qrels_dev", "qrels_test") for r in cfgmod.read_jsonl(BASE_DIR / f"{n}.jsonl")]
QUERIES, QRELS, SPLIT_CORR, PRO = E.build_v2(T, C["documented_release_id"], seed=C["seed"], test_fraction=C["split"]["test_fraction"], baseline_dir=BASE_DIR)
Q = pd.DataFrame(QUERIES); R = pd.DataFrame(QRELS)
print(f"baseline v1: {BASE['n_queries']} queries / {BASE['n_qrels']} judgments | fingerprint {BASE['dataset_fingerprint'][:30]}...")
print(f"v2 draft   : {len(Q)} queries / {len(R)} judgments | all provisional: {set(R.judgment_status)}")
bt = {q["query_id"]: q["text"] for q in BQ}
changed_text = [(q["query_id"], bt[q["query_id"]], q["text"]) for q in QUERIES if q["query_id"] in bt and bt[q["query_id"]] != q["text"]]
print("existing queries whose TEXT changed:", changed_text); assert not changed_text
""")

md(r"""
### 4.1 Before / after
""")
code(r"""
BQd = pd.DataFrame(BQ); BRd = pd.DataFrame(BR)
def stat_row(label, qd, rd):
    return {"version": label, "queries": len(qd), "dev": int((qd.split == "dev").sum()), "test": int((qd.split == "test").sum()),
            "english": int((qd.language == "en").sum()), "arabic+mixed (deferred)": int((qd.language != "en").sum()), "judgments": len(rd),
            "dev judgments": int((rd.split == "dev").sum()), "test judgments": int((rd.split == "test").sum()),
            "grade>=2": int((rd.grade >= 2).sum()), "grade 1": int((rd.grade == 1).sum()), "grade 0": int((rd.grade == 0).sum())}
BEFAFT = pd.DataFrame([stat_row("v1 (Wave 1)", BQd, BRd), stat_row("v2 (this notebook)", Q, R)]).set_index("version"); display(BEFAFT.T)
print("queries by type  v1 -> v2:"); display(pd.concat([BQd.query_type.value_counts().rename("v1"), Q.query_type.value_counts().rename("v2")], axis=1).fillna(0).astype(int))
""")

md(r"""
## 5. Ground-truth hardening
### 5.1 The 239 flagged concept-product pairs (36 concepts)
The Wave-1 lexical pooling audit listed products that share a concept's head noun but were neither graded nor declared hard negatives. **No pair is classified automatically.** Each one was read against the product description and resolved in `pool_review.py` as either
*added as a marginal neighbour* (grade 1, written into the concept map) or *explicitly irrelevant* (a grade-0 row is written, so the product is **judged**, not merely unjudged). Pairs with a real semantic relationship (homonyms such as wig "switches", explicit exclusions such as "not sewing thread", "other than for bedroom use", neighbouring concepts such as adhesive tape vs glue) carry a specific rationale; the rest share only a generic word (`article`, `preparation`, `fruit`).
""")
code(r"""
POOL = E.pool_resolution_table(PRO["product"])
POOL.to_csv(EVAL_DIR / "ground_truth_audit_239.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
w1 = POOL[POOL.origin == "wave1_flagged"]
generic = w1.rationale.str.startswith("Shares only the generic word")
print(f"Wave-1 flagged pairs resolved: {len(w1)} across {w1.concept.nunique()} concepts | added as marginal: {int((w1.decision=='added_marginal').sum())} | explicitly irrelevant: {int((w1.decision=='explicit_irrelevant').sum())}"
      f" ({int(generic.sum())} generic-word coincidences, {int((~generic & (w1.decision=='explicit_irrelevant')).sum())} with a specific rationale)")
print("new pair surfaced by a v2 concept:", POOL[POOL.origin != "wave1_flagged"][["concept", "product_code", "heading", "decision"]].to_dict("records"))
print("concepts in the 239 that no query uses (judgment recorded in the audit table only):", int(w1[~w1.concept_used_by_a_query].concept.nunique()), "of", w1.concept.nunique())
display(w1[w1.decision == "added_marginal"][["concept", "product_code", "heading", "grade", "rationale"]])
display(w1[(w1.decision == "explicit_irrelevant") & ~generic][["concept", "product_code", "heading", "rationale"]].head(14))
RESID = E.audit_concept_coverage(PRO["product"])
print("unresolved pooled pairs remaining after review:", len(RESID)); assert RESID.empty
RESID.to_csv(EVAL_DIR / "pooling_audit_for_review.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
""")

md(r"""
### 5.2 Corrections to existing judgments
Besides the pool, every graded pair whose description shares **no** token with the concept label was re-read (77 pairs). The table lists every grade that changed between v1 and v2 at product grain, with the reason.
""")
code(r"""
v1p = BRd[(BRd.grain == "product")].set_index(["query_id", "entity_code"])["grade"]
v2p = R[(R.grain == "product")].set_index(["query_id", "entity_code"])["grade"]
idx = v1p.index.union(v2p.index)
diff = pd.DataFrame({"v1": v1p.reindex(idx), "v2": v2p.reindex(idx)}).fillna(-1).astype(int)
diff = diff[(diff.v1 != diff.v2) & (diff.v1 != -1)]          # grade CHANGED on a v1 row (pure additions are counted below)
qc = Q.set_index("query_id")["concept"]; diff["concept"] = [qc[i] for i, _ in diff.index]
why = {"tuna_frozen": "051191 = fish by-products unfit for consumption -> hard negative", "poultry": "prepared poultry is a neighbour (1), like prepared beef for frozen beef",
       "skincare": "hair preparations are cosmetics but not skin care", "fasteners": "washers/cotters are fasteners but not screws, bolts or nuts (3 -> 2)",
       "furniture_office": "description reads 'other than for office use' -> hard negative"}
diff["why"] = diff.concept.map(lambda c: why.get(c, "see query_bank.py"))
display(diff.reset_index().drop_duplicates(["concept", "entity_code", "v1", "v2"])[["concept", "entity_code", "v1", "v2", "why"]])
print("product judgment rows added (new queries + explicit pool-review / hard-negative rows):", len(v2p.index.difference(v1p.index)), "| removed:", len(v1p.index.difference(v2p.index)))
""")

md(r"""
### 5.3 Unjudged versus explicitly irrelevant
Every judgment row now carries a `judgment_kind`; **an entity without a row is *unjudged*.** Under the declared exhaustive scope (`judgment_scope = exhaustive_catalog_review_provisional`: the author reviewed all 279 products against every concept) unjudged entities are treated as non-relevant, but they are **not** claimed to be reviewed-irrelevant: only rows of kind `explicit_irrelevant*` are.

| judgment_kind | meaning | grade |
|---|---|---|
| `relevant` / `marginal` | graded positive (≥ 2 / = 1) | 3·2 / 1 |
| `explicit_irrelevant_hard_negative` | tempting neighbour deliberately judged wrong | 0 |
| `explicit_irrelevant_pool_review` | flagged by the pooling audit and judged irrelevant | 0 |
| `relevant_but_ineligible` | topically relevant, violates a mandatory constraint (kept as `semantic_grade`) | 0 |
| `out_of_scope_inactive_listing` | topically relevant, inactive listing outside the catalog | 0 |
| *(no row)* | **unjudged** | scored as non-relevant under the exhaustive scope; share reported as `unjudged@k` |
""")
code(r"""
display(pd.crosstab(R.judgment_kind, R.grain, margins=True))
unj = {}
for g, df in PRO.items():
    total = len(df) if g != "listing" else int(df.catalog_visible.sum())
    per = R[R.grain == g].groupby("query_id").size()
    unj[g] = round(float(np.mean([total - per.get(qid, 0) for qid in Q[Q.target_grain == g].query_id])), 1)
print("mean number of entities per query with NO judgment row (unjudged, exhaustive scope), by target grain:", unj)
""")

md(r"""
### 5.4 Judgments validated against canonical data
`E.audit_against_canonical` re-derives, **from the canonical release tables with Decimal arithmetic and its own constraint code** (not the projections, not `constraints.py`), the existence of every judged entity, product code, listing status/market/price/stock/MOQ eligibility, company role/market/portfolio grade, and the completeness of listing judgments per graded product.
""")
code(r"""
CANON = pd.DataFrame(E.audit_against_canonical(QUERIES, QRELS, T))
display(CANON.assign(passed=CANON.passed.map({True: "PASS", False: "FAIL"}))); assert CANON.passed.all(), CANON[~CANON.passed]
""")

md(r"""
### 5.5 Hard negatives and grading consistency
""")
code(r"""
hn = R[R.basis.isin(["hard_negative", "pool_review"])]
print(f"{len(hn)} explicit-irrelevant rows ({int((hn.basis=='hard_negative').sum())} hard negatives, {int((hn.basis=='pool_review').sum())} pool-review) over {hn.query_id.nunique()} queries")
used = set(Q.concept)
conc = [(c, f, l, g, h) for c, (f, l, g, h) in qb.CONCEPTS.items() if c in used]
print("concepts used by queries:", len(conc), "| with >=1 hard negative:", sum(bool(h) for *_, h in conc), "| positive/negative overlap inside a concept:", sum(bool(set(g) & set(h)) for *_, g, h in conc))
fam_grades = {}
for c, f, l, g, h in conc:
    for code, gr in g.items(): fam_grades.setdefault((f, code), []).append((c, gr))
conflict = [(f, code, c, [x for x in fam_grades[(f, code)] if x[1] >= 2][0]) for c, f, l, g, h in conc for code in h if (f, code) in fam_grades and any(x[1] >= 2 for x in fam_grades[(f, code)])]
print("same-family conflicts (graded >=2 in one concept, hard negative in another):", len(conflict)); display(pd.DataFrame(conflict, columns=["family", "product", "hard_negative_in", "graded_(concept, grade)"]).head(10))
""")

md(r"""
## 6. English-first evaluation scope
Queries keep their wording and ids; `eval_scope` marks `english_core` (`language = en`) versus `deferred_non_english` (Arabic, mixed). Non-English queries are **preserved, not translated or expanded**, and are excluded from every English statistic below and from the English benchmark.
""")
code(r"""
EN = Q[Q.eval_scope == "english_core"].copy()
print(f"english_core: {len(EN)} queries | deferred_non_english (preserved): {int((Q.eval_scope != 'english_core').sum())} e.g. {Q[Q.eval_scope != 'english_core'].text.head(3).map(ascii).tolist()}")
display(pd.crosstab(EN.query_type, EN.target_grain, margins=True))
display(pd.crosstab(EN.query_type, EN.split, margins=True).assign(**{"test_%": lambda d: (100 * d["test"] / d["All"]).round(1)}))
""")

md(r"""
### 6.1 Coverage review (English) — gaps found and what was added
| Required coverage | v1 English state | Gap? | v2 action |
|---|---|---|---|
| exact codes / names | 13 + 13 (product, listing, company, no-match code) | no | — |
| keywords | 30 (product 22, listing 5, company 3) | no | — |
| semantic paraphrases / usage intent | 17 product, 1 company, 0 listing; no usage-intent wording | **usage-intent and listing grain missing** | + "what to use for washing clothes and dishes", + listing "things you use to brush your teeth" |
| typos | 14 product, 1 company, 0 listing | **listing grain missing** | + "olive oill", + "wirst watches" (listing) |
| hard negatives | concept-level only; no query probing a lexical confuser | **gap** | + "oil for lubricating engines and machinery" (edible oils are the confusers) |
| ambiguity | 9 English | no | — |
| negation | **none** | **gap** | + "coffee that is not roasted", + "leather shoes that are not sports shoes", + "vegetable oil not from {market}" (new `exclude_market_code`) |
| structured / complex | 17 / 10 | boundary semantics untested | + paired inclusive/strict price boundary queries placed exactly on a listing price (§7) |
| no-match | 10 | no | — |

Ten English queries were added; no size target was set. Thin slices that remain (e.g. listing-grain paraphrase = 1, company-grain typo = 1) are reported, not padded.
""")
code(r"""
display(Q[Q.query_id >= "Q160"][["query_id", "query_type", "target_grain", "split", "family", "text", "constraints", "n_relevant_judged", "note"]])
""")
md(r"""
### 6.2 Vocabulary / out-of-vocabulary analysis (scope corrected)
Wave 1 measured query tokens against the **product + company** vocabulary for *all* queries, including Arabic and listing queries. The corrected analysis uses **English-scope queries only**, against the vocabulary of **their own target grain** (representation C of that grain), and separates typo and no-match queries (their OOV tokens are expected). It is an algorithm-free reachability check, not a retrieval score.
""")
code(r"""
vocab_by_grain = {g: {t for text in PRO[g]["text_C"] for t in textnorm.tokenize(text, textnorm.N1)} for g in PRO}
EN["tokens"] = EN["text"].map(lambda s: textnorm.tokenize(s, textnorm.N1))
EN["oov_share"] = [np.mean([t not in vocab_by_grain[g] for t in ts]) if ts else 1.0 for ts, g in zip(EN.tokens, EN.target_grain)]
EN["oov_group"] = np.where(EN.query_type == "typo", "typo (expected OOV)", np.where(EN.query_type == "no_match", "no_match (OOV expected)", EN.query_type))
oov = EN.groupby("oov_group")["oov_share"].agg(["mean", "size"]).sort_values("mean", ascending=False)
display(oov.round(3).rename(columns={"mean": "mean OOV share (own-grain vocabulary)", "size": "queries"}))
display(EN[~EN.query_type.isin(["typo", "no_match"])].groupby("target_grain")["oov_share"].mean().round(3).to_frame("mean OOV share, excluding typo / no_match"))
fig, ax = plt.subplots(figsize=(6.5, 3.2)); o = oov["mean"].sort_values(); ax.barh(o.index, o.values, color=plotstyle.SERIES[1], height=0.6); ax.set_xlim(0, 1.05)
ax.set_title("OOV share of English query tokens (own-grain vocabulary)"); plotstyle.label_bars(ax, "{:.2f}", horizontal=True); ax.grid(axis="y", visible=False); plotstyle.save(fig, FIG / "nb02_oov.png"); plt.show()
""")

md(r"""
## 7. Commercial constraints: semantic relevance vs eligibility
Every judgment stores `semantic_grade` (topical relevance of the product, independent of constraints) and `eligibility` (`eligible` / `ineligible` / `out_of_scope_inactive` / `not_applicable`); the final `grade` equals `semantic_grade` only for eligible rows. Boundary semantics are fixed in `constraints.py`:

| Phrase | Key | Test |
|---|---|---|
| at most / up to (price, MOQ), at least (stock) | `max_unit_price_usd`, `max_moq`, `min_stock` | **inclusive** (≤, ≤, ≥) |
| under / below / less than | `lt_unit_price_usd`, `lt_moq` | **strict** (<) |
| not from X | `exclude_market_code` | negation (market ≠ X) |
| AND / OR | portfolio join (`and_coffee_tea`) / multi-product concept (`meat_beef_poultry`) | both products required / either product relevant |

Wave 1 mapped the word "under" to an *inclusive* test; v2 maps it to a *strict* test (4 existing queries re-keyed, wording unchanged). Price constraints require **USD and a defined per-unit price (basis unit = listing unit)**; otherwise the listing cannot be verified and does not satisfy the constraint.
""")
code(r"""
Lc = T["listings"]
print("currencies:", Lc["price"].map(lambda p: p["currency"]).unique().tolist(), "| basis unit == listing unit for all listings:", bool((Lc["price"].map(lambda p: p["basis_unit"]) == Lc["unit"]).all()))
print("basis-quantity string forms:", Lc["price"].map(lambda p: p["basis_quantity"]).value_counts().to_dict(), "(compared as Decimal, never as strings)")
print("quantity_increment forms:", Lc["quantity_increment"].value_counts().head(5).to_dict(), "| maximum_order_quantity null:", int(Lc["maximum_order_quantity"].isna().sum()), "/", len(Lc))
display(Q[Q.query_id.isin(["Q163", "Q164"])][["query_id", "text", "constraints", "n_relevant_judged"]])
a, b = R[R.query_id == "Q163"], R[R.query_id == "Q164"]
edge = sorted(set(a[a.grade >= 2].entity_code) - set(b[b.grade >= 2].entity_code)); print("listings eligible under 'at most X' but NOT under 'below X' (priced exactly at X):", edge)
assert len(edge) >= 1, "the boundary pair must differ on at least one listing"
print("negation:", Q[Q.query_id == "Q162"].text.iloc[0], "->", R[R.query_id == "Q162"].groupby(["eligibility", "judgment_kind"]).size().to_dict())
display(R[R.grain == "listing"].groupby(["eligibility", "judgment_kind"]).size().rename("rows").reset_index())
sd = R[R.eligibility == "ineligible"]; print(f"{len(sd)} relevant-but-ineligible rows keep semantic_grade (mean {sd.semantic_grade.mean():.2f}) and get final grade 0; most frequent violated constraints:", sd.violated_constraints.map(tuple).value_counts().head(6).to_dict())
""")
md(r"""
### 7.1 No-match, ambiguity, unsupported constraints and valid results are distinct
* `expected_behavior`: **results** (a relevant eligible item exists), **no_match** (nothing satisfies the request — including *constraint* no-match such as "tuna from Sweden", and AND-semantics with only marginal suppliers), **clarification** (under-specified).
* `constraint_support`: `none_requested`, `fully_supported`, `partially_supported` (some requirements cannot be checked), `unsupported_only`.
* Unsupported requirements — **supplier reliability, halal / ISO certification, delivery lead time, packaging, sort order** — are **never treated as verified**: such queries are judged on the supported part only, and every positive judgment carries `unverifiable_constraints` naming what could not be checked.
""")
code(r"""
display(pd.crosstab(Q.expected_behavior, Q.constraint_support, margins=True))
uv = Q[Q.unsupported_constraints.map(bool)][["query_id", "text", "constraint_support", "unsupported_constraints"]]; display(uv)
pos_uv = R[(R.grade >= 2) & R.query_id.isin(uv.query_id)]
print("positive judgments under unsupported constraints:", len(pos_uv), "| all flagged unverifiable:", bool(pos_uv.unverifiable_constraints.map(bool).all()))
inc = Lc.set_index("external_id")["quantity_increment"]
for qid, qty in (("Q125", 500), ("Q126", 20)):
    t = Q.set_index("query_id").loc[qid, "text"]; rows = R[(R.query_id == qid) & (R.grade >= 2)]
    bad = int(sum(1 for e in rows.entity_id if (Decimal(qty) % Decimal(str(inc[e]))) != 0))
    print(f"{qid} '{t}': positives {len(rows)}; positives whose quantity_increment does not divide {qty}: {bad} (increments are NOT in the research constraint subset; notebook 07 must re-check)")
""")

md(r"""
## 8. Split integrity
Wave 1 separated **families** (topic labels). v2 additionally audits **semantic leakage**: two families belong to one *cluster* if queries of both share a relevant (grade ≥ 2) **product** (listing judgments are mapped to their product; company-grain and purely structural `attr_*` queries are skipped because their overlap is inherent). A cluster is never divided between dev and test. Existing assignments are pinned (`pinned_v1`); a cluster holding families pinned to different splits is moved as a whole to the majority split and **recorded** (`corrected_v2`); families new in v2 are placed by the balancing search (`new_v2`). Split version: `v2`.
""")
code(r"""
print("split corrections (versioned):"); display(pd.DataFrame(SPLIT_CORR))
bs = {q["query_id"]: q["split"] for q in BQ}
moved = [(q["query_id"], q["text"], bs[q["query_id"]], q["split"]) for q in QUERIES if q["query_id"] in bs and bs[q["query_id"]] != q["split"]]
print("existing queries whose split changed:", len(moved)); display(pd.DataFrame(moved, columns=["query_id", "text", "v1_split", "v2_split"]))
print("split_origin:", Q.split_origin.value_counts().to_dict())
cl = E.family_clusters(QUERIES, QRELS); cs = Q.assign(cluster=Q.family.map(cl)).groupby("cluster").split.nunique()
print("clusters:", cs.size, "| clusters spanning both splits:", int((cs > 1).sum()))
pos_prod = {qid: {(r.product_code if r.grain == "listing" else r.entity_code) for r in R[(R.query_id == qid) & (R.grade >= 2) & (R.grain != "company")].itertuples()} for qid in Q.query_id}
qd, qt = Q[Q.split == "dev"], Q[Q.split == "test"]
rem = [(a.query_id, b.query_id, a.concept, b.concept) for a in qd.itertuples() for b in qt.itertuples() if pos_prod[a.query_id] & pos_prod[b.query_id] and not a.concept.startswith("attr_") and not b.concept.startswith("attr_")]
print("dev/test query pairs still sharing a relevant product (non-structural):", len(rem), rem[:6]); assert not rem
dup = Q.groupby(["target_grain", "concept"]).split.nunique(); print("(grain, concept) pairs present in both splits (near-duplicate intents across the split):", int((dup > 1).sum()))
split_tab = pd.crosstab(Q["query_type"], Q["split"], margins=True); split_tab["test_%"] = (100 * split_tab["test"] / split_tab["All"]).round(1); display(split_tab)
print("overall test share: all %.1f%% | english_core %.1f%% (target %.0f%%)" % (100 * (Q.split == "test").mean(), 100 * (EN.split == "test").mean(), 100 * C["split"]["test_fraction"]))
""")
md(r"""
With 145 English queries the per-type test share is noisy (a type with 3 queries can only be 0 / 33 / 67 / 100 %); the cluster constraint dominates the balance, which is the intended trade-off. English-only coverage by query type × target grain × split is the `english_first.by_type_grain_split` entry of `coverage_report.json`. **No retrieval method is tuned on held-out judgments**; the test split stays unscored until the owner approves.
""")

md(r"""
## 9. Evaluation correctness policy
Defined in `metrics.py` (module docstring) and demonstrated below on tiny hand-made rankings.
* **Binary relevance threshold = grade ≥ 2.** Grade 1 never counts as a relevant item for Precision / Recall / MRR.
* **Grade-1-only (`marginal_only`) queries** (here: "suppliers who sell both coffee and tea" — AND semantics, only one-of-two suppliers exist) are declared `no_match`, get **no** nDCG / Recall / MRR, and are reported with the no-relevant group.
* **No-relevant queries** (`no_match`, constraint no-match, marginal-only) are separated from every denominator-dependent ranking metric; they are scored with `judged_distractor@k` (share of the top-k that the dataset explicitly judged a known distractor) and, in NB03, the false-positive rate.
* **Unjudged handling:** absent rows are non-relevant only under the declared exhaustive scope; `unjudged@k` reports the share so any reliance is visible (§5.3).
* **Inactive listings** are outside the catalog scope (grade 0, `out_of_scope_inactive`).
""")
code(r"""
for name, gr in (("marginal-only", {"X": 1, "Y": 0}), ("no relevant", {"Y": 0}), ("has relevant", {"A": 3, "B": 1})):
    r = M.evaluate_ranking(["X", "A", "Y"], gr, ks=(2,)); print(f"{name:14s} kind={r['query_kind']:13s} p@2={r['p@2']:.2f} r@2={r['r@2']} ndcg@2={r['ndcg@2']} mrr={r['mrr']:.2f} judged_distractor@2={r['judged_distractor@2']:.2f}")
RES = pd.DataFrame([{"query_id": qid, "kind": M.query_kind({r.entity_id: r.grade for r in R[R.query_id == qid].itertuples()})} for qid in Q.query_id]).merge(Q[["query_id", "expected_behavior"]])
display(pd.crosstab(RES.kind, RES.expected_behavior, margins=True))
assert (RES[RES.kind != "relevant"].expected_behavior == "no_match").all() and not ((RES.kind == "relevant") & (RES.expected_behavior == "no_match")).any()
""")
md(r"""
### 9.1 Owner-review workflow for judgment corrections
1. Review `review_sheet_qrels.csv` (fill **OWNER_grade**) and `ground_truth_audit_239.csv` (fill **OWNER_decision / OWNER_grade** for any pair to overturn).
2. Collect per-row changes in `owner_corrections.csv` with columns `query_id, entity_id, owner_grade, owner_comment` (template provided). Concept-level corrections are made once in `query_bank.py` / `pool_review.py` and rebuilt; per-row overrides use `E.apply_owner_corrections`, which never edits the originals, records the previous grade in `owner_decision`, and **voids any earlier approval** (a changed judgment changes the dataset fingerprint).
3. Rebuild (§11–§12); then the owner writes `approval.json` against the **new** fingerprint. Only then may the held-out split be scored.
""")
code(r"""
demo_row = R[(R.grade >= 2) & (R.grain == "product")].iloc[0]
new, log = E.apply_owner_corrections(QRELS, [{"query_id": demo_row.query_id, "entity_id": demo_row.entity_id, "owner_grade": 1, "owner_comment": "demo only - not written"}], owner="demo")
print("demo correction (in memory only):", log, "| fingerprint changes:", E.dataset_fingerprint(QUERIES, new, REPORT["research_release_fingerprint"]) != E.dataset_fingerprint(QUERIES, QRELS, REPORT["research_release_fingerprint"]))
""")

md(r"## 10. Automated validation")
code(r"""
CHECKS = pd.DataFrame(E.validate_dataset(QUERIES, QRELS, PRO))
display(CHECKS.assign(passed=CHECKS.passed.map({True: "PASS", False: "FAIL"})))
assert CHECKS.passed.all(), CHECKS[~CHECKS.passed]
""")


md(r"""
## 10.1 Closure actions (final review)
**Held-out exclusion.** `Q011` (`LST-000159`) and `Q137` (`wood`) were v1 development queries scored by NB03 (Q011 also entered its tuning-selection average; Q137 appeared in its dev error analysis) and now sit in the test split. Their definitions, judgments and split label are **preserved**; the flag `held_out_excluded = true` removes them from every independent test metric and from any configuration selection (`benchmark.tune_on_dev` refuses them; `benchmark.score_held_out` skips them; `eligible / summarize / no_match_report` drop them).
""")
code(r"""
HX = Q[Q.held_out_excluded]
display(HX[["query_id", "text", "split", "family", "expected_behavior", "n_relevant_judged", "held_out_exclusion_reason"]])
assert set(HX.query_id) == {"Q011", "Q137"} and (HX.split == "test").all()
b0 = {q["query_id"]: q for q in BQ}
assert all(Q.set_index("query_id").loc[i, "text"] == b0[i]["text"] for i in HX.query_id)                       # definitions preserved
same_rows = lambda rows, qid: sorted((r["entity_id"], r["grade"]) for r in rows if r["query_id"] == qid)
assert all(same_rows(QRELS, i) == same_rows(BR, i) for i in HX.query_id), "judgments of the excluded queries must be unchanged"
cov_now = E.english_coverage(QUERIES)
print("English held-out (test) queries: all", cov_now["by_split"]["test"], "-> independent (after exclusion)", cov_now["by_split_independent"]["test"], "| English dev:", cov_now["by_split_independent"]["dev"])
assert cov_now["by_split_independent"]["test"] == 43
""")
md(r"""
### 10.2 Borderline judgments retained at grade 0 (optional grade-1 sensitivity)
The three borderline pool decisions stay **grade 0 in the baseline**. They are recorded for an *optional* sensitivity analysis if model comparisons are close; grade 1 never changes a binary metric (threshold 2) and affects nDCG only on queries that already have a relevant item.
""")
code(r"""
from globiq_search import pool_review as PRV
""")
code(r"""
SENS = []
for (concept, code_), why in sorted(PRV.SENSITIVITY_GRADE1.items()):
    qs = Q[Q.concept == concept]
    rows = R[R.query_id.isin(qs.query_id) & (R.basis == "pool_review") & ((R.entity_code == code_) | (R.get("product_code") == code_))]
    SENS.append({"concept": concept, "product": code_, "baseline_grade": 0, "sensitivity_grade": 1, "queries": ", ".join(qs.query_id), "splits": ", ".join(sorted(set(qs.split))), "rows_affected": len(rows), "why": why})
SENS = pd.DataFrame(SENS); display(SENS); SENS.to_csv(EVAL_DIR / "sensitivity_grade1_candidates.csv", index=False, encoding="utf-8-sig", lineterminator=chr(10))
Rs =pd.DataFrame(E.sensitivity_grade1_qrels(QUERIES, QRELS))
chg = (Rs.grade != R.grade); print("rows that differ in the sensitivity variant:", int(chg.sum()), "| baseline qrels untouched:", bool((R.grade.values == pd.DataFrame(QRELS).grade.values).all()))
assert int(chg.sum()) == int(SENS.rows_affected.sum()) and (Rs[chg].grade == 1).all()
""")
md(r"""
### 10.3 Reconciling the 100 English dev queries with the metric-eligible set
Counted from the labels alone (no retrieval, no scoring). Reasons are mutually exclusive; no-match and ambiguous queries are **not discarded** — they are evaluated separately.
""")
code(r"""
REC = E.english_dev_reconciliation(QUERIES, QRELS, "dev")
display(pd.Series(REC["reasons"], name="queries").to_frame()); print("English dev queries:", REC["english_queries"], "= eligible", REC["eligible"], "+ excluded", REC["english_queries"] - REC["eligible"])
display(pd.DataFrame({"by_type": pd.Series(REC["eligible_by_type"])})); print("eligible by grain:", REC["eligible_by_grain"])
print("metric-specific denominators (queries averaged):", REC["denominators"])
print("eligible queries with fewer than 5 / 10 relevant items (Recall@5/@10 and Precision@k ceilings < 1):", REC["eligible_with_fewer_relevant_than_5"], "/", REC["eligible_with_fewer_relevant_than_10"])
assert REC["english_queries"] == 100 and REC["eligible"] == 81 and sum(REC["reasons"].values()) == 100
TREC = E.english_dev_reconciliation(QUERIES, QRELS, "test"); print("English test (independent) reconciliation, labels only:", TREC["reasons"], "eligible", TREC["eligible"])
""")
md(r"""
### 10.4 Semantic relevance versus commercial eligibility in the metrics
Two grade modes (`benchmark.effective_grade`): **commercial** (end-to-end, constraint-aware; gain = `grade`) and **semantic** (semantic-search / embedding benchmarks; gain = `semantic_grade`, independent of price / stock / MOQ / market / status_scope). Only the catalog-visibility policy still applies in semantic mode (inactive listings are not searchable).
Example, Q164 "chocolate below 3.95 USD per kg": `LST-000220` costs exactly 3.9500, so it is **ineligible** (effective grade 0) but keeps **semantic grade 2**.
""")
code(r"""
from globiq_search import benchmark as BM
r164 = R[(R.query_id == "Q164") & (R.entity_code == "LST-000220")].iloc[0]
print({k: (r164[k] if not isinstance(r164[k], list) else list(r164[k])) for k in ("grade", "semantic_grade", "eligibility", "violated_constraints", "judgment_kind")})
com, sem_ = BM.qrels_index(QRELS, "commercial")["Q164"], BM.qrels_index(QRELS, "semantic")["Q164"]; eid = r164.entity_id
print("effective gain commercial:", com[eid], "| semantic:", sem_[eid])
assert r164.grade == 0 and r164.semantic_grade == 2 and r164.eligibility == "ineligible" and list(r164.violated_constraints) == ["lt_unit_price_usd"] and com[eid] == 0 and sem_[eid] == 2
n_com = sum(g >= 2 for g in com.values()); n_sem = sum(g >= 2 for g in sem_.values()); print("Q164 relevant items: commercial", n_com, "| semantic", n_sem)
tab = pd.DataFrame([{"mode": m, "relevant_listing_rows": int(((pd.Series([BM.effective_grade(r, m) for r in QRELS]) >= 2) & (R.grain == "listing")).sum())} for m in BM.GRADE_MODES]); display(tab)
inactive = R[R.eligibility == "out_of_scope_inactive"]; assert all(BM.effective_grade(r, "semantic") == 0 for r in inactive.to_dict("records"))
""")
md(r"""
## 11. Write artifacts, review sheets and the dataset fingerprint
Versioned files: `queries_{dev,test}.jsonl`, `qrels_{dev,test}.jsonl`, `ground_truth_audit_239.csv`, `rubric.md`, `coverage_report.json`, review sheets, `owner_corrections.template.csv`, `evaluation_manifest.json`, `nb03_compatibility.json`. The frozen Wave-1 dataset stays in `baseline_v1/`.
""")
code(r"""
dev_q = [q for q in QUERIES if q["split"] == "dev"]; test_q = [q for q in QUERIES if q["split"] == "test"]
dev_r = [r for r in QRELS if r["split"] == "dev"]; test_r = [r for r in QRELS if r["split"] == "test"]
CORE = E.write_core_files(QUERIES, QRELS, EVAL_DIR, PRO["product"])
FP = E.dataset_fingerprint(QUERIES, QRELS, REPORT["research_release_fingerprint"])
APPROVAL = E.approval_state(EVAL_DIR, FP)
print("dataset fingerprint:", FP); print("owner approval state:", APPROVAL)
cfgmod.write_json(EVAL_DIR / "approval.template.json", {"approved": False, "approved_by": "<owner name>", "approved_at": "<ISO date>",
    "dataset_fingerprint": FP, "dataset_version": E.DATASET_VERSION, "scope": "qrels_dev + qrels_test + queries (english_core scope)",
    "instructions": "Copy to approval.json, set approved=true and approved_by after reviewing the review sheets. Any later change to a query or judgment changes the fingerprint and voids the approval."})
rubric = "# Relevance rubric (provisional, dataset " + E.DATASET_VERSION + ")\n\n| Grade | Name | Definition |\n|---|---|---|\n" + "\n".join(f"| {g} | {E.GRADE_NAMES[g]} | {d} |" for g, d in [
    (3, "The entity IS what the query asks for and satisfies every supported explicit constraint."), (2, "Clearly within the request (same family, or one plausible reading of an ambiguous query)."),
    (1, "Related neighbour / substitute; not what was asked. Never counts as relevant for binary metrics."), (0, "Irrelevant: explicit hard negative, pool-reviewed irrelevant product, topically relevant but ineligible (see semantic_grade), or inactive listing outside the catalog.")]) + '''

Binary threshold: grade >= 2. Boundary semantics: at most / at least inclusive; under / below strict; 'not from X' = negation. Unsupported requirements (certification, reliability, lead time, packaging, sort order) are never verified (`unverifiable_constraints`).

Unjudged is not irrelevant: a row with `judgment_kind = explicit_irrelevant*` is a reviewed irrelevance; an entity with no row is unjudged and is treated as non-relevant only under the declared exhaustive scope. English scope: `eval_scope = english_core`; Arabic / mixed queries are preserved but deferred. Status of every row: `provisional_generated` until the owner approves.
'''
(EVAL_DIR / "rubric.md").write_text(rubric, encoding="utf-8", newline="\n")
""")
code(r"""
pos = R[R.grade >= 2].groupby("query_id").size().reindex(Q.query_id).fillna(0).astype(int); Q["n_relevant_ge2"] = Q.query_id.map(pos)
ent_text = {g: PRO[g].set_index("entity_id") for g in PRO}
qrows = Q.assign(constraints=Q["constraints"].map(lambda c: json.dumps(c, ensure_ascii=False)), unsupported_constraints=Q["unsupported_constraints"].map("; ".join))
qrows["top_relevant_examples"] = Q.query_id.map(lambda qid: " | ".join(f"{r.entity_code}({r.grade})" for r in R[(R.query_id == qid) & (R.grade >= 2)].sort_values(["grade", "entity_code"], ascending=[False, True]).head(4).itertuples()))
sheet_q = qrows[["query_id", "split", "split_origin", "eval_scope", "family", "query_type", "target_grain", "language", "text", "gloss", "constraints", "unsupported_constraints", "constraint_support", "expected_behavior", "n_relevant_ge2", "top_relevant_examples", "note"]].copy()
sheet_q["OWNER_decision(approve/edit/reject)"] = ""; sheet_q["OWNER_notes"] = ""
sheet_q.to_csv(EVAL_DIR / "review_sheet_queries.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
def label_text(r):
    row = ent_text[r["grain"]].loc[r["entity_id"]]
    return (row["description"] if r["grain"] != "listing" else f'{row["name"]} [{row["market_name"]}, {row["status"]}, {row["unit"]}, {row["price_per_unit"]}/unit, stock {row["stock"]}, MOQ {row["moq"]}]')[:200]
sheet_r = R[["query_id", "split", "grain", "entity_code", "grade", "semantic_grade", "grade_name", "judgment_kind", "eligibility", "violated_constraints", "basis", "rationale"]].copy()
sheet_r["violated_constraints"] = sheet_r["violated_constraints"].map(", ".join)
sheet_r["query_text"] = R.query_id.map(Q.set_index("query_id")["text"]); sheet_r["entity_text"] = [label_text(r) for r in QRELS]
sheet_r["OWNER_grade(0-3 or keep)"] = ""; sheet_r["OWNER_notes"] = ""
sheet_r.sort_values(["query_id", "grade", "entity_code"], ascending=[True, False, True]).to_csv(EVAL_DIR / "review_sheet_qrels.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
pd.DataFrame(columns=list(E.CORRECTION_COLUMNS)).to_csv(EVAL_DIR / "owner_corrections.template.csv", index=False, lineterminator="\n")
print("review sheets:", len(sheet_q), "query rows,", len(sheet_r), "judgment rows,", len(POOL), "pool-review rows")
""")
code(r"""
cov = E.english_coverage(QUERIES)
gd = R.groupby(["grain", "grade"]).size().unstack(fill_value=0)
manifest = {"dataset_version": E.DATASET_VERSION, "split_version": E.SPLIT_VERSION, "dataset_fingerprint": FP, "parent_dataset_fingerprint": BASE["dataset_fingerprint"],
            "release_fingerprint": REPORT["research_release_fingerprint"], "release_id": REPORT["release_id"], "seed": C["seed"],
            "company_projection_sha256": PM["projections"]["company"]["sha256"],
            "n_queries": len(QUERIES), "n_dev": len(dev_q), "n_test": len(test_q), "n_qrels": len(QRELS), "n_qrels_dev": len(dev_r), "n_qrels_test": len(test_r),
            "n_english_core_queries": cov["english_queries"], "n_deferred_non_english_queries": cov["deferred_non_english_queries"],
            "judgment_status": "provisional_generated", "owner_approved": APPROVAL["approved"], "test_set_frozen": False,
            "split_corrections": SPLIT_CORR,
            "held_out_excluded": sorted(q["query_id"] for q in QUERIES if q["held_out_excluded"]), "english_independent_test_queries": cov["by_split_independent"]["test"],
            "sensitivity_grade1_candidates": [list(k) for k in sorted(PRV.SENSITIVITY_GRADE1)],
            "change_log": ["closure: Q011 / Q137 flagged held_out_excluded (definitions and judgments preserved); 3 borderline grades documented for optional grade-1 sensitivity; semantic vs commercial grade modes", "pool review of 239 flagged pairs (3 added as marginal, 236 explicit irrelevant) + 1 new pair from a v2 concept", "judgment corrections: tuna_frozen, poultry, skincare, fasteners, furniture_office",
                           "strict/inclusive boundary semantics (lt_* keys); 4 existing 'under' queries re-keyed", "new exclude_market_code (negation)", "10 English queries appended (Q160-Q169)",
                           "judgments gain semantic_grade, judgment_kind, eligibility, violated/unverifiable constraints", "eval_scope: Arabic / mixed deferred", "cluster-based split audit (versioned corrections)"],
            "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(EVAL_DIR.glob("*.jsonl"))}}
cfgmod.write_json(EVAL_DIR / "evaluation_manifest.json", manifest)
cov_report = {"english_first": cov, "queries_by_type": Q.query_type.value_counts().to_dict(), "queries_by_grain": Q.target_grain.value_counts().to_dict(), "queries_by_language": Q.language.value_counts().to_dict(),
              "split": Q.split.value_counts().to_dict(), "split_origin": Q.split_origin.value_counts().to_dict(), "expected_behavior": Q.expected_behavior.value_counts().to_dict(),
              "constraint_support": Q.constraint_support.value_counts().to_dict(), "queries_with_unsupported_constraints": int(Q.unsupported_constraints.map(bool).sum()),
              "judgment_rows_by_grain_grade": {g: {int(k): int(v) for k, v in row.items()} for g, row in gd.iterrows()}, "judgment_kinds": R.judgment_kind.value_counts().to_dict(), "english_dev_reconciliation": REC, "english_test_reconciliation_labels_only": TREC,
              "pooling_audit_pairs_resolved": int((POOL.origin == "wave1_flagged").sum()), "pooling_audit_unresolved": int(len(RESID)),
              "validation": CHECKS.to_dict("records"), "canonical_audit": CANON.to_dict("records")}
cfgmod.write_json(EVAL_DIR / "coverage_report.json", cov_report)
print(json.dumps({k: manifest[k] for k in ("dataset_version", "dataset_fingerprint", "n_queries", "n_dev", "n_test", "n_qrels", "n_english_core_queries", "owner_approved", "test_set_frozen")}, indent=2))
""")

md(r"""
## 12. Reproducibility
Three independent proofs: (a) the source repository is unchanged; (b) an in-process rebuild is identical; (c) **two independent Python processes** with different `PYTHONHASHSEED` rebuild the core files and their SHA-256 equal the shipped files.
""")
code(r"""
AFTER = release.repo_file_hashes(DATA_ROOT); DIFF = release.diff_hashes(BEFORE, AFTER)
print("data repository diff:", DIFF); assert not (DIFF["added"] or DIFF["removed"] or DIFF["modified"])
re_q, re_r, _, _ = E.build_v2(T, C["documented_release_id"], seed=C["seed"], test_fraction=C["split"]["test_fraction"], baseline_dir=BASE_DIR)
print("in-process regeneration identical:", re_q == QUERIES and re_r == QRELS)
import subprocess, tempfile
SHIPPED = {n: hashlib.sha256((EVAL_DIR / n).read_bytes()).hexdigest() for n in CORE}
RUNS = {}
for seed_env in ("11", "22"):
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "PYTHONHASHSEED": seed_env, "PYTHONPATH": str(cfgmod.WORKSPACE_ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-m", "globiq_search.evalset", "--out", tmp], capture_output=True, text=True, encoding="utf-8", env=env, cwd=cfgmod.WORKSPACE_ROOT, timeout=900)
        assert out.returncode == 0, out.stderr[-1500:]
        RUNS[seed_env] = json.loads(out.stdout[out.stdout.index("{"):])
REPRO = pd.DataFrame({"shipped": SHIPPED, "process A (hashseed 11)": RUNS["11"], "process B (hashseed 22)": RUNS["22"]})
REPRO["identical"] = (REPRO["shipped"] == REPRO["process A (hashseed 11)"]) & (REPRO["shipped"] == REPRO["process B (hashseed 22)"])
display(REPRO.assign(**{c: REPRO[c].str[:14] for c in REPRO.columns[:3]})); assert REPRO.identical.all()
print("actual SHA-256 reproducibility across independent builds:", bool(REPRO.identical.all()), f"({len(REPRO)} files)")
""")

md(r"""
## 13. NB03 compatibility assessment
Notebook 03 read the **v1** dev queries and judgments (dataset fingerprint `831647…`) and hash-checks the evaluation files against the manifest in its first cell. Every NB03 result is a function of the dev queries and dev judgments, so any change to them makes the stored NB03 artifacts **stale**. They are **not** re-run here (owner approval first) and **not** overwritten.
""")
code(r"""
DEVCAT = E.dev_change_categories(BQ, BR, QUERIES, QRELS)
catc = pd.Series(DEVCAT).value_counts().reindex(E.DEV_CATEGORIES).fillna(0).astype(int)
v1_dev = {q["query_id"] for q in BQ if q["split"] == "dev"}; v2_dev = {q["query_id"] for q in QUERIES if q["split"] == "dev"}
assert catc.sum() == len(DEVCAT) == len(v1_dev | v2_dev)
assert sum(1 for i in DEVCAT if i in v1_dev) == len(v1_dev) == 110 and sum(1 for i in DEVCAT if i in v2_dev) == len(v2_dev)
NB03 = {"nb03_input_dataset_fingerprint": BASE["dataset_fingerprint"], "current_dataset_fingerprint": FP, "status": "STALE",
        "reason": "dev queries and dev judgments changed; NB03's evaluation-file hash assertion would fail and its metrics were computed on the v1 labels",
        "dev_queries_v1": len(v1_dev), "dev_queries_v2": len(v2_dev), "dev_queries_union_v1_or_v2": len(DEVCAT),
        "dev_change_categories_mutually_exclusive": {k: int(v) for k, v in catc.items()},
        "dev_change_category_ids": {k: sorted(i for i, c in DEVCAT.items() if c == k) for k in E.DEV_CATEGORIES[:5]},
        "queries_whose_metrics_could_differ_on_a_rerun": int(catc.iloc[:5].sum()), "queries_metric_neutral_or_unchanged": int(catc.iloc[5:].sum()),
        "note": "Categories partition the union of the v1 and v2 development queries (each counted once). Over the 110 v1 dev queries: A + D + E + F + G; over the 115 v2 dev queries: B + C + D + E + F + G.",
        "stale_artifacts": sorted(p.name for p in (cfgmod.ARTIFACTS / "lexical").glob("*") if p.is_file()),
        "metrics_module_change": "evaluate_ranking returns nDCG=None for queries without a relevant item and adds query_kind / judged_distractor@k; benchmark.eligible / summarize / no_match_report default to english_only=True",
        "rerun_requirements": "owner approval of the v2 fingerprint first; the English-only default now applies; regenerate the NB03 frozen config against the v2 dev split only",
        "frozen_configs_valid_as_configurations": True, "encoding_repair_effect": "none (NB01 final checks: 0 differences in frozen representations)"}
cfgmod.write_json(EVAL_DIR / "nb03_compatibility.json", NB03)
display(catc.rename("queries").to_frame())
print("status:", NB03["status"], "| stale NB03 artifacts:", len(NB03["stale_artifacts"]), "files in artifacts/lexical (left untouched)")
""")

md(r"""
### 13.1 NB03 remains stale; held-out queries cannot select configurations
* The stored NB03 artifacts and its frozen configuration bind to the **v1** fingerprint (`831647…`); the v2 fingerprint differs, `nb03_compatibility.json` says `STALE`.
* `tune_on_dev` asserts every query is in the **dev** split and none is `held_out_excluded`; `score_held_out` requires the owner's `approval.json` for the exact fingerprint and skips excluded queries.
""")
code(r"""
frozen = json.loads((cfgmod.ARTIFACTS / "lexical" / "frozen_lexical_config.json").read_text(encoding="utf-8"))
assert frozen["dataset_fingerprint"] == BASE["dataset_fingerprint"] != FP; print("NB03 frozen config bound to:", frozen["dataset_fingerprint"][:30], "| current v2:", FP[:30], "-> STALE")
for qs_, label in ((test_q, "test queries"), ([q for q in QUERIES if q["query_id"] in ("Q011", "Q137")], "Q011/Q137")):
    try:
        BM.tune_on_dev(None, qs_, QRELS, []); print("NOT refused:", label)
    except AssertionError as e:
        print(f"tune_on_dev refuses {label}:", e)
print("approval.json present:", (EVAL_DIR / "approval.json").exists(), "| approval state:", E.approval_state(EVAL_DIR, FP)["reason"])
assert not (EVAL_DIR / "approval.json").exists() or E.approval_state(EVAL_DIR, FP)["approved"], "an approval on file must be bound to exactly this fingerprint"
""")

md(r"""
## 14. What the owner must review before any final benchmark claim
1. **Concept corrections (§5.2)** — seven grade changes in five concepts and three marginal additions; confirm or overturn (`ground_truth_audit_239.csv`, `review_sheet_qrels.csv`).
2. **The 236 explicit-irrelevant pool decisions (§5.1)** — especially the 45 with specific rationales (homonyms, explicit exclusions, tape vs glue).
3. **The exhaustive-scope assumption** — were any *unjudged* products actually relevant? (The audit now lists 0 unreviewed pooled pairs; that shows the lexical pool is exhausted, not the semantic one.)
4. **Boundary and negation semantics (§7)** — "under / below" strict, "at most / at least" inclusive, "not from X"; the paired boundary queries Q163 / Q164.
5. **Unsupported requirements** — halal, ISO, reliability, lead time, packaging, sorting: confirm they stay *unverifiable* rather than become dataset fields.
6. **Split corrections (§8) and held-out exclusion (§10.1)** — existing queries that changed split (listed above); confirm that Q011 and Q137 stay flagged `held_out_excluded` (independent test = 52 queries, 43 English).
7. **English scope** — Arabic / mixed queries are preserved but excluded; confirm the deferral and the 10 added queries.
8. **Borderline grades (§10.2)** — three judgments kept at grade 0; decide whether to keep them or adopt grade 1 (sensitivity file provided).
9. **Approval** — create `approval.json` for the printed fingerprint only after you explicitly approve it; any later change voids it. The test split remains unscored until then.

## 15. Findings and limitations
* **Ground truth:** of the 239 flagged pairs only 3 were genuinely missing (marginal) neighbours; 236 were judged irrelevant (45 for a specific semantic reason, 191 share only a generic word). Seven existing grades (five concepts) were wrong or inconsistent and were corrected. The exhaustive-review claim remains the largest unresolved risk and is **owner-dependent**.
* **Semantic vs commercial:** judgments now separate topical relevance from eligibility; "under" is strict; negation exists; unsupported requirements are flagged, never verified.
* **Splits:** a family split alone allowed semantic leakage between ambiguous umbrella queries and their topical siblings; clusters fix it at the cost of moving a few existing queries (versioned).
* **Limits:** each product is sold from exactly one market (market negation needs multi-product concepts); no certification, lead-time or packaging fields; 145 English queries give per-type trends, not per-slice significance (several slices have < 10 queries); synthetic template-generated text; descriptions are the same text the lexical systems index (lexical methods may be favoured on keyword queries); quantity increments are outside the research constraint subset.
* **Gate:** all labels remain `provisional_generated`; no benchmark claim until the owner approves.
""")

