FILENAME = "03_lexical_search_benchmark.ipynb"
CELLS = []
def md(t): CELLS.append(("md", t))
def code(t): CELLS.append(("code", t))

md(r"""
# Notebook 03 — Lexical Search Benchmark (final English-first run)
**Depends on Notebooks 01–02 (dataset v2, owner-approved fingerprint)** · non-neural baselines only (no embeddings, no LLMs, no model downloads)

> **Evaluation status: DEVELOPMENT SPLIT ONLY.** The owner approved the NB02 v2 fingerprint (`approval.json`), but this notebook scores **no held-out query**. It selects configurations on **development queries only**, **English scope only**, and freezes them *before* any authorised held-out evaluation (§11).
> Excluded by design: the 24 Arabic / mixed queries (`deferred_non_english`) and the two `held_out_excluded` queries (Q011, Q137 — contaminated by the Wave-1 run; they live in the test split anyway).
> The Wave-1 results (computed on dataset v1) are kept as `artifacts/lexical/baseline_v1_provisional/` and compared in §7.5.

## Research question
> How strong is a simple non-neural retrieval baseline on this English-first marketplace corpus — and where exactly does it fail?

## Hypotheses (stated before running; Arabic hypothesis H4 of Wave 1 is deferred with the Arabic scope)
| # | Hypothesis |
|---|---|
| H1 | Adding the reference description (B) improves every lexical method over name-only (A); the templated specification text (C) gives no gain over B (and C_lite ≈ B). |
| H2 | BM25 ≥ word TF-IDF ≥ overlap count on keyword-style queries; differences are small on this tiny corpus. |
| H3 | Character n-gram TF-IDF recovers typos; word-level models need spelling correction. |
| H5 | Exact code/name matching solves identifier queries perfectly but nothing else; a "dropped leading zero" code is an unavoidable exact miss. |
| H6 | Without explicit filters, constrained queries return constraint violations; with filters, violations are zero by construction. |
| H7 | Listing grain cannot be distinguished by text within a product (Notebook 01): listing results are near-equal-score ties broken by canonical ID. |
| H8 | Representation D (structured semantic text) is not better than B for *lexical* matching (its labels are tokens in almost every document). **Bounded comparison only: D never enters the selection grid.** |

## Protocol (what is allowed to influence what)
1. Parameters, field boosts, tokenization and normalization are chosen **on English development queries only**; the selection rule is fixed in advance: *highest dev nDCG@10; ties → smaller label (deterministic)*. The grid is the Wave-1 grid (unchanged; no new methods, no extra tuning).
2. Because the same dev queries are used for selection and reporting, a **leave-families-out cross-validation** over the dev split estimates the optimism of that selection (§6.4).
3. Identical candidate scope for every method: product = all 279; listing = catalog-visible only (inactive never indexed); company = all 500. Explicit *supported* constraints are applied as a pre-ranking mask; **unsupported** constraints are listed and never applied.
4. **Two grade modes are reported separately (§7.4):** *semantic* (gain = `semantic_grade`, filters off — the benchmark NB04 embedding models will be compared on) and *commercial* (gain = final `grade`, filters on — end-to-end with constraints). Selection uses the Wave-1 rule (commercial, filters on) so the grid is comparable with Wave 1.
5. This is **not** complete commercial filtering (Notebook 07). Deterministic ordering: score descending, then canonical entity ID ascending.
6. No-match and ambiguous queries are evaluated **separately** (§8) and never averaged into ranking metrics.
""")

code(r"""
import os, sys, json, time, hashlib, platform, itertools
from collections import Counter, defaultdict
sys.path.insert(0, os.path.abspath("../src"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from globiq_search import config as cfgmod, release, loader, projections as proj, textnorm, plotstyle, evalset as E, metrics as M
from globiq_search.benchmark import (Retriever, RunConfig, run_split, evaluate_run, summarize, eligible, no_match_report, METRIC_KEYS, qrels_index,
                                     score_held_out, tune_on_dev, run_to_records)
from globiq_search.lexical import time_queries
from globiq_search.envinfo import environment_record
plotstyle.apply()
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 150)
FIG = cfgmod.REPORTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
C = cfgmod.load_config(); SEED = C["seed"]; np.random.seed(SEED)
DATA_ROOT = cfgmod.resolve_data_root(C); EVAL_DIR = cfgmod.artifact_dir("evaluation"); OUT = cfgmod.artifact_dir("lexical")
BEFORE = release.repo_file_hashes(DATA_ROOT)
ENV = environment_record(); cfgmod.write_json(OUT / "environment_nb03.json", ENV)
print("python", ENV["python"].split()[0], "|", ENV["platform"], "|", ENV["processor"], "|", ENV["logical_cpus"], "logical CPUs")
print({k: v for k, v in ENV["packages"].items() if k in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")}, "| models downloaded:", ENV["models_downloaded"])
""")

md(r"## 1. Input validation — release, projections, evaluation set, approval state")
code(r"""
REPORT = release.verify_release(DATA_ROOT, C)
MAN = json.loads((EVAL_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))
assert REPORT["all_passed"] and REPORT["research_release_fingerprint"] == MAN["release_fingerprint"], "release changed since Notebook 02"
T = loader.load_release_tables(DATA_ROOT, C)
PRO = proj.build_all_projections(T, C["documented_release_id"])
PM = json.loads((cfgmod.artifact_dir("projections") / "projection_manifest.json").read_text(encoding="utf-8"))
for g, m_ in PM["projections"].items(): assert hashlib.sha256((cfgmod.artifact_dir("projections") / m_["file"]).read_bytes()).hexdigest() == m_["sha256"], f"projection {g} changed since Notebook 01"
assert PM["projections"]["company"]["sha256"] == MAN["company_projection_sha256"], "NB02 was built on a different NB01 projection"
assert len(PM["encoding_repairs"]) == 2, "expected the NB01 final-checks projections (encoding repair recorded)"
print("latest NB01 projections verified (company sha256", PM["projections"]["company"]["sha256"][:16] + ")")
ALL_DEV_Q = cfgmod.read_jsonl(EVAL_DIR / "queries_dev.jsonl"); ALL_DEV_R = cfgmod.read_jsonl(EVAL_DIR / "qrels_dev.jsonl")        # test queries / qrels are never parsed here
QUERIES_DEV = [q for q in ALL_DEV_Q if q["eval_scope"] == "english_core" and not q.get("held_out_excluded")]     # English-only, no contaminated query
_keep = {q["query_id"] for q in QUERIES_DEV}; QRELS_DEV = [r for r in ALL_DEV_R if r["query_id"] in _keep]
DEFERRED_DEV = [q["query_id"] for q in ALL_DEV_Q if q["eval_scope"] != "english_core"]
assert all(q["split"] == "dev" for q in QUERIES_DEV) and all(r["split"] == "dev" for r in QRELS_DEV) and not any(q.get("held_out_excluded") for q in QUERIES_DEV)
assert all(q["language"] == "en" for q in QUERIES_DEV) and len(QUERIES_DEV) == 100 and not set(DEFERRED_DEV) & _keep
# integrity: every evaluation file must hash to the manifest written by Notebook 02 (test qrels are hashed as bytes, never parsed)
for fname, digest in MAN["files"].items():
    assert hashlib.sha256((EVAL_DIR / fname).read_bytes()).hexdigest() == digest, f"{fname} changed since Notebook 02"
FP = MAN["dataset_fingerprint"]
APPROVAL = E.approval_state(EVAL_DIR, FP)
print("release:", REPORT["release_id"][:24], "... verified | dataset fingerprint:", FP[:30], "...")
print(f"English dev queries scored: {len(QUERIES_DEV)} | dev judgment rows: {len(QRELS_DEV)} | deferred non-English dev queries excluded: {len(DEFERRED_DEV)} | test queries in the manifest (NOT scored): {MAN['n_test']}")
assert APPROVAL["approved"] and APPROVAL["approval"]["dataset_fingerprint"] == FP, "NB03 final run requires the owner's approval of exactly this fingerprint"
print("owner approval:", APPROVAL)
MODE = "DEV-ONLY, owner-approved dataset (held-out NOT scored)" if APPROVAL["approved"] else "DEVELOPMENT / PROVISIONAL ONLY (held-out run pending owner approval)"
display(Markdown(f"### Run mode: **{MODE}**"))
Q = pd.DataFrame(QUERIES_DEV)
print(Q.groupby("query_type").size().to_dict())
""")

md(r"""
## 2. Methods under test
All rankers are **fielded**: score = Σ over fields of `weight × field score`; a representation is simply a choice of fields (A = `name`; B = `name`+`description`; C = + `spec`; C_lite = + `spec_lite`), and a field boost is the weight.

| Method | Score | Notes |
|---|---|---|
| **exact** | tiered exact lookup: 6-digit code (3) › display code `LST-`/`CMP-` (2.5) › normalised name/heading equality (2) › 4-digit heading prefix (1) | codes stay strings; a code with a dropped leading zero is **not** repaired |
| **overlap** (simple baseline) | number of distinct query tokens present | no idf, no length normalisation |
| **word TF-IDF** | cosine of sublinear-tf, l2-normalised word vectors | idf = sklearn smooth idf |
| **BM25** | Σ idf·tf·(k1+1)/(tf+k1(1−b+b·dl/avgdl)), idf = ln(1+(N−df+½)/(df+½)) | k1, b tuned on dev |
| **char n-gram TF-IDF** | same as word TF-IDF over `char_wb` n-grams | typo-tolerant |
| **exact_then_X** | exact hits first, then X for the remainder (deduplicated) | how identifier lookup is typically combined with text search |

Normalisation variants: **N0** lowercase + alphanumeric split (destroys `n.e.s.`); **N1** + `n.e.s.`→`nes` token + Arabic orthographic folding; **N2** = N1 + light plural stemming; **N3** = N2 + a small English stop-list; optional **spell** = query-token correction against the *indexed* vocabulary (edit distance ≤1 for 4–6 letters, ≤2 for ≥7; never touches codes/digits/Arabic).
Units (`kg`, `m2`) and numbers are never altered.
""")

md(r"""
### 2.1 Sanity check against a hand-computed example
Before trusting any number, the implementation is checked on a tiny corpus where BM25 can be computed by hand (the same check is part of the automated test-suite).
""")
code(r"""
toy = pd.DataFrame({"entity_id": ["p1", "p2", "p3"], "entity_code": ["1", "2", "3"], "name": ["frozen tuna", "olive oil", "tuna salad"], "description": ["", "", ""], "spec": ["", "", ""], "spec_lite": ["", "", ""]})
from globiq_search.lexical import BM25, IndexSpec
ix = BM25(toy, IndexSpec("A", norm=textnorm.N1), k1=1.2, b=0.75)
df_, N, avgdl = 2, 3, 2.0
idf = np.log(1 + (N - df_ + .5) / (df_ + .5)); hand = idf * 1 * 2.2 / (1 + 1.2 * (1 - .75 + .75 * 2 / avgdl))
print("hand-computed BM25('tuna') =", round(float(hand), 6), "| implementation =", [round(s, 6) for _, s in ix.search("tuna", k=None)])
""")

md(r"## 3. Retriever, indexes and a first look at what a search returns")
code(r"""
RET = Retriever(PRO, textnorm.NORMALIZATIONS)
print({g: len(df) for g, df in RET.corpora.items()}, "(listing corpus = catalog-visible only: inactive listings are never indexed)")
assert not RET.corpora["listing"]["status"].eq("inactive").any()
def name_of(grain, ident):
    r = RET.corpora[grain].set_index("entity_id").loc[ident]
    if grain == "product": return f"{r.entity_code} {r.heading[:46]}"
    if grain == "listing": return f"{r.entity_code} {r['name'][:34]} [{r.market_name}|{r.status}|{r.price_per_unit}/{r.unit}]"
    return f"{r.entity_code} {r['name']} ({r.role}, {r.market_name})"
def show(qtext, grain="product", cfg=None, k=5, constraints=None):
    cfg = cfg or RunConfig("bm25", "B")
    res = RET.search({"text": qtext, "target_grain": grain, "constraints": constraints or {}}, cfg, k=k)
    print(f"[{cfg.method}/{cfg.representation}] {qtext!r} ({grain})"); [print(f"   {i+1}. {s:7.3f}  {name_of(grain, e)}") for i, (e, s) in enumerate(res)]
    if not res: print("   (no results)")
show("frozen tuna"); show("392330", cfg=RunConfig("exact")); show("lithium-ion battery cells"); show("froen tuna"); show("froen tuna", cfg=RunConfig("char_tfidf", "B"))
""")

md(r"""
## 4. Experiment 1 — methods × representations (default parameters, filters on; representation D is a bounded extra column)
Each cell is the **macro-average over eligible dev queries** (expected behaviour `results` and ≥ 1 relevant item in scope). Queries with `no_match` / `clarification` expectations and queries without relevant items are *reported separately* (§8), never averaged in as zeros.
""")
code(r"""
def run_cfg(cfg, queries=QUERIES_DEV, qrels=QRELS_DEV, threshold=2):
    run = run_split(RET, queries, cfg); pq = evaluate_run(run, queries, qrels, RET, cfg, threshold=threshold); return run, pq
rows, PQ = [], {}
METHODS = ["exact", "overlap", "word_tfidf", "bm25", "char_tfidf", "exact_then_bm25"]
for m in METHODS:
    for rep in (["B"] if m == "exact" else ["A", "B", "C", "C_lite", "D"]):
        cfg = RunConfig(m, rep); run, pq = run_cfg(cfg); PQ[cfg.label()] = pq
        s = summarize(pq).iloc[0]; rows.append({"method": m, "rep": rep, **{k: s[k] for k in METRIC_KEYS}, "n_eligible": int(s["n"])})
EXP1 = pd.DataFrame(rows); display(EXP1.round(3))
""")
code(r"""
piv = EXP1[EXP1.method != "exact"].pivot(index="method", columns="rep", values="ndcg@10").loc[["overlap", "word_tfidf", "bm25", "char_tfidf", "exact_then_bm25"], ["A", "B", "C", "C_lite", "D"]]
fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.16; x = np.arange(len(piv))
for j, rep in enumerate(piv.columns):
    ax.bar(x + (j - 2) * w, piv[rep], width=w * 0.92, color=plotstyle.color_for(rep), label=f"rep {rep}", edgecolor=plotstyle.SURFACE, linewidth=1.5)
ax.set_xticks(x); ax.set_xticklabels(piv.index); ax.set_ylabel("nDCG@10 (dev, provisional)"); ax.set_title("Representation effect by method (default parameters)"); ax.legend(ncol=5); ax.grid(axis="x", visible=False)
plotstyle.save(fig, FIG / "nb03_exp1_reps.png"); plt.show()
display(piv.round(3))
""")
md(r"""
**Reading Experiment 1.** The pivot isolates the representation effect per method. Because nDCG@10 mixes all query types, the next experiments split the result by type, grain and language
before any conclusion about H1–H5 is drawn (§7). Nothing here selects a final model.
""")

md(r"""
## 5. Experiment 2 — controlled normalization (case, punctuation, Arabic variants, typos)
BM25 and character n-grams on representation B, varying only the normalization. The **Arabic** slice shows whether orthographic folding can matter when the corpus has no Arabic text.
""")
code(r"""
rows = []
for m in ("bm25", "char_tfidf"):
    for norm, spell in [("N0_raw", False), ("N1_basic", False), ("N2_stem", False), ("N3_stem_stop", False), ("N1_basic", True), ("N2_stem", True)]:
        cfg = RunConfig(m, "B", norm=norm, spell=spell); run, pq = run_cfg(cfg); e = eligible(pq)
        by = e.groupby("query_type")["ndcg@10"].mean()
        rows.append({"method": m, "normalization": norm + ("+spell" if spell else ""), "ndcg@10_all": e["ndcg@10"].mean(), "typo": by.get("typo"), "keyword": by.get("keyword"), "paraphrase": by.get("paraphrase"),
                     "exact_code": by.get("exact_code"), "n": len(e)})
EXP2 = pd.DataFrame(rows); display(EXP2.round(3))
""")
md(r"""
Arabic orthographic folding (`N1` and above) is still implemented, but **Arabic / mixed queries are deferred** (24 queries, `eval_scope = deferred_non_english`): they are neither scored nor tuned here. The corpus still contains zero Arabic tokens, so a future Arabic phase starts from a vocabulary gap, not a ranking problem.
""")
md(r"""
**Reading Experiment 2.** Compare the `typo` column across normalizations: stemming/stop-words move the English slices only slightly; spelling correction changes the typo slice for the word-level model.
""")

md(r"""
## 6. Experiment 3 — tuning on **development queries only**
### 6.1 Search spaces (fixed before looking at results)
* **BM25:** `k1 ∈ {0.9, 1.2, 1.8}` × `b ∈ {0.3, 0.75, 1.0}` × name-boost `∈ {1, 2, 3}` × rep `∈ {B, C_lite}` × norm `∈ {N1, N2}` × spell `∈ {off, on}`
* **word TF-IDF:** ngram `∈ {(1,1),(1,2)}` × name-boost × rep `∈ {B, C_lite}` × norm `∈ {N1, N2}` × spell
* **char TF-IDF:** n-gram range `∈ {(2,4),(3,5),(3,6),(4,6)}` × name-boost × rep `∈ {B, C_lite}`
* **overlap** (simple baseline): name-boost × rep × norm — tuned the same way, so the comparison is fair.
""")
code(r"""
def grid(method):
    out = []
    boosts = [1, 2, 3]
    for rep in ("B", "C_lite"):
        for nb in boosts:
            w = (("name", float(nb)),)
            if method == "bm25":
                for k1, b, norm, spell in itertools.product((0.9, 1.2, 1.8), (0.3, 0.75, 1.0), ("N1_basic", "N2_stem"), (False, True)):
                    out.append(RunConfig("bm25", rep, norm, spell, w, (("k1", k1), ("b", b))))
            elif method == "word_tfidf":
                for ng, norm, spell in itertools.product(((1, 1), (1, 2)), ("N1_basic", "N2_stem"), (False, True)):
                    out.append(RunConfig("word_tfidf", rep, norm, spell, w, (("ngram_range", ng),)))
            elif method == "char_tfidf":
                for ng in ((2, 4), (3, 5), (3, 6), (4, 6)):
                    out.append(RunConfig("char_tfidf", rep, "N1_basic", False, w, (("ngram_range", ng),)))
            elif method == "overlap":
                for norm, spell in itertools.product(("N1_basic", "N2_stem"), (False, True)):
                    out.append(RunConfig("overlap", rep, norm, spell, w, ()))
    return out
GRIDS = {m: grid(m) for m in ("overlap", "word_tfidf", "bm25", "char_tfidf")}
print({m: len(g) for m, g in GRIDS.items()}, "configurations in total:", sum(map(len, GRIDS.values())))
""")
code(r"""
t0 = time.time()
GRID_PQ = {}                   # config key -> per-query frame (dev only)
tune_rows = []
for m, configs in GRIDS.items():
    for cfg in configs:
        run = run_split(RET, QUERIES_DEV, cfg); pq = evaluate_run(run, QUERIES_DEV, QRELS_DEV, RET, cfg); GRID_PQ[cfg.key()] = pq
        s = summarize(pq).iloc[0]
        tune_rows.append({"method": m, "key": cfg.key(), "config": cfg.label(), **{k: s[k] for k in METRIC_KEYS}})
TUNE = pd.DataFrame(tune_rows)
print(f"{len(TUNE)} configurations evaluated on dev in {time.time()-t0:.0f}s")
TUNE.to_csv(OUT / "tuning_grid_results_dev.csv", index=False)
""")
md(r"### 6.2 Selection (rule fixed in advance: highest dev nDCG@10, ties → smallest label)")
code(r"""
BEST = {}
for m in GRIDS:
    sub = TUNE[TUNE.method == m].sort_values(["ndcg@10", "config"], ascending=[False, True])
    BEST[m] = next(c for c in GRIDS[m] if c.key() == sub.iloc[0]["key"])
default_ndcg = {m: EXP1[(EXP1.method == m) & (EXP1.rep == "B")]["ndcg@10"].iloc[0] for m in GRIDS}
sel = pd.DataFrame([{"method": m, "default(B) nDCG@10": default_ndcg[m], "tuned nDCG@10": TUNE.set_index("key").loc[BEST[m].key(), "ndcg@10"], "worst in grid": TUNE[TUNE.method == m]["ndcg@10"].min(),
                     "configs within 0.005 of best": int((TUNE[TUNE.method == m]["ndcg@10"] >= TUNE[TUNE.method == m]["ndcg@10"].max() - 0.005).sum()), "grid size": len(GRIDS[m]), "selected": BEST[m].label()} for m in GRIDS])
display(sel.round(4).set_index("method"))
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.6, 3.3))
for i, m in enumerate(["overlap", "word_tfidf", "bm25", "char_tfidf"]):
    v = TUNE[TUNE.method == m]["ndcg@10"].values
    ax.scatter(np.full(len(v), i) + np.random.RandomState(SEED).uniform(-0.18, 0.18, len(v)), v, s=14, color=plotstyle.color_for(m), alpha=0.65, linewidths=0)
    ax.hlines(v.max(), i - 0.3, i + 0.3, color=plotstyle.INK, linewidth=1.6)
ax.set_xticks(range(4)); ax.set_xticklabels(["overlap", "word_tfidf", "bm25", "char_tfidf"]); ax.set_ylabel("dev nDCG@10"); ax.set_title("Every tuned configuration (dot) and the best (bar)"); ax.grid(axis="x", visible=False)
plotstyle.save(fig, FIG / "nb03_tuning_spread.png"); plt.show()
""")
md(r"""
### 6.3 Parameter sensitivity for BM25 (marginal means over the grid)
""")
code(r"""
bm = TUNE[TUNE.method == "bm25"].copy()
bm["k1"] = bm.config.str.extract(r"k1=([0-9.]+)")[0].astype(float); bm["b"] = bm.config.str.extract(r"b=([0-9.]+)")[0].astype(float)
bm["rep"] = bm.config.str.extract(r"rep=(\w+)")[0]; bm["name_boost"] = bm.config.str.extract(r"name=([0-9.]+)")[0].astype(float); bm["norm"] = bm.config.str.extract(r"\|(N\d_\w+)\|")[0]; bm["spell"] = bm.config.str.extract(r"spell=(\d)")[0]
for col in ("k1", "b", "rep", "name_boost", "norm", "spell"): display(bm.groupby(col)["ndcg@10"].agg(["mean", "min", "max"]).round(4).T)
""")
md(r"""
### 6.4 How optimistic is selecting on the same dev queries? — leave-families-out cross-validation
Dev queries are split into 5 folds **by family**; for each fold the best configuration is chosen using only the *other* folds and scored on the held-out fold. The mean held-out score estimates what tuning really buys.
""")
code(r"""
def cv_optimism(method, n_folds=5):
    configs = GRIDS[method]; keys = [c.key() for c in configs]
    mats = {k: GRID_PQ[k].set_index("query_id") for k in keys}
    elig_ids = list(eligible(GRID_PQ[keys[0]])["query_id"])
    fam = GRID_PQ[keys[0]].set_index("query_id")["family"]
    fams = sorted(set(fam.loc[elig_ids])); rng = np.random.RandomState(SEED); rng.shuffle(fams)
    folds = [set(fams[i::n_folds]) for i in range(n_folds)]
    M_ = pd.DataFrame({k: mats[k].loc[elig_ids, "ndcg@10"] for k in keys})              # queries x configs
    held, naive = [], M_.mean().max()
    for f in folds:
        test_ids = [q for q in elig_ids if fam.loc[q] in f]; train_ids = [q for q in elig_ids if fam.loc[q] not in f]
        best = M_.loc[train_ids].mean().sort_index().idxmax()
        held.extend(M_.loc[test_ids, best].tolist())
    default_key = next(c.key() for c in configs if c.representation == "B" and dict(c.weights).get("name") == 1.0 and c.norm == "N1_basic" and not c.spell
                       and (method != "bm25" or dict(c.params) == {"k1": 1.2, "b": 0.75}) and (method != "word_tfidf" or dict(c.params)["ngram_range"] == (1, 1)) and (method != "char_tfidf" or dict(c.params)["ngram_range"] == (3, 5)))
    return {"method": method, "dev_best (optimistic)": naive, "cv held-out mean": float(np.mean(held)), "default config": float(M_[default_key].mean()), "optimism": naive - float(np.mean(held)), "n_eligible": len(elig_ids)}
CV = pd.DataFrame([cv_optimism(m) for m in GRIDS]).set_index("method"); display(CV.round(4))
""")
md(r"""
**Reading §6.4.** `optimism` = how much the naive best-on-dev score overstates what tuning would deliver on unseen families. Where the cross-validated score is not clearly above the default configuration, tuning bought nothing reliable.
""")

md(r"""
## 7. Experiment 4 — the tuned baselines side by side, with per-slice results
The *simple-baseline comparison* (§7.3) and every slice below use the **tuned** configurations of §6.2 plus `exact` and `exact_then_<best base method>`.
""")
code(r"""
BASE_BEST = max(("bm25", "word_tfidf", "char_tfidf"), key=lambda m: TUNE.set_index("key").loc[BEST[m].key(), "ndcg@10"])
FINAL = {"exact": RunConfig("exact", "B"), "overlap": BEST["overlap"], "word_tfidf": BEST["word_tfidf"], "bm25": BEST["bm25"], "char_tfidf": BEST["char_tfidf"]}
FINAL[f"exact_then_{BASE_BEST}"] = RunConfig("exact_then_" + BASE_BEST, BEST[BASE_BEST].representation, BEST[BASE_BEST].norm, BEST[BASE_BEST].spell, BEST[BASE_BEST].weights, BEST[BASE_BEST].params)
RUNS, FPQ = {}, {}
for name, cfg in FINAL.items():
    RUNS[name], FPQ[name] = run_cfg(cfg)
print("best base method on dev:", BASE_BEST)
overall = pd.DataFrame({n: summarize(pq).iloc[0][METRIC_KEYS] for n, pq in FPQ.items()}).T; overall["n"] = int(summarize(FPQ["bm25"]).iloc[0]["n"]); display(overall.round(3))
""")
code(r"""
TYPES = ["exact_code", "exact_name", "keyword", "paraphrase", "typo", "structured", "complex", "negation"]
def slice_table(col, order=None, metric="ndcg@10"):
    t = pd.DataFrame({n: eligible(pq).groupby(col)[metric].mean() for n, pq in FPQ.items()})
    t["n"] = eligible(FPQ["bm25"]).groupby(col).size()
    return t.reindex(order) if order else t
ST = slice_table("query_type", TYPES); display(ST.round(3))
display(slice_table("grain").round(3))
""")
code(r"""
names = [n for n in FPQ]; mat = ST[names].values.astype(float)
fig, ax = plt.subplots(figsize=(8.6, 4.2)); im = ax.imshow(mat, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", plotstyle.SEQ_BLUE[:6]), vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right"); ax.set_yticks(range(len(ST))); ax.set_yticklabels([f"{i} (n={int(n)})" for i, n in zip(ST.index, ST["n"])])
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]): ax.text(j, i, "–" if np.isnan(mat[i, j]) else f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 0.55 else plotstyle.INK)
ax.set_title("nDCG@10 by query type and method (dev, provisional)"); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.03); plotstyle.save(fig, FIG / "nb03_slices.png"); plt.show()
""")
md(r"### 7.1 Sensitivity to the relevance threshold (grade ≥ 1 vs ≥ 2 vs 3) and cutoff")
code(r"""
rows = []
for n, cfg in FINAL.items():
    for thr in (1, 2, 3):
        _, pq = run_cfg(cfg, threshold=thr); s = summarize(pq).iloc[0]; rows.append({"method": n, "relevant_if_grade>=": thr, **{k: s[k] for k in ("p@5", "p@10", "r@10", "mrr", "ndcg@10")}, "n": int(s["n"])})
display(pd.DataFrame(rows).pivot(index="method", columns="relevant_if_grade>=", values=["p@10", "r@10", "mrr"]).round(3))
""")
md(r"### 7.2 Paired uncertainty — family-cluster bootstrap (resample **families**, not queries, because queries within a family are not independent)")
code(r"""
def paired(a, b, metric="ndcg@10", reps=4000):
    pa, pb = eligible(FPQ[a]).set_index("query_id"), eligible(FPQ[b]).set_index("query_id"); ids = pa.index.intersection(pb.index)
    d = (pa.loc[ids, metric] - pb.loc[ids, metric]); fam = pa.loc[ids, "family"]
    groups = {f: d[fam == f].values for f in fam.unique()}; fl = list(groups); rng = np.random.RandomState(SEED); means = []
    for _ in range(reps):
        pick = rng.choice(len(fl), len(fl)); vals = np.concatenate([groups[fl[i]] for i in pick]); means.append(vals.mean())
    lo, hi = np.percentile(means, [2.5, 97.5]); return {"A": a, "B": b, "mean_diff(A-B)": d.mean(), "ci95_lo": lo, "ci95_hi": hi, "n_queries": len(ids), "n_families": len(fl), "CI excludes 0": bool(lo > 0 or hi < 0)}
pairs = [("bm25", "overlap"), ("word_tfidf", "overlap"), ("bm25", "word_tfidf"), ("char_tfidf", "bm25"), (f"exact_then_{BASE_BEST}", BASE_BEST)]
PAIRED = pd.DataFrame([paired(a, b) for a, b in pairs]); display(PAIRED.round(4))
""")
md(r"""
**Interpretation rule.** A method is called *better* only when the 95 % family-cluster interval for the paired nDCG@10 difference **excludes 0**; otherwise the difference is reported as *not distinguishable on this dev set*. Dev has few families per type, so wide intervals are expected.
""")
md(r"""
### 7.3 The representation question (H1) with the *tuned* machinery
""")
code(r"""
rows = []
for m in ("bm25", "word_tfidf", "char_tfidf"):
    for rep in ("A", "B", "C", "C_lite", "D"):
        b = BEST[m]; cfg = RunConfig(m, rep, b.norm, b.spell, b.weights, b.params); _, pq = run_cfg(cfg); s = summarize(pq).iloc[0]
        rows.append({"method": m, "rep": rep, "ndcg@10": s["ndcg@10"], "r@10": s["r@10"], "mrr": s["mrr"]})
REP_TUNED = pd.DataFrame(rows); display(REP_TUNED.pivot(index="method", columns="rep", values="ndcg@10")[["A", "B", "C", "C_lite", "D"]].round(3))
for g in ("product", "listing", "company"):
    cfg = FINAL["bm25"]; qs = [q for q in QUERIES_DEV if q["target_grain"] == g]
    out = {}
    for rep in ("A", "B", "C", "C_lite", "D"):
        c2 = RunConfig("bm25", rep, cfg.norm, cfg.spell, cfg.weights, cfg.params); pq = evaluate_run(run_split(RET, qs, c2), qs, QRELS_DEV, RET, c2); out[rep] = summarize(pq).iloc[0]["ndcg@10"]
    print(f"BM25 nDCG@10 by representation at {g} grain (n={int(summarize(pq).iloc[0]['n'])}):", {k: round(v, 3) for k, v in out.items()})
""")

md(r"""
### 7.3b Representation D — bounded comparison
D (structured semantic text from NB01: `Label: value` lines) is **not** in the selection grid. It is swapped into each method's *already selected* configuration and compared with that configuration's own representation, with a paired family-cluster bootstrap. Its labels (`Product`, `Description`, …) are tokens in almost every document, so a lexical ranker gains nothing from them; whether D helps an *embedding* model is a Notebook 04 question.
""")
code(r"""
def paired_frames(fa, fb, metric="ndcg@10", reps=4000):
    pa, pb = eligible(fa).set_index("query_id"), eligible(fb).set_index("query_id"); ids = pa.index.intersection(pb.index)
    d = pa.loc[ids, metric] - pb.loc[ids, metric]; fam = pa.loc[ids, "family"]
    groups = {f: d[fam == f].values for f in fam.unique()}; fl = list(groups); rng = np.random.RandomState(SEED); means = []
    for _ in range(reps):
        pick = rng.choice(len(fl), len(fl)); means.append(np.concatenate([groups[fl[i]] for i in pick]).mean())
    lo, hi = np.percentile(means, [2.5, 97.5]); return d.mean(), lo, hi, len(ids)
D_ROWS, D_PAIRS, D_BY_TYPE = [], [], []
for m in ("overlap", "word_tfidf", "bm25", "char_tfidf"):
    sel = BEST[m]; frames = {}
    for rep_ in (sel.representation, "D"):
        cfg = RunConfig(m, rep_, sel.norm, sel.spell, sel.weights, sel.params); _, pq = run_cfg(cfg); frames[rep_] = pq; e = eligible(pq)
        D_ROWS.append({"method": m, "rep": rep_ + (" (selected)" if rep_ == sel.representation else " (bounded extra)"), "ndcg@10": e["ndcg@10"].mean(), "mrr": e["mrr"].mean(), "r@10": e["r@10"].mean(), "p@10": e["p@10"].mean(), "n": len(e)})
        D_BY_TYPE.append(eligible(pq).groupby("query_type")["ndcg@10"].mean().rename(f"{m}|{rep_}"))
    diff, lo, hi, n_ = paired_frames(frames["D"], frames[sel.representation])
    D_PAIRS.append({"method": m, "D minus selected": diff, "selected_representation": sel.representation, "ci95_lo": lo, "ci95_hi": hi, "n_queries": n_, "CI excludes 0": bool(lo > 0 or hi < 0)})
D_TAB = pd.DataFrame(D_ROWS); display(D_TAB.round(4)); D_PAIR = pd.DataFrame(D_PAIRS); display(D_PAIR.round(4))
display(pd.concat(D_BY_TYPE, axis=1).round(3).T.loc[lambda d: d.index.str.contains("bm25|char")])
D_TAB.round(5).to_csv(OUT / "dev_metrics_representation_D.csv", index=False)
""")

md(r"""
### 7.4 Semantic relevance and commercial eligibility, reported separately
* **Semantic benchmark** — gain = `semantic_grade` (topic only); filters **off**; this is what a pure semantic-search model (NB04) is compared on.
* **Commercial benchmark** — gain = final `grade` (0 for ineligible rows); filters **on**; end-to-end quality with explicit constraints. A third row, *commercial grades without filters*, shows what ignoring constraints costs.
* **Denominators** are explicit: only queries with expected behaviour `results` and ≥ 1 relevant item *in that mode* are averaged; no-match / clarification queries are reported in §8.
""")
code(r"""
def off(cfg): return RunConfig(cfg.method, cfg.representation, cfg.norm, cfg.spell, cfg.weights, cfg.params, apply_filters=False)
SEMCOM, SEM_PQ = [], {}
cq_ids = {q["query_id"] for q in QUERIES_DEV if any(k in q["constraints"] for k in ("market_code", "exclude_market_code", "unit", "max_unit_price_usd", "lt_unit_price_usd", "min_stock", "max_moq", "lt_moq", "status_scope", "role", "business_type"))}
for name, cfg in FINAL.items():
    run_off = run_split(RET, QUERIES_DEV, off(cfg))
    sem = evaluate_run(run_off, QUERIES_DEV, QRELS_DEV, RET, off(cfg), grade_mode="semantic"); SEM_PQ[name] = sem
    com_off = evaluate_run(run_off, QUERIES_DEV, QRELS_DEV, RET, off(cfg), grade_mode="commercial")
    for label, pq_ in (("semantic (filters off, semantic grades)", sem), ("commercial (filters on, final grades)", FPQ[name]), ("commercial grades, filters off", com_off)):
        e = eligible(pq_); ec = e[e.query_id.isin(cq_ids)]
        SEMCOM.append({"method": name, "mode": label, "n_eligible (denominator)": len(e), "ndcg@10": e["ndcg@10"].mean(), "p@10": e["p@10"].mean(), "r@10": e["r@10"].mean(), "mrr": e["mrr"].mean(),
                       "n_constrained": len(ec), "ndcg@10 constrained only": ec["ndcg@10"].mean() if len(ec) else np.nan, "mean relevant items per query": e["n_relevant_in_scope"].mean()})
SEMCOM = pd.DataFrame(SEMCOM); display(SEMCOM.round(3).set_index(["method", "mode"]))
SEMCOM.round(5).to_csv(OUT / "dev_metrics_semantic_vs_commercial.csv", index=False)
nm_sem = [q["query_id"] for q in QUERIES_DEV if q["expected_behavior"] == "no_match" and any(r["semantic_grade"] >= 2 for r in QRELS_DEV if r["query_id"] == q["query_id"])]
print("constraint no-match queries that DO have semantically relevant items (relevant but commercially impossible):", nm_sem, [qmap_["text"] for qmap_ in QUERIES_DEV if qmap_["query_id"] in nm_sem])
""")

md(r"""
### 7.5 Comparison with the Wave-1 (v1) provisional baseline
Four steps separate the old numbers from the new ones, each changing one thing (all with the **Wave-1 frozen configurations**, so the retrieval code is held fixed):
**S1** Wave-1 queries and labels, all languages (must reproduce the stored Wave-1 numbers — a regression check of the pipeline) → **S2** the same, English queries only → **S3** the English queries that exist in both versions, scored with the **v2 labels** (isolates label / definition changes) → **S4** the final v2 English dev set (adds new queries, drops queries that moved to test) → **S4b** = S4 with the *re-selected* v2 configurations.
""")
code(r"""
V1DIR = OUT / "baseline_v1_provisional"; V1E = EVAL_DIR / "baseline_v1"
v1_frozen = json.loads((V1DIR / "frozen_lexical_config.json").read_text(encoding="utf-8")); v1_rep = pd.read_csv(V1DIR / "dev_metrics_final_configs.csv", index_col=0, encoding="utf-8-sig")
v1_q = [q for n in ("queries_dev",) for q in cfgmod.read_jsonl(V1E / f"{n}.jsonl")]; v1_r = cfgmod.read_jsonl(V1E / "qrels_dev.jsonl")
def to_cfg(d):
    return RunConfig(d["method"], d["representation"], d["norm"], d["spell"], tuple(d["weights"].items()), tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in d["params"].items()), d["apply_filters"])
V1CFG = {n: to_cfg(c) for n, c in v1_frozen["configs"].items()}
def ndcg_n(cfg, qs, rs, english_only=True):
    pq = evaluate_run(run_split(RET, qs, cfg), qs, rs, RET, cfg); e = eligible(pq, english_only=english_only); return e["ndcg@10"].mean(), len(e)
common = {q["query_id"] for q in v1_q if q["language"] == "en"} & {q["query_id"] for q in QUERIES_DEV}
qs_common = [q for q in QUERIES_DEV if q["query_id"] in common]; rs_common = [r for r in QRELS_DEV if r["query_id"] in common]
rows = []
for n, cfg in V1CFG.items():
    s1, n1 = ndcg_n(cfg, v1_q, v1_r, english_only=False); s2, n2 = ndcg_n(cfg, v1_q, v1_r); s3, n3 = ndcg_n(cfg, qs_common, rs_common); s4, n4 = ndcg_n(cfg, QUERIES_DEV, QRELS_DEV)
    new = FINAL.get(n) or (FINAL.get(f"exact_then_{BASE_BEST}") if n.startswith("exact_then_") else None)      # the v2 composite sits on the v2 best base method
    s5, n5 = ndcg_n(new, QUERIES_DEV, QRELS_DEV) if new is not None else (np.nan, 0)
    rows.append({"method": n, "v1 reported (stored)": v1_rep.loc[n, "ndcg@10"], "S1 v1 all-lang, v1 labels (reproduced)": s1, "S2 v1 English": s2, "S3 common English, v2 labels": s3, "S4 final v2 English dev (v1 config)": s4, "S4b final v2 English dev (re-selected config)": s5,
                 "n S1": n1, "n S2": n2, "n S3": n3, "n S4": n4})
V1CMP = pd.DataFrame(rows).set_index("method"); display(V1CMP.round(3))
assert np.allclose(V1CMP["v1 reported (stored)"], V1CMP["S1 v1 all-lang, v1 labels (reproduced)"], atol=1e-9), "the Wave-1 numbers must be reproduced exactly before they are compared"
V1CMP.round(5).to_csv(OUT / "dev_vs_baseline_v1.csv")
sel_diff = pd.DataFrame({"v1 selected": {n: v1_frozen["configs"][n]["representation"] + "|" + v1_frozen["configs"][n]["norm"] + f"|spell={int(v1_frozen['configs'][n]['spell'])}|" + json.dumps(v1_frozen['configs'][n]['params']) + json.dumps(v1_frozen['configs'][n]['weights']) for n in v1_frozen["configs"]},
                         "v2 selected": {n: (FINAL[n].representation + "|" + FINAL[n].norm + f"|spell={int(FINAL[n].spell)}|" + json.dumps(dict(FINAL[n].params)) + json.dumps(dict(FINAL[n].weights))) if n in FINAL else "-" for n in v1_frozen["configs"]}})
sel_diff["same"] = sel_diff["v1 selected"] == sel_diff["v2 selected"]; display(sel_diff)
print("v1 best base:", v1_frozen["best_base_method"], "| v2 best base:", BASE_BEST, "| v1 primary composite:", v1_frozen["primary_composite"], "| v2:", f"exact_then_{BASE_BEST}")
""")

md(r"""
## 8. Experiment 5 — no-match, ambiguity, unsupported constraints
Lexical systems return *something* whenever one token overlaps. We report how often that happens and whether the **top score** carries any signal — **without choosing a threshold** (the plan forbids arbitrary quality thresholds before review).
""")
code(r"""
rows = []
for n, pq in FPQ.items(): r = no_match_report(pq); rows.append({"method": n, **r})
display(pd.DataFrame(rows).set_index("method").round(3))
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return None
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
pq = FPQ[BASE_BEST]
res_scores = pq[(pq.expected_behavior == "results")]["top_score"]; nm_scores = pq[pq.expected_behavior == "no_match"]["top_score"]
print(f"{BASE_BEST}: P(top score of a real-answer query > top score of a no-match query) [AUC] = {auc(res_scores, nm_scores)} | n results={len(res_scores)}, n no-match={len(nm_scores)}")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, (lab, v) in enumerate([("results", res_scores), ("no_match", nm_scores), ("clarification", pq[pq.expected_behavior == "clarification"]["top_score"])]):
    ax.scatter(np.full(len(v), i) + np.random.RandomState(SEED).uniform(-0.15, 0.15, len(v)), v, s=16, color=plotstyle.SERIES[i], alpha=0.75, linewidths=0)
ax.set_xticks(range(3)); ax.set_xticklabels(["results", "no_match", "clarification"]); ax.set_ylabel("top score (scale differs by method)"); ax.set_title(f"Top-1 score by expected behaviour ({BASE_BEST})"); ax.grid(axis="x", visible=False)
plotstyle.save(fig, FIG / "nb03_nomatch_scores.png"); plt.show()
print("no-match queries and what they returned:")
for q in [q for q in QUERIES_DEV if q["expected_behavior"] == "no_match"]:
    res = RUNS[BASE_BEST][q["query_id"]][:2]; print(f"  {q['query_id']} {q['text']!r:40} ->", [name_of(q['target_grain'], e) for e, _ in res] or "(nothing)")
""")
md(r"### 8.1 Explicit constraints: filters on vs off, and constraints the data cannot express")
code(r"""
cq = [q for q in QUERIES_DEV if any(k in q["constraints"] for k in ("market_code", "unit", "max_unit_price_usd", "min_stock", "max_moq", "status_scope", "role", "business_type"))]
rows = []
for filt in (True, False):
    cfg = FINAL["bm25"]; cfg2 = RunConfig(cfg.method, cfg.representation, cfg.norm, cfg.spell, cfg.weights, cfg.params, apply_filters=filt)
    pq = evaluate_run(run_split(RET, cq, cfg2), cq, QRELS_DEV, RET, cfg2); e = eligible(pq)
    rows.append({"filters": "ON" if filt else "OFF", "n_constrained_queries": len(cq), "n_eligible": len(e), "ndcg@10": e["ndcg@10"].mean(), "p@10": e["p@10"].mean(),
                 "violating results in top-10 (sum)": int(pq["violations@10"].sum()), "of evaluated results": int(pq["evaluated@10"].sum()),
                 "queries with >=1 violation": int((pq["violations@10"] > 0).sum())})
display(pd.DataFrame(rows).round(3))
print("Unsupported constraints in dev queries (reported, NOT applied):")
display(Q[Q.unsupported_constraints.map(bool)][["query_id", "text", "unsupported_constraints"]])
""")
md(r"**H6** is tested by the table above: with filters OFF, violations appear in the top-10; with filters ON they are zero by construction (the mask removes violating candidates before ranking). The unsupported constraints (certification, lead time, packaging, price sort order, supplier reliability) cannot be enforced from this data and are never silently relaxed or applied.")

md(r"""
## 9. Experiment 6 — indexing time and latency (recorded hardware)
Index build time = median of 5 fresh builds; **cold** = first pass over the dev queries immediately after a build; **warm** = 4 further passes (p50/p95 per query). Single-process, CPU only, queries issued sequentially.
""")
code(r"""
def build_seconds(cfg, grain, reps=5):
    ts = []
    for _ in range(reps):
        r = Retriever({g: PRO[g] for g in PRO}, textnorm.NORMALIZATIONS); t0 = time.perf_counter(); r.index(grain, cfg); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
timing = []
for name, cfg in FINAL.items():
    for grain in ("product", "listing", "company"):
        qs = [q for q in QUERIES_DEV if q["target_grain"] == grain]
        if not qs: continue
        r = Retriever({g: PRO[g] for g in PRO}, textnorm.NORMALIZATIONS); r.index(grain, cfg)
        t = time_queries(lambda q, r=r: r.search(q, cfg, k=10), qs, repeats=5)
        timing.append({"method": name, "grain": grain, "docs": len(r.corpora[grain]), "build_s_median": build_seconds(cfg, grain), "queries": t["n_queries"], "cold_pass_mean_ms": t["cold_first_pass_mean_ms"], "warm_p50_ms": t["warm_p50_ms"], "warm_p95_ms": t["warm_p95_ms"]})
TIMING = pd.DataFrame(timing); display(TIMING.round(3))
cfgmod.write_json(OUT / "timing_report.json", {"hardware": {k: ENV[k] for k in ("python", "platform", "machine", "processor", "logical_cpus")}, "protocol": "median of 5 fresh builds; cold = first pass; warm = 4 repeat passes; sequential; CPU only; scope filters included", "rows": TIMING.round(5).to_dict("records")})
fig, ax = plt.subplots(figsize=(8, 3.2)); piv = TIMING.pivot(index="method", columns="grain", values="warm_p95_ms").reindex(list(FINAL)); x = np.arange(len(piv))
for j, g in enumerate(piv.columns): ax.bar(x + (j - 1) * 0.26, piv[g], 0.24, color=plotstyle.color_for(g), label=g, edgecolor=plotstyle.SURFACE, linewidth=1.5)
ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=15); ax.set_ylabel("warm p95 latency (ms)"); ax.set_title("Query latency (warm p95) by method and grain"); ax.legend(); ax.grid(axis="x", visible=False)
plotstyle.save(fig, FIG / "nb03_latency.png"); plt.show()
""")
md(r"""
**Reading the timing table.** Absolute numbers are for this laptop-class CPU, a pure-Python/NumPy implementation and a corpus of only 279–888 documents; they do **not** predict behaviour at production scale (that is Notebook 08). Two caveats: (1) the tuned `overlap`/`word`/`bm25` configurations switch on *query spelling correction*, a pure-Python edit-distance scan of the vocabulary, which dominates their latency and explains why they are slower than the character n-gram model (spell-correction is off there); (2) cold ≈ warm here because all vectors are precomputed at build time, so "cold" is not a model-loading cost (no models are used in this wave). Latency also includes building the candidate mask.
""")

md(r"""
## 10. Failure analysis
Each failed dev query (expected `results`, nDCG@10 < 0.5; or `no_match`/`clarification` that returned results) of the **exact-first composite on the best base method** is assigned *one* primary cause by transparent rules, then examples are inspected.
""")
code(r"""
PRIMARY = f"exact_then_{BASE_BEST}"; pq = FPQ[PRIMARY].copy(); qmap = {q["query_id"]: q for q in QUERIES_DEV}; qrel = qrels_index(QRELS_DEV)
vocab = {t for g in PRO.values() for text in g["text_C"] for t in textnorm.tokenize(text, textnorm.N1)}
def cause(row):
    q = qmap[row.query_id]; run = RUNS[PRIMARY][row.query_id]; grades = qrel.get(row.query_id, {}); top1 = grades.get(run[0][0], 0) if run else None
    toks = textnorm.tokenize(q["text"], textnorm.N1); oov = np.mean([t not in vocab for t in toks]) if toks else 1
    if row.expected_behavior == "no_match": return "no-match false positive" if row.returned_any else None
    if row.expected_behavior == "clarification": return "ambiguous query answered without clarification" if row.returned_any else None
    if row["ndcg@10"] >= 0.5 or not row.has_relevant: return None
    if q["query_type"] == "exact_code": return "exact-code miss (code damaged / unmatched)"
    if q["query_type"] == "typo": return "typo not recovered"
    if q["query_type"] == "paraphrase": return "paraphrase: no shared vocabulary"
    if row.has_unsupported: return "unsupported constraint present"
    dp = row["distinct_products@10"]
    if row.grain == "listing" and dp == dp and dp is not None and dp <= 2: return "listing duplicates: same product fills top-10"
    if top1 == 0: return "irrelevant top result (generic / ambiguous words)"
    return "relevant item ranked low / partial coverage"
pq["cause"] = pq.apply(cause, axis=1); fails = pq[pq.cause.notna()].copy()
display(fails.groupby("cause").agg(queries=("query_id", "size"), types=("query_type", lambda s: ", ".join(sorted(set(s))))).sort_values("queries", ascending=False))
print(f"{len(fails)} failing/flagged of {len(pq)} dev queries ({len(eligible(pq))} eligible)")
""")
code(r"""
def describe(qid, k=3):
    q = qmap[qid]; run = RUNS[PRIMARY][qid][:k]; g = q["target_grain"]; grades = qrel.get(qid, {})
    rel = sorted([(gr, e) for e, gr in grades.items() if gr >= 2], reverse=True)[:2]
    got = "; ".join(f"{name_of(g, e)} [grade {grades.get(e, 0)}]" for e, _ in run) or "(nothing)"
    exp = "; ".join(f"{name_of(g, e)}" for _, e in rel if e in set(RET.corpora[g]['entity_id'])) or "(none)"
    return {"query": f"{qid} {q['text']}", "type": q["query_type"], "returned (top 3)": got, "expected (examples)": exp}
EX = fails.sort_values(["cause", "query_id"]).groupby("cause").head(2)
display(pd.DataFrame([{**describe(r.query_id), "cause": r.cause} for r in EX.itertuples()]).set_index("cause"))
fails[["query_id", "query_type", "language", "grain", "expected_behavior", "ndcg@10", "cause"]].merge(Q[["query_id", "text"]], on="query_id").to_csv(OUT / "error_analysis_dev.csv", index=False, encoding="utf-8-sig")
""")
md(r"""
### 10.1 Targeted probes for the failure classes named in the plan
""")
code(r"""
print("1) exact-code misses:"); show("20230", cfg=RunConfig("exact")); show("020230", cfg=RunConfig("exact")); show("0203.29", cfg=RunConfig("exact"))
print("\n2) typos (word-level vs character n-grams):"); show("chokolate bars", cfg=BEST["bm25"], k=3); show("chokolate bars", cfg=BEST["char_tfidf"], k=3)
print("\n3) generic titles at listing grain: the same product's listings tie on text; order = canonical id:"); show("frozen tuna", grain="listing", cfg=BEST["bm25"], k=7)
print("\n4) unsupported filter shown honestly (halal is not a field):"); show("halal certified frozen chicken supplier", grain="listing", cfg=BEST["bm25"], k=3)
""")

md(r"""
## 11. Frozen configuration, outputs, and the held-out gate
The tuned configurations are **frozen now** — before any held-out query is scored — and written with the approved dataset fingerprint. Freezing means: *if* the owner later authorises a held-out evaluation, it must use exactly these configurations (and the recommended NB04 baselines below). The notebook then shows that the gate is bound to the fingerprint and that nothing was scored.
""")
code(r"""
REC = {"lexical_floor": "bm25", "primary_lexical_baseline": PRIMARY, "typo_aware_alternative": "char_tfidf", "identifier_lookup": "exact"}
FROZEN = {"status": "frozen_before_held_out_evaluation", "dataset_version": MAN["dataset_version"], "dataset_fingerprint": FP, "release_fingerprint": REPORT["research_release_fingerprint"], "seed": SEED,
          "projection_company_sha256": PM["projections"]["company"]["sha256"], "english_only": True, "deferred_non_english_queries_excluded": MAN["n_deferred_non_english_queries"], "deferred_non_english_dev_queries": len(DEFERRED_DEV), "held_out_excluded_queries": ["Q011", "Q137"],
          "selection_rule": "highest dev nDCG@10 (commercial grades, filters on); ties -> smallest config label", "selection_grid": "Wave-1 grid unchanged (representations B and C_lite); D evaluated outside the grid",
          "tuned_on": "English dev split only", "qrels_approved_by_owner": APPROVAL["approved"], "approval_fingerprint": APPROVAL["approval"]["dataset_fingerprint"],
          "configs": {n: c.as_dict() for n, c in FINAL.items()}, "best_base_method": BASE_BEST, "primary_composite": PRIMARY,
          "cv_optimism": CV.round(5).to_dict("index"), "representation_D": D_TAB.round(5).to_dict("records"),
          "recommended_baselines_for_nb04": REC, "held_out_status": "NOT SCORED in NB03; owner approval is on file for this fingerprint, a held-out run must use these frozen configurations only"}
cfgmod.write_json(OUT / "frozen_lexical_config.json", FROZEN)
EXP1.round(5).to_csv(OUT / "dev_metrics_experiment1.csv", index=False); overall.round(5).to_csv(OUT / "dev_metrics_final_configs.csv"); ST.round(5).to_csv(OUT / "dev_metrics_by_query_type.csv")
cfgmod.write_json(OUT / "dev_metrics_final_configs.json", {"mode": MODE, "n_eligible": int(overall["n"].iloc[0]), "metrics": overall.drop(columns="n").round(5).to_dict("index")})
pd.concat([pq_.assign(method=n) for n, pq_ in FPQ.items()]).drop(columns=["family"]).to_csv(OUT / "dev_per_query_metrics.csv", index=False, encoding="utf-8-sig")
recs = []
for n, cfg in FINAL.items(): recs += [{**r, "method": n} for r in run_to_records(RUNS[n], QUERIES_DEV, cfg, RET.corpora, top=10)]
cfgmod.write_jsonl(OUT / "dev_ranked_results_top10.jsonl", recs)
EXP2.round(5).to_csv(OUT / "dev_metrics_normalization.csv", index=False); PAIRED.round(5).to_csv(OUT / "dev_paired_bootstrap.csv", index=False)
print("written:", sorted(p.name for p in OUT.iterdir() if p.is_file()))
""")
code(r"""
# the held-out gate: bound to the exact approved fingerprint; NOTHING is scored in this notebook
try:
    E.require_test_approval(EVAL_DIR, "sha256:" + "0" * 64); print("!! gate accepted a wrong fingerprint")
except E.HeldOutNotApproved as err:
    print("gate refuses a mismatching fingerprint (expected):", err)
print("gate for the approved fingerprint authorises a LATER explicit held-out run:", E.require_test_approval(EVAL_DIR, FP)["approved"], "| scored in this notebook: no")
for qs_, label in (([q for q in cfgmod.read_jsonl(EVAL_DIR / "queries_test.jsonl")][:3], "test queries"), ([{"query_id": "Q011", "split": "dev", "held_out_excluded": True}], "held_out_excluded")):
    try:
        tune_on_dev(RET, qs_, [], []); print("!! tuning accepted", label)
    except AssertionError as err: print(f"tune_on_dev refuses {label}:", err)
assert not list(OUT.glob("*test*metrics*")), "no held-out metrics may exist"
HELD_OUT = {"scored": False, "reason": "NB03 is development-only; owner approval is on file but a held-out run is a separate, explicit step"}
""")
code(r"""
# reproducibility: rebuilt indexes and a repeated run must give identical rankings; source repository must be unchanged
again = run_split(Retriever(PRO, textnorm.NORMALIZATIONS), QUERIES_DEV, FINAL["bm25"])
print("deterministic rerun with fresh indices identical:", again == RUNS["bm25"])
sha = lambda run: hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:16]
print("run hash (bm25 tuned, dev):", sha(RUNS["bm25"]), "| exact_first:", sha(RUNS[PRIMARY]))
DIFF = release.diff_hashes(BEFORE, release.repo_file_hashes(DATA_ROOT)); print("data repository diff:", DIFF); assert not (DIFF["added"] or DIFF["removed"] or DIFF["modified"])
RUN_RECORD = {"notebook": "03_lexical_search_benchmark", "mode": MODE, "dataset_version": MAN["dataset_version"], "dataset_fingerprint": FP, "parent_dataset_fingerprint": MAN["parent_dataset_fingerprint"],
              "approval_fingerprint": APPROVAL["approval"]["dataset_fingerprint"], "release_fingerprint": REPORT["research_release_fingerprint"], "release_id": REPORT["release_id"],
              "projection_sha256": {g: m_["sha256"] for g, m_ in PM["projections"].items()}, "frozen_config_sha256": hashlib.sha256((OUT / "frozen_lexical_config.json").read_bytes()).hexdigest(),
              "english_dev_queries": len(QUERIES_DEV), "metric_eligible_queries": int(overall["n"].iloc[0]), "no_match_queries": sum(q["expected_behavior"] == "no_match" for q in QUERIES_DEV),
              "ambiguous_queries": sum(q["expected_behavior"] == "clarification" for q in QUERIES_DEV), "deferred_non_english_dev_queries_excluded": len(DEFERRED_DEV),
              "held_out_excluded": ["Q011", "Q137"], "held_out_scored": False, "grid_configurations": int(len(TUNE)), "run_hash_bm25_dev": sha(RUNS["bm25"]), "run_hash_primary_dev": sha(RUNS[PRIMARY]),
              "baseline_v1_provisional": "artifacts/lexical/baseline_v1_provisional/"}
cfgmod.write_json(OUT / "nb03_run_record.json", RUN_RECORD); print(json.dumps({k: RUN_RECORD[k] for k in ("dataset_fingerprint", "frozen_config_sha256", "metric_eligible_queries", "grid_configurations")}))
""")

md(r"## 12. Summary of measured results (generated from this execution)")
code(r"""
o = overall; best_m = o["ndcg@10"].drop("exact").idxmax()
sc = SEMCOM.set_index(["method", "mode"])
lines = [f"**Mode:** {MODE}. English dev queries: {len(QUERIES_DEV)}; metric-eligible (expected results, >= 1 relevant): {int(o['n'].iloc[0])}; no-match {sum(q['expected_behavior']=='no_match' for q in QUERIES_DEV)} and ambiguous {sum(q['expected_behavior']=='clarification' for q in QUERIES_DEV)} are scored separately (§8).",
         "**Overall dev nDCG@10, commercial / filters on (tuned):** " + ", ".join(f"{n} = {o.loc[n, 'ndcg@10']:.3f}" for n in o.index) + ".",
         "**Semantic benchmark (semantic grades, filters off), nDCG@10:** " + ", ".join(f"{n} = {sc.loc[(n, 'semantic (filters off, semantic grades)'), 'ndcg@10']:.3f}" for n in o.index) + f" (n = {int(sc.loc[(PRIMARY, 'semantic (filters off, semantic grades)'), 'n_eligible (denominator)'])}).",
         "**Commercial grades without filters, nDCG@10:** " + ", ".join(f"{n} = {sc.loc[(n, 'commercial grades, filters off'), 'ndcg@10']:.3f}" for n in o.index) + ".",
         f"**Best non-exact method on dev:** {best_m} (nDCG@10 {o.loc[best_m, 'ndcg@10']:.3f}; MRR {o.loc[best_m, 'mrr']:.3f}; Recall@10 {o.loc[best_m, 'r@10']:.3f}).",
         "**Cross-validated optimism of tuning:** " + ", ".join(f"{m} {CV.loc[m, 'optimism']:+.3f}" for m in CV.index) + ".",
         "**Paired differences (95 % family-cluster CI):** " + "; ".join(f"{r.A} − {r.B} = {r['mean_diff(A-B)']:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]" for _, r in PAIRED.iterrows()) + ".",
         "**Representation D vs each method's selected representation (paired):** " + "; ".join(f"{r['method']} {r['D minus selected']:+.3f} vs {r['selected_representation']} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]" for _, r in D_PAIR.iterrows()) + ".",
         "**Slices (nDCG@10, " + PRIMARY + "):** " + ", ".join(f"{t} = {ST.loc[t, PRIMARY]:.2f} (n={int(ST.loc[t, 'n'])})" for t in TYPES if t in ST.index and not np.isnan(ST.loc[t, PRIMARY])) + ".",
         "**No-match false-positive rate:** " + ", ".join(f"{n} {no_match_report(pq_)['no_match_false_positive_rate']:.2f}" for n, pq_ in FPQ.items()) + "."]
display(Markdown("\n\n".join("- " + l for l in lines)))
""")
md(r"""
## 13. Findings, limitations, and what is *not* claimed
""")
code(r"""
rt = REP_TUNED.pivot(index="method", columns="rep", values="ndcg@10")
sig = PAIRED[PAIRED["CI excludes 0"]]
f = [f"**H1 (representations).** Tuned nDCG@10, A -> B: " + ", ".join(f"{m} {rt.loc[m, 'A']:.2f} -> {rt.loc[m, 'B']:.2f}" for m in rt.index) + f"; C vs B: " + ", ".join(f"{m} {rt.loc[m, 'C'] - rt.loc[m, 'B']:+.3f}" for m in rt.index) + f"; C_lite vs B: " + ", ".join(f"{m} {rt.loc[m, 'C_lite'] - rt.loc[m, 'B']:+.3f}" for m in rt.index) + ".",
     "**H2 (method ordering).** Pairs whose 95 % family-cluster interval excludes 0: " + (", ".join(f"{r.A} vs {r.B} ({r['mean_diff(A-B)']:+.3f})" for _, r in sig.iterrows()) or "none") + ". All other pairwise differences are not distinguishable on this dev set.",
     "**H3 (typos).** Typo-slice nDCG@10 for the tuned methods: " + ", ".join(f"{n} {ST.loc['typo', n]:.2f}" for n in ST.columns if n != "n") + f" (n = {int(ST.loc['typo', 'n'])}).",
     "**H5 (exact lookup).** exact_code slice: " + ", ".join(f"{n} {ST.loc['exact_code', n]:.2f}" for n in ST.columns if n != "n") + "; exact-first composite vs its base text method: " + f"{PAIRED.iloc[-1]['mean_diff(A-B)']:+.3f} [{PAIRED.iloc[-1].ci95_lo:+.3f}, {PAIRED.iloc[-1].ci95_hi:+.3f}].",
     "**H8 (representation D, bounded).** D minus the selected representation: " + "; ".join(f"{r['method']} {r['D minus selected']:+.3f} (CI [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}])" for _, r in D_PAIR.iterrows()) + ". " + ("No interval excludes 0, so D is not distinguishable from the selected representation for any lexical method" if not D_PAIR["CI excludes 0"].any() else "An interval excludes 0: " + ", ".join(D_PAIR[D_PAIR["CI excludes 0"]].method)) + "; D stays outside the selection grid and its value for embeddings is a Notebook 04 question."]
display(Markdown("\n\n".join("- " + x for x in f)))
""")
md(r"""
### Limitations — read before quoting any number
1. **Labels are the owner-approved v2 dataset, but still synthetic, author-generated and template-based.** Approval fixes the fingerprint, not the real-world validity of the judgments; any later change to a label voids the approval and every number here.
2. **Development split only; the held-out split is not scored** and the configurations are frozen here. Held-out results will be the first unbiased numbers.
3. **Possible lexical bias.** Concept maps were authored from the same descriptions the lexical systems index; keyword queries therefore favour lexical methods. Paraphrase and (later) cross-lingual slices are the counter-evidence.
4. **Small slices.** 81 eligible English dev queries from few families; several slices have < 10 queries; most pairwise comparisons are inconclusive. Precision@k ceilings are below 1 for most queries (few relevant items per query).
5. **Semantic and commercial numbers are not interchangeable**: constraint-aware (commercial) quality depends on structured filters, which are a research subset (no increments, maximum order, unit conversion, FX — Notebook 07).
6. **English scope only.** Arabic / mixed queries (24) are deferred; the corpus has no Arabic text.
7. **Grain asymmetry:** product grain dominates; listing and company results are indicative only. Listing text cannot order listings of one product (ties by canonical id).
8. **No threshold** for "no result" was selected; lexical systems answer most no-match queries with something.
9. **Wave-1 comparison (§7.5)** changes one factor at a time but cannot separate interaction effects.

### Reproducibility
Seeded and deterministic (fresh-index rerun identical, §11). The run binds to the dataset fingerprint above, the NB01 projection hashes and the release fingerprint; environment and hardware are in `artifacts/lexical/environment_nb03.json`.
""")
