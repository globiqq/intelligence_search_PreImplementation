# Wave 1 report — Search & Intelligent Retrieval research (Notebooks 01–03)

Status: **complete, awaiting owner review.** *Notebook 01 was corrected and hardened after the first delivery — see the "NB01 hardening addendum" at the end; where it differs from the text below, the addendum is current.* Notebooks 04–08 not started. Nothing staged, committed, pushed or uploaded.
All relevance judgments are **provisional (generated, not owner-approved)**. The held-out test split was **not scored**.

## 1. Inputs and fingerprints (actual)
| Item | Value |
|---|---|
| Data repository | `Data_Project_graduation` @ `5e35abf4fab021c9e69042e77abea6404ba43798` (branch `main`); only change in the working tree is the untracked `Globiq_Search_Research_Plan.md` (not created by this work) |
| Release | `sm06b-c2416a5cf4dae52c21fa01a1645ac5be2e91647a31c7d3f3b1ce6a9b919f21bc` = documented release |
| Pointer / manifest SHA-256 (LF-normalised) | `6f131cc6295943e70bf81a920f06fa4a7955bf1ea24c5646c82389bf93f35c86` (matches documentation) |
| Research release fingerprint | `artifacts/release/release_fingerprint.json` → `research_release_fingerprint` |
| Evaluation dataset fingerprint | `sha256:831647439977f2fe545b43d…` (full value in `artifacts/evaluation/evaluation_manifest.json`) |
| Counts verified | 279 products · 500 companies · 932 listings (792 active / 96 out-of-stock / 44 inactive) · 92 markets · 500 roles · 1,672 associations · 558 RFQs · 835 offers |
| Source unchanged | SHA-256 of all 233 data-repository files identical before/after every notebook and before/after the whole session |

**Important validation finding.** The official command `python -m src.synthetic.marketplace_release validate` **fails on this checkout** (`SM06_EXECUTION_ERROR: Company-stage input check failed: planning artifact hash or size mismatch`). Cause (refined in the addendum): `core.autocrlf=true` makes working-tree bytes CRLF while the planning hashes are LF-based, the source repository itself pins one schema with CRLF bytes (so no single line-ending convention passes), and upstream inputs in git-ignored `data/processed/` are absent. I did not modify the repository to "fix" this. Instead `globiq_search.release.verify_release` independently verified: pointer == immutable manifest; every one of the 11 artifact SHA-256 values and sizes (after CRLF→LF folding); all 10 JSON Schemas; every expected count. **All 70 checks pass** (the original 37 plus primary-key uniqueness, 21 foreign-key references and join cardinality). This is a consumer-side equivalent, *not* the official command — please confirm that is acceptable.

## 2. File inventory (`search-research/`, 6.8 MB)
| Path | Contents |
|---|---|
| `README.md`, `requirements-research.txt`, `pytest.ini`, `config/research_config.json` | workspace docs, pinned deps, configuration |
| `src/globiq_search/` (15 modules; `commercial` and `quality` added by the hardening) | `release` (verification/fingerprint/hash-diff), `loader`, `projections` (product/listing/company, A/B/C/C_lite, join audit), `textnorm` (boilerplate, Arabic, tokenization, codes, spell-correction), `constraints` (Decimal filters), `lexical` (exact, overlap, TF-IDF, BM25, char n-gram, exact-first), `metrics`, `query_bank` (concept maps + query specs), `evalset` (drafting, split, validation, fingerprint, approval gate), `benchmark`, `envinfo`, `plotstyle`, `config` |
| `tests/` (10 files, **122 tests**; `test_nb01_hardening.py` added) | see §4 |
| `tools/` | `build_notebooks.py`, `nb01_cells.py`, `nb02_cells.py`, `nb03_cells.py` (notebook sources) |
| `notebooks/` | `01_search_data_analysis.ipynb`, `02_search_evaluation_dataset.ipynb`, `03_lexical_search_benchmark.ipynb` — executed, outputs saved |
| `artifacts/release/` | `release_fingerprint.json` (incl. official-validator outcome + all checks), `environment_nb01.json` |
| `artifacts/projections/` | `{product,listing,company}_projection.jsonl`, `projection_manifest.json`, `field_mapping.json`, `representation_comparison.csv` |
| `artifacts/evaluation/` | `queries_dev/test.jsonl`, `qrels_dev/test.jsonl`, `rubric.md`, `coverage_report.json`, `review_sheet_queries.csv`, `review_sheet_qrels.csv`, `pooling_audit_for_review.csv`, `evaluation_manifest.json`, `approval.template.json` (**no `approval.json`**) |
| `artifacts/lexical/` | dev metrics (CSV/JSON, by type/normalization/final config), `tuning_grid_results_dev.csv` (312 configs), `dev_per_query_metrics.csv`, `dev_ranked_results_top10.jsonl`, `error_analysis_dev.csv`, `dev_paired_bootstrap.csv`, `timing_report.json`, `frozen_lexical_config.json`, `environment_nb03.json` |
| `reports/` | `01_data_quality_report.json`, `test_results.txt`, `figures/` (15 PNG), this report |

## 3. Reproduction (PowerShell, from `search-research/`)
```powershell
python -m pip install -r requirements-research.txt
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest                                  # 122 tests
python tools/build_notebooks.py 01 --run          # ~15 s, fresh kernel, saves outputs
python tools/build_notebooks.py 02 --run          # ~20 s
python tools/build_notebooks.py 03 --run          # ~8 min (312-config dev grid)
# optional other checkout: $env:GLOBIQ_DATA_ROOT = "D:\path\to\Data_Project_graduation"
```
Environment used: Python 3.14.6, Windows 11 (10.0.22631), Intel64 Family 6 Model 167, 12 logical CPUs; numpy 2.4.6, pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0, matplotlib 3.11.0. No models downloaded, no network used.

## 4. Actual execution and test results
| Notebook | Result |
|---|---|
| 01 | re-executed after hardening: 31/31 code cells, 0 errors; all joins 0 orphans / 0 row multiplication; independent regeneration byte-identical; source-unchanged assertion passed |
| 02 | 0 errors; 159 queries (110 dev / 49 test, 30.8 % test), 908 judgments (611 dev / 297 test); 18 validation checks pass; regeneration byte-identical |
| 03 | 0 errors; 30/30 code cells executed; rerun on fresh indices gives identical rankings; held-out scoring attempt **blocked as designed** |

**pytest:** `128 passed in ~30 s` (`reports/test_results.txt`). Covered: unique IDs; join cardinality; schema/projection columns; null preservation; status handling (888 visible / 792 active); reproducibility; source unchanged; tamper detection on release artifacts; exact code (leading zeros, dotted, heading prefix, dropped-zero miss); deterministic ties (also under shuffled input); empty query; no-match; duplicate IDs; inactive exclusion for every method; hand-computed BM25 / P / R / MRR / nDCG; Decimal constraint boundaries; family-split leakage and dangling-reference detection; approval gate (absent / wrong fingerprint / unnamed approver / corrupt file); held-out scoring and tuning-on-test refusal; artifact hashes. Tests were run only on the final code state; Notebook 03's text-only edits after its last execution (three corrected sentences in a markdown cell) did not change any code or output.

## 5. Findings (all on synthetic data; dev split; provisional labels)
**Data (Notebook 01).** Release is internally consistent. Listing text is a pure function of its product: 888 visible listings carry only 279 distinct texts, so text cannot order listings within a product. Reference description is the load-bearing text (product distinct-text ratio A 0.746 → B 1.000); the templated specification text (C) raises nearest-neighbour similarity (0.486 → 0.565). 233/279 product names are the generic `Synthetic trade sample for …`. No Arabic script occurs in any string cell of the eight inspected canonical tables (scope stated in NB01 §7). Visibility ≠ eligibility (888 vs 792; 22 inactive listings hold stock). Prices/stock/MOQ are strings needing `Decimal`; `maximum_order_quantity` is always null; 22 codes would be corrupted if parsed as integers.

**Evaluation set (Notebook 02).** 159 queries, 10 types, EN/AR/mixed, product/listing/company, exhaustive provisional judgments from a hand-authored concept map, zero family leakage, 3 expected behaviours (133 results / 16 no-match / 10 clarification), 5 queries declaring constraints the data cannot express.

**Lexical baseline (Notebook 03; dev nDCG@10, 91 eligible queries, 39 families).**
| Method (tuned on dev) | nDCG@10 | Recall@10 | MRR |
|---|---|---|---|
| exact only | 0.166 | 0.176 | 0.176 |
| overlap (simple baseline) | 0.650 | 0.678 | 0.687 |
| word TF-IDF | 0.647 | 0.684 | 0.679 |
| BM25 | 0.672 | 0.686 | 0.711 |
| char n-gram TF-IDF | 0.674 | 0.723 | 0.703 |
| exact-first + char n-gram | **0.720** | 0.767 | 0.745 |

Reliably distinguishable only: BM25 > word TF-IDF (+0.025, CI [0.007, 0.048]) and exact-first > char alone (+0.046, [0.014, 0.088]). Arabic: exactly 0 for every variant (0 Arabic tokens indexed). Lexical systems answer 67–83 % of no-match queries with something (score gives weak signal, AUC ≈ 0.59). Filters on vs off (19 constrained queries): top-10 violations 0 vs 132/180; nDCG@10 0.874 vs 0.447. Biggest gains came from the reference description, light stemming + vocabulary spelling correction, and exact identifier lookup — not the ranking formula. Cross-validated tuning optimism ≤ 0.021.

## 6. Limitations
Provisional qrels (no approval); dev split only; possible lexical bias because concept maps were authored from the same descriptions the systems index; small slices (7–21 queries) and few families → wide intervals; synthetic template corpus; latency measured on a tiny corpus with pure-Python code (spell-correction dominates the slower configurations; no scale inference); candidate filtering is a research subset (no increments / max-order / unit conversion / FX); product grain dominates (67 of 91 eligible queries); no score threshold proposed; one supplier market per product, 92 markets (e.g. Germany absent).

## 7. Manual review checklist (what I need you to check)
1. **Query wording and labels** — `artifacts/evaluation/review_sheet_queries.csv` (159 rows): realistic text? language/type/intent right? constraint extraction right? `expected_behavior` right (esp. the 16 no-match, 10 clarification, and constraint no-matches "tuna from Sweden", "olive oil from Japan", AND-query "coffee and tea" → no-match)?
2. **Concept maps** — `src/globiq_search/query_bank.py` (`CONCEPTS`): grade 3/2/1 products and hard negatives. Pay special attention to judgment calls: `leather_handbags` (plastic/textile handbags = marginal), `cotton_tshirts` (non-cotton = marginal), `tennis_shoes`, `mineral_water` (flavoured waters graded 2), `heading_6403`, `amb_*` umbrellas, "20230" (dropped zero) expected to resolve to beef.
3. **Exhaustive-scope assumption** — was any ungraded product actually relevant? Start with `pooling_audit_for_review.csv` (239 head-noun overlaps; mostly generic words).
4. **Derived judgments** — `review_sheet_qrels.csv` rows with `basis` = `constraint_violation`, `status_policy`, `portfolio_join`: are the zeros/grades fair (inactive listings = 0; out-of-stock stays relevant)?
5. **Arabic glosses/translations** (23 Arabic + 1 mixed query) — review correctness; note the catalog is English-only.
6. **Split** — families/queries assigned to `test`; confirm you accept them as held-out before freezing.
7. **Constraint semantics** — inclusive bounds; "buy 500 kg" ⇒ MOQ ≤ 500 ≤ stock (no increment / max-order check).
8. **Notebook narrative** — read §1.1 of Notebook 01, §3 and §11 of Notebook 02, §6.4/§10/§13 of Notebook 03; check that every conclusion is worded no more strongly than its table.
9. **Spot-check** 10 random rows of `dev_ranked_results_top10.jsonl` against `review_sheet_qrels.csv`.
10. **To approve**: copy `approval.template.json` → `approval.json`, set `approved=true`, `approved_by`; keep the fingerprint (any later edit voids it).

## 8. Decisions that need you
1. **Workspace location:** I created `MarketPlace_searchEngine/search-research/` (sibling of the data repo). Move/rename if you prefer another place.
2. **Release validation:** accept the independent verification, or fix the root causes so the official command can run? Setting `core.autocrlf=false` alone is NOT sufficient (the source repository mixes LF and CRLF pins and needs the git-ignored `data/processed` inputs; see addendum). I changed nothing in the data repo.
3. **Label approval** (§7) before any benchmark claim; and whether to authorise the held-out run afterwards.
4. **Arabic strategy for Wave 2:** the catalog has no Arabic text — add Arabic catalog fields/translations, rely on multilingual embeddings, or add query translation? Lexical tuning cannot fix this.
5. **Upstream data defects to report to the data owners:** `TÃ¼rkiye` mojibake (3 cells; repaired only inside the search projections, see the final-checks addendum); duplicated word `Synthetic Synthetic …`; 233 generic product names; listings of one product share identical text; basis-quantity string forms (`1`, `1.000`, `1.000000`); `maximum_order_quantity` always null; no Germany/US/France in markets.
6. **Normalization defaults** worth carrying into Wave 2 baselines: light stemming + vocabulary spelling correction (+0.10 nDCG@10 for word models) — adopt as baseline defaults?
7. **Listing ordering** within a product cannot come from text; confirm that deterministic ID tie-breaking plus structured fields (price/stock/MOQ) is the intended research stance until Notebook 06/07.
8. **Authorise Wave 2 (04–06)?** — not started; waiting for your decision.

## NB01 hardening addendum
Scope: Notebook 01 and its helper modules only. Qrels, evaluation splits, lexical tuning and NB02/NB03 notebooks were **not** modified or re-run.

**Official validator — root causes (reproduced in NB01 §1.1; nothing in the data repo was changed).** (1) CRLF working-tree bytes against LF-pinned planning hashes (same bytes pass after CRLF→LF folding). (2) The repository pins `schemas/company_stage.proposed.schema.json` against its **CRLF** bytes while other pins are LF, and 15 tracked files are committed with CRLF, so a pure-LF export fails at the schema pin. (3) With the committed bytes reproduced exactly, the validator stops because git-ignored `data/processed/analytics/trade_intelligence_release.json` is absent. Status: **FAILED / unresolved upstream.**
**Validation layers (reported separately).** Official validator: FAIL. Raw-byte integrity: FAIL (0/11 artifacts). Normalised-content integrity: PASS (11/11 hash and size). Consumer-side validation: PASS (70/70).

**Representation D (experimental, additive).** Labelled `Label: value` lines from verified descriptive canonical fields only; commercial/identifier fields stay structured; field-level provenance in `artifacts/projections/projection_manifest.json`. A/B/C/C_lite are frozen and reproduce the Wave-1 outputs exactly (SHA-256 regression test). No final representation is selected before NB04. Whether D helps embedding models is untested.

**Measured corrections to earlier claims.** Arabic absence is scoped to the eight inspected tables. A rounded mean nearest-neighbour similarity is no longer used to claim every record is duplicated. **Superseded by the final checks below:** the earlier replacement (a minimum TF-IDF cosine of 1.000) was still a similarity argument, not proof of identical text; the listing claim now rests on exact SHA-256 / string equality. Mojibake also appears in two importer company descriptions (CMP-000105/106). Commercial comparisons (stock, MOQ, status, price) use `Decimal`; projections gain `has_positive_stock` and `text_D` (additive).

**Reproducibility.** Projections generated in two separate processes (`PYTHONHASHSEED` 11 / 22): identical file inventory and SHA-256 for the three projections and the manifest, and equal to the shipped files.

**Downstream compatibility.** 13/13 smoke checks pass (fingerprints bound to the unchanged release fingerprint; label/query files unchanged by hash; Wave-1 columns all present; frozen configs reproduce stored top-10 for 20 dev queries x 6 configs = 120/120). Stale results: **none**; the shipped projection files changed only by added columns, which no NB02/NB03 input reads from disk.

## NB01 final checks (encoding repair and exact-equality verification)
Scope: Notebook 01 and its helpers only. Canonical data, qrels, splits, frozen lexical configurations and NB02/NB03 outputs were **not** modified or re-run. No model downloaded; nothing committed or pushed.

**1. Mojibake (3 cells inspected).** `markets.name` (code 792) and `companies.description` of CMP-000105 / CMP-000106 contain `TÃ¼rkiye` = UTF-8 bytes `C3 BC` read as Latin-1. The intended text `Türkiye` is the only valid UTF-8 reading, the round trip is exact, and no marker remains, so `projections.repair_mojibake` (deterministic, reversible, strict; anything not satisfying all three conditions is left untouched) is applied **inside the search projections only**. Every repair is recorded with raw and repaired value in `projection_manifest.json` → `encoding_repairs`. Only the market name reaches a projection: for the two companies `market_name`, `spec` and `text_C` change. The two company descriptions contribute nothing to any projection (their templated sentence is stripped). The defect remains an **upstream issue**; canonical records are untouched.
*Effect on frozen outputs:* `text_A`, `text_B`, `text_C_lite`, `text_D` and all product/listing columns are character-identical (SHA-256 regression test: undoing the recorded repair reproduces the Wave-1 digest bit for bit). `text_C` of the two companies changes (raw tokens `1`, `4rkiye` become `rkiye`, because NFKC maps the stray `¼` to `1⁄4`). None of the six frozen configurations uses `text_C`. Exhaustive comparison (`tools/verify_encoding_repair_frozen.py`, 110 dev queries x 6 frozen configurations x A/B/C/C_lite = 2,640 runs, ranked lists and scores): **0 differences in the frozen representations**; 12 runs differ only for non-frozen `C` on the company grain (bm25, char_tfidf, exact_then_char_tfidf), all with an identical top-10, so no stored NB03 top-10 or @5/@10 metric moves. Note (pre-existing, not changed): the tokenizer keeps only `[0-9a-z]`, so `Türkiye` tokenizes to `t`, `rkiye`; accent-folding is not part of the frozen normalizations.

**2. Identical listing texts: verified by exact equality, not cosine.** SHA-256 of each representation text (cross-checked against plain string equality) over the 888 catalog-visible listings: every listing has a byte-identical twin (0 without) under A, B, C, C_lite and D; each of the 279 products has exactly one text across all of its listings; distinct texts = 208 (A) and 279 (B, C, C_lite, D). Under B, C, C_lite and D no text spans two products. Under A, 48 texts span several products (380 listings). Those figures agree with the earlier ones, but the earlier *evidence* was wrong: the claim "minimum cosine 1.000 means every listing has an identical-text neighbour" and the `nn_identical_text_%` column (cosine >= 0.9999) are similarity-based. The column is renamed `nn_cos_ge_0.9999_%` (diagnostic only) and `exact_twin_%` / `exact_text_evidence` (hash-based) now carry the claim. Notebook §13 and finding 3 were rewritten accordingly. TF-IDF cosine remains only a descriptive diagnostic.

**3. Official validator.** Still **FAILED / unresolved upstream** (causes unchanged, see the hardening addendum). This is documented, not a blocker for continuing research on the independently verified dataset (consumer-side checks 70/70), but **official release validation is not claimed.**

**Verification.** NB01 re-executed: 31/31 code cells, 0 errors; 17/17 downstream-compatibility checks (previously 13/13) and 8/8 acceptance criteria as designed (official validator reported as FAILED). pytest: **128 passed** (6 new tests in `tests/test_encoding_repair_and_exact_text.py`; the Wave-1 digest test now documents the sanctioned repair). Files re-written because projections changed: `artifacts/projections/*` (company projection, manifest), `artifacts/release/*` (timestamps/fingerprint host data), `reports/01_data_quality_report.json`, `reports/figures/nb01_vocab.png`, `notebooks/01_*.ipynb`. NB02/NB03 inputs: unchanged (they read only the evaluation files, hashes verified, and the projection manifest, whose hashes are self-consistent).

## NB01 housekeeping and final acceptance
**Status: NB01 conditionally accepted for continued research.** The official validator failure remains an unresolved upstream issue; official release validation is **not** claimed. Independent consumer-side verification (70/70) substitutes for it, as stated above.

**Data path.** `resolve_data_root` order: `GLOBIQ_DATA_ROOT` > `data_repo_relative_path` > `data_repo_fallback_relative_paths` (all relative to the workspace; `config/research_config.json` gained the fallback `../MarketPlace_searchEngine/Data_Project_graduation`). A wrong `GLOBIQ_DATA_ROOT` fails loudly with the tried paths. Verified: full test suite passes with the variable unset (fallback) and fails as designed with a wrong value.

**Line endings.** `.gitattributes` pins LF for `artifacts/{evaluation,projections,lexical,release}/**` only. Cause of the earlier hash mismatch: the Windows checkout (`core.autocrlf=true`) rewrote those files as CRLF after a rebase; LF was restored in those four directories (content unchanged; no other file renormalized). Verified: 0 CR bytes in them, the four evaluation files match `evaluation_manifest.json` (SHA-256), and the three projection files match `projection_manifest.json`.

**Which projection digests changed after the encoding repair, and why frozen results remain valid.**
| Item | Before | After | Note |
|---|---|---|---|
| `product_projection.jsonl` SHA-256 | `774c3d27ea28…` | `774c3d27ea28…` | unchanged |
| `listing_projection.jsonl` SHA-256 | `449097d65561…` | `449097d65561…` | unchanged |
| `company_projection.jsonl` SHA-256 | `a59723455a61…` | `627e80cdf98b…` | changed: 2 of 500 rows (CMP-000105, CMP-000106), fields `market_name`, `spec`, `text_C` only |
| company legacy digest (text A/B/C/C_lite + commercial fields) | `b1da54fb80dec61e…` | `62d8f726cb2316a3…` | differs only through `text_C` of those 2 rows; reproduces `b1da54fb…` exactly after undoing the recorded repair (regression test) |
| `projection_manifest.json` | — | adds `encoding_repairs` and the new company hash | |
`text_A`, `text_B`, `text_C_lite` and `text_D` are identical in all 500 company rows; product and listing projections are row-for-row identical. The six frozen benchmark configurations use only `B` or `C_lite` and therefore read none of the changed text. An exhaustive old-vs-new comparison (110 dev queries x 6 frozen configurations x A/B/C/C_lite = 2,640 runs, ranked lists and scores) found **0 differences in the frozen representations**; the 12 differing runs are non-frozen `C` on the company grain with identical top-10. Stored NB03 top-10 lists and @5/@10 metrics are therefore valid. NB02/NB03 were not re-run; their inputs (evaluation hashes, release fingerprint) are unchanged.

**Verification summary.** 128 tests pass (with and without `GLOBIQ_DATA_ROOT`); evaluation and projection hashes verified; NB01 31/31 code cells, 0 errors, 17/17 compatibility checks. Stopped after NB01: no NB04, models, qrel changes, commits or pushes.

## NB02 v2 hardening (English-first) — status: AWAITING OWNER REVIEW
Dataset `2.0.0-draft`, fingerprint `sha256:4ddc77f3…4306f3` (parent v1 `831647…fbe7`, frozen in `artifacts/evaluation/baseline_v1/`). All labels remain `provisional_generated`; no approval exists; the test split is unscored. NB03 was **not** re-run.

| | v1 | v2 |
|---|---|---|
| queries (dev / test) | 159 (110 / 49) | 169 (115 / 54) |
| English-scope queries (dev / test) | 135 | 145 (100 / 45); 24 Arabic/mixed preserved, `eval_scope = deferred_non_english` |
| judgments (dev / test) | 908 (611 / 297) | 1,200 (822 / 378) |
| product judgments, grade 0 / 1 / 2 / 3 | — | 169 / 94 / 74 / 167 |

**239 flagged pairs (36 concepts):** 3 genuinely missing marginal neighbours added (dried_fruit/200899, womens_clothing/430310, ink/960990); 236 explicitly judged irrelevant (45 with a specific rationale: homonyms such as wig "switches", explicit exclusions such as "not sewing thread" / "other than for bedroom use", tape vs glue; 191 share only a generic word). 0 unreviewed pooled pairs remain. 1 further pair surfaced by a new concept (coffee_unroasted/malt). **Existing judgments corrected (7 rows, 5 concepts):** tuna 051191 → hard negative; poultry 160239 2→1; skincare 330590 2→1; fasteners 731822/731824/731829 3→2; furniture_office 940360 1→hard negative.
**Semantic vs commercial:** judgments carry `semantic_grade`, `judgment_kind`, `eligibility`, violated and unverifiable constraints. "under/below" is now strict (4 existing queries re-keyed, wording unchanged); "at most/at least" inclusive; negation via `exclude_market_code`; unsupported requirements (halal, ISO, reliability, lead time, packaging, sorting) are never verified. Unjudged ≠ explicitly irrelevant (`judgment_kind`).
**English coverage:** 10 queries appended (Q160–Q169): 3 negation, a strict/inclusive price-boundary pair placed on an actual listing price (differs on LST-000220), 2 listing-grain typos, 2 usage-intent paraphrases (one a hard-negative probe), 1 listing paraphrase. OOV analysis rescoped to English queries against their own grain's vocabulary.
**Splits:** cluster audit (families sharing relevant products). 4 existing queries changed split (Q011, Q137 dev→test; Q131, Q140 test→dev); versioned in the manifest. 0 clusters span both splits; 0 dev/test pairs share a relevant product; English test share 31 %.
**Metric policy:** relevance threshold ≥ 2; `query_kind` (relevant / marginal_only / no_relevant); nDCG undefined without a relevant item; `judged_distractor@k` for no-relevant queries.
**Verification:** NB02 executed in a fresh kernel (25/25 code cells, 0 errors); independent audit against canonical data 10/10; validation 31/31; two independent processes (`PYTHONHASHSEED` 11 / 22) rebuild the 5 core files with SHA-256 identical to the shipped files; data repository unchanged; `pytest`: **161 passed** (`reports/test_results.txt`).
**NB03 impact: STALE** (`artifacts/evaluation/nb03_compatibility.json`): its frozen config binds to the v1 fingerprint and its first cell hash-checks the evaluation files. Mutually exclusive categories over the 117 distinct v1-or-v2 dev queries (110 in v1, 115 in v2): moved out 2, moved in 2, new 5, definition changed 3, graded judgments changed 8, only grade-0 rows added 13 (metric-neutral), unchanged 84 — 20 could change a re-run (corrects the earlier "33 + 84", which mixed a union with the v1 count). All 13 files in `artifacts/lexical/` are left untouched and must be treated as v1-only. NB01's downstream-compatibility cell predates v2 and would now flag the same staleness (not re-run).
**Remaining limitations:** exhaustive-review assumption is author-dependent; every product is sold from one market only; no certification/lead-time/packaging fields; quantity increments are outside the constraint subset; 145 English queries support per-type trends only; synthetic template text. **Owner review required** for: concept corrections and pool decisions (`ground_truth_audit_239.csv`, `review_sheet_qrels.csv`), boundary/negation semantics, unverifiable-constraint policy, the 4 split moves, the English-scope deferral and the 10 added queries; then `approval.json` for the new fingerprint.

### NB02 v2 final checks (see `reports/NB02_OWNER_REVIEW.md`)
Counts reconciled (above); 30-of-191 generic exclusions re-read against canonical descriptions: 27 confirmed, 3 borderline (442090 under two furniture concepts, 450490 under wooden articles), none clearly wrong; **held-out contamination found** — Q011 and Q137 (v1 dev, scored/inspected by NB03) now sit in the test split; minimal correction (`held_out_excluded` on those two rows, 52 clean test queries / 43 English) applied in the closure; semantic relevance, eligibility and unsupported constraints verified separate; English-only metric scope was **not enforced** in `benchmark.py` and is now (`english_only=True` default, 0 of the 24 deferred queries in any headline average). (Before closure the fingerprint was `sha256:f8e4af9b…fdbf063`; it changed when `held_out_excluded` was added — see the closure below.) No `approval.json`; NB03 not re-run.

### NB02 v2 closure (fingerprint `sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3`)
Q011 and Q137 flagged `held_out_excluded` (definitions/judgments preserved) → independent held-out = 52 queries, 43 English; three borderline grades kept at 0 with an optional grade-1 sensitivity variant; English dev 100 = 81 metric-eligible + 12 no-match + 7 ambiguous (every metric denominator 81); Q164 keeps semantic grade 2 / effective grade 0, and `benchmark` gains `grade_mode` ∈ {commercial, semantic}; NB03 still STALE; held-out queries cannot tune or select; no `approval.json`. NB02 re-run from a fresh kernel (31/31 code cells, 0 errors), two independent builds SHA-256-identical, 161 tests pass.

## NB03 final English-first lexical benchmark (supersedes the Wave-1 NB03 figures above)
Run on the owner-approved dataset `sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3` (`approval.json`, written after the owner's explicit in-session approval), latest NB01 projections (company sha256 `627e80cd…`), release fingerprint `sha256:5221fdd6…`. **Development split only; English only (100 dev queries; 81 metric-eligible, 12 no-match and 7 ambiguous scored separately); Q011 / Q137 and the 24 Arabic/mixed queries excluded; no held-out query scored.** Same Wave-1 grid (312 configurations, representations B / C_lite), Representation D compared outside the grid. Wave-1 results are preserved in `artifacts/lexical/baseline_v1_provisional/`.
| Method (tuned, dev nDCG@10) | commercial (filters on) | semantic (filters off) | commercial grades, no filters |
|---|---|---|---|
| overlap | 0.773 | 0.689 | 0.690 |
| word TF-IDF | 0.763 | 0.671 | 0.670 |
| BM25 (C_lite, N2, spell, k1 0.9, b 0.3) | 0.796 | 0.725 | 0.709 |
| char n-gram (B, 2-4) | 0.789 | 0.700 | 0.671 |
| **exact-first + BM25** | **0.848** | **0.776** | 0.761 |
Only bm25 > word TF-IDF (+0.033 [0.005, 0.072]) and exact-first > bm25 (+0.051 [0.019, 0.090]) have intervals excluding 0. D vs each method's selected representation: overlap −0.015, word TF-IDF +0.033, BM25 +0.009, char +0.009 — no interval excludes 0. **Versus Wave 1:** the headline rose from 0.672 to 0.796 for BM25 almost entirely because the 14 Arabic queries (score 0 by construction) left the average (S2 0.795); label changes add +0.012 and the changed query set −0.012 (S3 → S4). Best base method changed from char n-gram to BM25 (composite 0.720 → 0.848; same-config v1 composite on v2 data 0.828). Frozen configs: `artifacts/lexical/frozen_lexical_config.json` (sha256 `18bb9e2e…`); run record `nb03_run_record.json`. Tests: 169 passed.
