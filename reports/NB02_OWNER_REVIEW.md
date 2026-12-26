# NB02 v2 — owner-review summary (closed; awaiting your explicit approval of the fingerprint)
Dataset `2.0.0-draft` · fingerprint **`sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3`** (parent v1 `sha256:831647439977f2fe545b43d536c3fcd92eb9d1347f352ff72cb477642794fbe7`) · all judgments `provisional_generated` · **no `approval.json` exists; the owner creates it.**
Machine-readable: `artifacts/evaluation/final_review_summary.json` · sample: `artifacts/evaluation/final_review_sample30.csv` · reproduce: `python -X utf8 tools/nb02_final_checks.py`.

## 1. NB03 impact counts, reconciled
The earlier "33 changed + 84 unchanged" described the **union** of v1-dev (110) and v2-dev (115) queries (117 ids; 108 are in both), not the 110 v1 dev queries, and "changed" mixed unlike things. Mutually exclusive categories (each query counted once; precedence A→G):

| Category | Queries | Ids |
|---|---|---|
| A moved dev → test | 2 | Q011, Q137 |
| B moved test → dev | 2 | Q131, Q140 |
| C new in dev | 5 | Q161, Q162, Q165, Q168, Q169 |
| D definition changed (strict "under" re-keyed) | 3 | Q106, Q108, Q121 |
| E graded judgments changed | 8 | Q028, Q050, Q064, Q072, Q086, Q097, Q122, Q130 |
| F only explicit grade-0 rows added (metric-neutral) | 13 | — |
| G unchanged | 84 | — |
| **Total (union)** | **117** | |

Over the 110 v1 dev queries: A 2 + D 3 + E 8 + F 13 + G 84 = **110**. Over the 115 v2 dev queries: B 2 + C 5 + D 3 + E 8 + F 13 + G 84 = **115**. NB03 metrics could differ on a re-run for **20** queries (A–E); 97 are metric-neutral or unchanged. NB03 as a whole stays **STALE** (its frozen config and hash assertion bind to the v1 fingerprint). `nb03_compatibility.json` and NB02 §13 now carry these categories.

## 2. Sample of 30 of the 191 generic-word exclusions
Deterministic: largest-remainder allocation across the 19 concepts (min 1 each), then SHA-256(concept|product) order. Each canonical `reference_description` was read against the concept label (the projection text equals the canonical text for all 279 products).
**27 confirmed irrelevant; 3 questionable (borderline, none clearly wrong):**
* `furniture_bedroom / 442090` and `furniture_office / 442090` — "wooden articles of furniture not falling in chapter 94" (marquetry, caskets): furniture-like wooden articles; grade 1 is arguable.
* `wood_articles / 450490` — agglomerated cork articles: not wood, but the nearest plant-material neighbour; grade 1 is arguable.
Suggested owner action: decide these three (the same product 442090 appears under both furniture concepts); nothing else in the sample needs change. A sample of 30/191 bounds but does not eliminate error in the other 161.

## 3. Held-out contamination — found, and **corrected (closure action 1)**
* **Q011** (`LST-000159`) was averaged in NB03's tuning selection; **Q137** (`wood`) was scored and inspected in its dev error analysis. Both sat in v1 dev and now sit in test. Q131 / Q140 (test → dev) were never scored: clean.
* **Applied:** `held_out_excluded = true` on Q011 and Q137 (`held_out_exclusion_reason` recorded). Their text, constraints, judgments and `split = test` label are **unchanged** (verified against the frozen v1 baseline). They are dropped from every independent test metric (`benchmark.eligible / summarize / no_match_report`), skipped by `score_held_out`, and refused by `tune_on_dev`.
* **Independent held-out set: 52 queries, of which 43 English** (45 English test − 2). Labels-only reconciliation of those 43 English test queries: 39 metric-eligible, 3 no-match and 1 ambiguous (reported separately).
* Influence on NB03 tuning stays bounded, not zero (≤ 1/90 = 0.011 per config mean; per-method best-vs-second gaps 0.0000 bm25, 0.0005 word_tfidf, 0.0020 overlap, 0.0244 char_tfidf); NB03 is stale anyway.

## 4. Semantic relevance / eligibility / unsupported constraints are separate — **confirmed**
Three independent fields per judgment: `semantic_grade` (topic), `eligibility` + `violated_constraints` (supported constraints only), `unverifiable_constraints` (free-text requirements). Verified over all 1,200 rows: grade = semantic grade only when eligible/not applicable; all 155 ineligible rows keep a positive semantic grade; violated keys ⊆ supported keys (no unsupported requirement ever appears as a violation); unverifiable flags occur only on positives of queries that declare unsupported requirements; unsupported-only queries are judged on semantics alone (e.g. Q122 "halal certified frozen chicken supplier": 3 positives, none claimed verified); partially supported queries apply only the supported part (Q121 applies `lt_moq`, `lt_unit_price_usd`, `unit`; "reliable supplier" stays unverifiable); independent canonical audit 10/10.

## 5. English-only metrics — **was NOT enforced; fixed**
`benchmark.eligible / summarize / no_match_report` had no scope filter and the per-query frame carried only `language`, so a re-run would have averaged the 24 Arabic/mixed queries (Q002, Q086–Q104, Q127, Q140, Q150, Q156) into every metric and an `arabic` slice. Minimal fix: `evaluate_run` records `eval_scope`; the three functions default to `english_only=True` (`english_only=False` remains for a labelled diagnostic; frames without `eval_scope` fall back to `language == "en"`). Verified on the 115 dev queries with a trivial exact run (no tuning, no test scoring): default eligible rows = 81, **0 deferred**; with the diagnostic switch 95 (14 deferred); no `arabic` slice; `coverage_report.json` English 145 + deferred 24 = 169. NB03 was not re-run; note a re-run will no longer produce an Arabic slice by default.

## Closure evidence
**A. English dev 100 → 81 metric-eligible (labels only; mutually exclusive reasons).** 100 English dev queries = **81 metric-eligible** + **12 no-match** + **7 ambiguous/clarification** (+ 0 held-out-excluded, which are all in test; + 0 "results with no relevant item"). The 15 Arabic/mixed dev queries are outside the English scope entirely (115 dev queries in total = 100 English + 15 deferred; the earlier 81 vs 95 figure was a trivial run with and without the scope filter: 14 of the 15 deferred queries would otherwise have been eligible). Eligible by grain: product 56, listing 16, company 9; by type: keyword 21, paraphrase 15, typo 10, structured 10, exact_name 9, exact_code 7, complex 7, negation 2.
**Metric-specific denominators (queries averaged):** Precision@5/@10 = 81; Recall@5/@10 = 81; MRR = 81; nDCG@5/@10 = 81 (every eligible query has ≥ 1 relevant item, so no metric silently drops one). Ceilings: 72 / 77 of the 81 have fewer than 5 / 10 relevant items, so Precision@5/@10 cannot reach 1 for them — compare methods, not absolute values. No-match queries are scored with the false-positive rate and `judged_distractor@k` (n = 12 dev, 3 independent test); ambiguous queries with the clarification report (n = 7 dev, 1 independent test); neither enters the ranking averages.
**B. Borderline grades.** `furniture_bedroom/442090` (Q061, test), `furniture_office/442090` (Q036, Q096, test), `wood_articles/450490` (no query uses this concept today) remain **grade 0** in the baseline. `artifacts/evaluation/sensitivity_grade1_candidates.csv` + `evalset.sensitivity_grade1_qrels` build the optional grade-1 variant (3 rows differ, all in test queries; baseline untouched; use it only if model comparisons are close — grade 1 never changes a binary metric and moves nDCG only on queries that already have a relevant item).
**C. Q164 semantic vs commercial.** `LST-000220` (price 3.9500, limit "below 3.95"): `semantic_grade` **2**, `grade` **0**, `eligibility = ineligible`, violated `lt_unit_price_usd`. Two grade modes in `benchmark.effective_grade`: **commercial** (gain = grade; end-to-end, constraint-aware) and **semantic** (gain = semantic_grade; use for embedding / semantic-search benchmarks; only catalog visibility still applies, inactive listings stay 0). On Q164: 5 relevant items in commercial mode, 10 in semantic mode. `evaluate_run(..., grade_mode=...)` records the mode in every frame.
**D. NB03 still stale; held-out cannot select configurations.** NB03's frozen config binds to `sha256:831647…` ≠ current; `nb03_compatibility.json` = STALE; `tune_on_dev` asserts dev-only and no `held_out_excluded`; `score_held_out` needs `approval.json` for the exact fingerprint (none exists) and skips excluded queries.

## Owner-review material
**Judgment rows to confirm / overturn** (`ground_truth_audit_239.csv`, `review_sheet_qrels.csv`)

| Concept | Product | v1 → v2 | Reason |
|---|---|---|---|
| dried_fruit | 200899 | unjudged → 1 | preserved fruit, not dried |
| womens_clothing | 430310 | unjudged → 1 | furskin apparel, gender unspecified |
| ink | 960990 | unjudged → 1 | drawing chalks/pastels: related media |
| tuna_frozen | 051191 | 1 → 0 (hard negative) | fish by-products unfit for consumption |
| poultry | 160239 | 2 → 1 | prepared poultry is a neighbour |
| skincare | 330590 | 2 → 1 | hair preparations are not skin care |
| fasteners | 731822 / 731824 / 731829 | 3 → 2 | washers/cotters are not screws, bolts or nuts |
| furniture_office | 940360 | 1 → 0 (hard negative) | "other than for office … use" |
Plus the 3 borderline sample items above.

**Split changes (4 existing queries):** Q011 `LST-000159` dev → test; Q137 `wood` dev → test (**both contaminated, see 3**); Q131 `oil` test → dev; Q140 `زيت` (deferred) test → dev. Cause: clusters of families sharing relevant products (plastics / amb_plastic / special_listing_code; amb_oil / oils / petroleum; amb_wood / furniture) may not span both splits. 0 clusters span both splits now; English test share 31 %.

**Boundary examples (Q163 vs Q164, limit 3.95 USD/kg set exactly on an actual listing price):** `LST-000220` has price_per_unit 3.9500 → **Q163 "at most 3.95" (inclusive): eligible, grade 2**; **Q164 "below 3.95" (strict): ineligible, grade 0, violated `lt_unit_price_usd`, semantic grade kept**. The inclusive query has 6 positives, the strict one 5. Negation example: Q162 "vegetable oil not from Bhutan": 5 eligible, 4 ineligible (`exclude_market_code`).

**Final fingerprint:** `sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3`
