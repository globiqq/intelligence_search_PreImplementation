# Handoff context — Globiq Search & Intelligent Retrieval research workspace
Handoff for continuing after NB04. Updated 2026-12-27 for `main` in `globiqq/intelligence_search_PreImplementation`.

## 1. Project in one paragraph
Offline research workspace for the **intelligent search feature of Globiq's Marketplace**, a functional graduation-project demonstration. NB04 benchmarks English and Arabic development retrieval against an English catalog. Mixed-language and Egyptian Arabic examples are qualitative. The canonical synthetic data repository is read-only. This workspace contains no production service or API.

## 2. Environment and paths (Windows 11)
* Workspace: `d:\منهج\year 4\graduation project\intelligence_search_PreImplementation` (Arabic folder name: run Python through **PowerShell**, with `python -X utf8` / `PYTHONUTF8=1`; bash mangles the path encoding for subprocesses).
* **Data repository is NOT at the configured default.** It lives at `d:\منهج\year 4\graduation project\MarketPlace_searchEngine\Data_Project_graduation`. `config/research_config.json` has it as a relative fallback; in PowerShell also set `$env:GLOBIQ_DATA_ROOT` to that path to be safe. Resolution order: `GLOBIQ_DATA_ROOT` → `data_repo_relative_path` → `data_repo_fallback_relative_paths`; a wrong env var fails loudly.
* Standard run env: `$env:GLOBIQ_DATA_ROOT=...; $env:PYTHONUTF8="1"; $env:PYTHONDONTWRITEBYTECODE="1"`.
* Commands: `python tools/build_notebooks.py 01|02|03 --run` (fresh kernel; NB03 ≈ 10 min, run it in the background), `python -m pytest -p no:cacheprovider` (≈ 35 s, **169 pass**), `python -X utf8 tools/nb02_final_checks.py`, `python -m globiq_search.evalset --out <dir>` (independent deterministic rebuild), `python -X utf8 tools/verify_encoding_repair_frozen.py`.
* Gotchas: `core.autocrlf=true` on this machine. `.gitattributes` pins LF for `artifacts/{evaluation,projections,lexical,release}/**` because manifests hash those files byte-for-byte. PowerShell has no heredocs; use the Write tool for long scripts; `cmd /c "..."` hung once in the Bash tool (use PowerShell instead). Never let `__pycache__` get committed (no `.gitignore` exists; it is simply excluded manually).
* Layout: `src/globiq_search/` (helpers, tested), `tools/nbNN_cells.py` (notebook sources; edit these, then rebuild), `notebooks/`, `artifacts/{release,projections,evaluation,lexical}/`, `reports/` (`WAVE01_REPORT.md`, `NB02_OWNER_REVIEW.md`, `test_results.txt`, `01_data_quality_report.json`), `tests/`, `README.md`.

## 3. Status of each notebook
**NB01 (data analysis & search projections) — conditionally accepted.** Consumer-side release verification 70/70; the data repo's *official validator FAILS on this checkout and is an unresolved upstream issue* (CRLF working tree vs LF pins; mixed LF/CRLF pins; git-ignored upstream input absent). Official validation is **never claimed**. Mojibake `TÃ¼rkiye` (3 cells: market 792, companies CMP-000105/106) is repaired **only inside search projections** (`projections.repair_mojibake`, reversible, logged in `projection_manifest.json["encoding_repairs"]`); only company `market_name`, `spec`, `text_C` of those 2 companies change; A/B/C_lite/D text unchanged; frozen configs unaffected (0 differences in 2,640 runs). Identical-listing-text claims rest on exact SHA-256/string equality (not cosine). Representation D = structured semantic text (additive). Projection hashes: product `774c3d27…`, listing `449097d6…`, company `627e80cd…`.

**NB02 (evaluation dataset) — v2, owner-approved.** Dataset `2.0.0-draft`, fingerprint **`sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3`** (parent v1 `831647…`, frozen in `artifacts/evaluation/baseline_v1/`). `artifacts/evaluation/approval.json` exists (written after the owner's explicit in-session approval of this exact fingerprint; any change to a query/judgment voids it). 169 queries (115 dev / 54 test), 1,200 judgments; 145 English-core queries, 24 Arabic/mixed preserved but `eval_scope = deferred_non_english`.
* 239 flagged pool pairs resolved by reading each: 3 added as marginal, 236 explicit irrelevant (45 with specific rationale); 7 existing grades corrected (tuna 051191, poultry 160239, skincare 330590, fasteners 731822/24/29, furniture_office 940360). Source of truth: `query_bank.py`, `pool_review.py`.
* Judgments carry `semantic_grade`, `judgment_kind`, `eligibility`, `violated_constraints`, `unverifiable_constraints`. "under/below" = strict (`lt_*`), "at most/at least" = inclusive, negation via `exclude_market_code`. Unsupported requirements (halal, ISO, reliability, lead time, packaging, sorting) are **never treated as verified**.
* Splits: family + semantic-cluster audit; 4 existing queries moved (Q011, Q137 dev→test; Q131, Q140 test→dev), versioned. **Q011 and Q137 are `held_out_excluded`** (contaminated by Wave-1 NB03; definitions preserved). Independent held-out set = **52 queries, 43 English**.
* Three borderline grades kept at 0 (442090 under furniture_bedroom/furniture_office; 450490 under wood_articles); optional grade-1 sensitivity variant: `evalset.sensitivity_grade1_qrels`, `sensitivity_grade1_candidates.csv`.
* Metric policy (`metrics.py`, `benchmark.py`): relevance threshold ≥ 2; `query_kind` relevant / marginal_only / no_relevant; nDCG undefined without a relevant item; no-match & ambiguous scored separately; **English-only and held-out exclusion are the default** in `eligible/summarize/no_match_report`; **two grade modes** `commercial` (final grade, filters on) and `semantic` (semantic_grade, filters off; use this for embedding comparisons); `tune_on_dev` refuses test and held-out-excluded queries; `score_held_out` needs approval for the exact fingerprint and skips excluded queries.
* English dev 100 = 81 metric-eligible + 12 no-match + 7 ambiguous (every denominator 81). English test (independent) 43 = 39 eligible + 3 no-match + 1 ambiguous.
* Owner review material: `reports/NB02_OWNER_REVIEW.md`, `review_sheet_*.csv`, `ground_truth_audit_239.csv`, `owner_corrections.template.csv`.

**NB03 (lexical benchmark) — re-run on the approved v2 dataset, dev split only.** English only; Q011/Q137 and the 24 deferred queries excluded; **no held-out query scored**. Wave-1 grid unchanged (312 configs; representations B and C_lite); Representation D evaluated outside the grid. Frozen configs: `artifacts/lexical/frozen_lexical_config.json` (sha256 `18bb9e2e…`), run record `nb03_run_record.json`; the Wave-1 NB03 results are kept in `artifacts/lexical/baseline_v1_provisional/`.

| dev nDCG@10 (tuned, n=81) | commercial (filters on) | semantic (filters off) | commercial grades, no filters |
|---|---|---|---|
| overlap | 0.773 | 0.689 | 0.690 |
| word TF-IDF | 0.763 | 0.671 | 0.670 |
| BM25 (C_lite, N2, spell, k1 0.9, b 0.3) | 0.796 | 0.725 | 0.709 |
| char n-gram (B, 2–4) | 0.789 | 0.700 | 0.671 |
| **exact-first + BM25** | **0.848** | **0.776** | 0.761 |

Only BM25 > word TF-IDF (+0.033) and exact-first > BM25 (+0.051) have 95 % family-cluster intervals excluding 0. D vs selected representation: no interval excludes 0. Versus Wave 1 the headline rise (BM25 0.672 → 0.796) is almost entirely the removal of the 14 Arabic queries (score 0 by construction). Failures: negation (0.35, n=2), paraphrases with no shared vocabulary, no-match false positives (8 of 12), ambiguous queries answered without clarification (6 of 7), dropped-zero code `20230` (deliberate exact miss).

**Recommended lexical baselines for NB04:** floor = tuned BM25; primary = exact-first + BM25; typo-aware alternative = char n-gram (B, 2–4); identifier lookup = `exact`. Compare embedding models in **semantic mode** against the semantic column; report commercial results separately.

## 4. Standing rules from the owner (keep following)
* Do not modify canonical data or the data repository; do not change qrels/queries without a fingerprint update; keep every label provisional until the owner approves.
* Do not create `approval.json` or score the held-out split unless the owner explicitly approves (an approval for the current fingerprint is on file; **a held-out run is a separate explicit step** and must use the frozen configs only).
* No arbitrary query-count targets; no Arabic/mixed expansion; no unnecessary tuning or refactoring; minimise tokens/documentation.
* Commits/pushes only when asked; **commits must not include Claude as co-author** (the owner asked for this twice). Never put the owner's email in any external request.
* Report outcomes faithfully (failed checks, skipped steps, stale numbers).

## 5. Known limitations / open items
* Labels are synthetic, author-generated and template-based; the exhaustive-review assumption is the largest unresolved risk. Lexical methods may be favoured on keyword queries (concept maps built from the same descriptions).
* Each product is sold from exactly one market; no certification/lead-time/packaging fields; quantity increments are outside the constraint subset (NB07).
* Small slices (81 eligible English dev queries from 37 families); many comparisons inconclusive.
* NB01's saved downstream-compatibility cell predates NB02 v2/NB03 re-run; `nb03_compatibility.json` (NB02 output) still reads `STALE` as a historical record (it describes the state when NB02 v2 was built). `evaluation_manifest.json` says `owner_approved: false` because it was written before approval; the approval lives in `approval.json`.
* The first commit of this repo was rebased onto a placeholder remote README; history: `c170495` (placeholder) → `ae79370` → `2785d53` (NB01 final) → `1ab877e` (NB02 v2 + NB03 final).

## 6. NB04 complete for owner review

- Executed notebook: [NB04](notebooks/04_embedding_search_benchmark.ipynb). Reports: [English](reports/NB04_EMBEDDING_BENCHMARK_REPORT.md) and [multilingual](reports/NB04_MULTILINGUAL_REPORT.md).
- The original English artifacts are in `artifacts/embeddings/`. The separate multilingual artifacts, ranked candidates and cost measurements are in `artifacts/embeddings_multilingual/`. The approved development split includes 100 English queries (81 metric-eligible), 15 Arabic queries (14 eligible), and zero mixed-language queries.
- MiniLM / B remains the lower-cost English candidate. Multilingual E5 small / C_lite is the leading single-encoder candidate (English 0.7959 and Arabic 0.6591 semantic nDCG@10). Its English delta versus MiniLM / B was +0.0082 with a 95% family-bootstrap interval of -0.0410 to +0.0572. The development results leave material English regression unresolved. Exact-first BM25 remains a useful identifier baseline.
- The multilingual extension uses the pinned model revisions and licenses in the run record. Use a local kernel with the research dependencies, PyTorch, Sentence Transformers and psutil. Set `GLOBIQ_DATA_ROOT` to your local checkout of the canonical data repository. Run `python tools/build_notebooks.py 04 --extension-only` from the workspace to execute the extension in a fresh kernel while preserving the English outputs. Add `--verify` to check the seven deterministic outputs against another fresh-kernel run.
- All 169 regression tests passed. The fresh-kernel replay reproduced seven outputs byte-for-byte. Dataset and earlier English artifact hashes were preserved, and the extension did not open held-out queries or qrels.

## 7. Next work

NB05-NB08 are unstarted. Begin with NB05 using the agreed notebook plan and the NB04 evidence above. Carry forward the frozen lexical baselines and the approved dataset fingerprint. A held-out run remains a separate owner decision.
