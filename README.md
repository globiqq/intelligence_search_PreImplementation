# Globiq — Search & Intelligent Retrieval research workspace

Status: **NB01-NB04 are available.** NB01 is conditionally accepted, NB02 has an approved v2 fingerprint, NB03 freezes English lexical baselines, and NB04 contains English and multilingual development results. NB05-NB08 are unstarted. See [the handoff](HANDOFF_CONTEXT.md) to continue.

Generated judgments are approved for the recorded dataset fingerprint. Held-out scoring is a separate owner decision. The canonical data repository is separate and read-only.

## Layout
```text
search-research/
  README.md  requirements-research.txt  pytest.ini
  config/research_config.json      # data path (relative), documented release id, seed, K values
  src/globiq_search/               # reusable, tested helpers (release check, projections, text normalization, lexical rankers, metrics, evaluation set, benchmark)
  tests/                           # automated tests (pytest)
  tools/                           # notebook sources (nbNN_cells.py) + build_notebooks.py
  notebooks/                       # 01-04 (.ipynb, executed, outputs saved)
  artifacts/                        # release, projections, evaluation, lexical and embedding outputs
  reports/                         # WAVE01_REPORT.md, quality report, figures/
```

## Locating the data repository
Resolution order (`globiq_search.config.resolve_data_root`, first hit wins): (1) environment variable `GLOBIQ_DATA_ROOT`; (2) `data_repo_relative_path` in `config/research_config.json`; (3) each entry of the optional `data_repo_fallback_relative_paths`. Configured paths are relative to this workspace; no machine-specific path is stored. If `GLOBIQ_DATA_ROOT` is set but wrong, resolution fails with the list of tried paths (it never silently falls back). Checkouts elsewhere: `$env:GLOBIQ_DATA_ROOT = "<path to Data_Project_graduation>"`.

## NB01 acceptance status (final)
**Conditionally accepted for continued research on the independently verified dataset.** Consumer-side release verification passes (70/70 checks; normalised-content integrity 11/11), joins have 0 orphans / 0 row multiplication, the source repository is unchanged (SHA-256 before/after), projections regenerate byte-identically, and 128 tests pass.
**Not claimed: official release validation.** The data repository's own validator FAILS on this checkout and is an **unresolved upstream issue** (CRLF working tree vs LF pins; mixed LF/CRLF pins; git-ignored upstream input `data/processed/analytics/trade_intelligence_release.json` absent). Other upstream limitations: `TÃ¼rkiye` mojibake (3 cells, repaired only inside the search projections, canonical data untouched), duplicated `Synthetic Synthetic`, 233 generic product names, `maximum_order_quantity` always null, no Germany/US/France markets, synthetic template-generated text. Details: `reports/WAVE01_REPORT.md`.

## Line endings
`.gitattributes` pins LF (`text eol=lf`) for `artifacts/{evaluation,projections,lexical,release}/**` only, because manifests hash these files byte-for-byte; a CRLF checkout (`core.autocrlf=true`) would break those hashes. Other files are not renormalized.

## Reproduce (PowerShell, from this folder)
```powershell
python -m pip install -r requirements-research.txt          # pinned versions (Python 3.12+; executed on 3.14.6)
# optional: point to another checkout of the data repository
# $env:GLOBIQ_DATA_ROOT = "D:\path\to\Data_Project_graduation"
python -m pytest                                            # automated tests
python tools/build_notebooks.py 01 --run                    # executes in a fresh kernel and saves outputs
python tools/build_notebooks.py 02 --run
python tools/build_notebooks.py 03 --run                    # ~8 min (312-configuration grid on dev); re-run on the approved dataset v2; development split only
```
Notebooks must run in order (02 reads 01's artifacts, 03 reads 02's). Set `PYTHONDONTWRITEBYTECODE=1` to avoid `__pycache__` folders.

## Evaluation dataset v2 (NB02)
`artifacts/evaluation/` holds dataset `2.0.0-draft` (English-first; Arabic/mixed queries preserved but `eval_scope = deferred_non_english`); the frozen Wave-1 dataset is in `artifacts/evaluation/baseline_v1/`. Independent rebuild: `python -m globiq_search.evalset --out <dir>` (SHA-256-identical to the shipped files). Q011 / Q137 are `held_out_excluded` (never tune or score on them); metrics are English-only by default and `benchmark.effective_grade` offers `commercial` and `semantic` grade modes. Owner summary: `reports/NB02_OWNER_REVIEW.md`; approval for the recorded fingerprint is in `artifacts/evaluation/approval.json`. Owner review inputs: `review_sheet_queries.csv`, `review_sheet_qrels.csv`, `ground_truth_audit_239.csv`, `owner_corrections.template.csv`; compatibility with NB03: `nb03_compatibility.json` (STALE).

## Owner approval gate
`artifacts/evaluation/approval.template.json` is a template. After reviewing `review_sheet_queries.csv` / `review_sheet_qrels.csv`, copy it to `approval.json`, set `approved: true`, `approved_by`, and keep the `dataset_fingerprint`. Any later change to a query or judgment changes the fingerprint and voids the approval. Held-out scoring also requires a separate explicit owner decision and must use frozen configurations.

## NB04 results

Read the [English report](reports/NB04_EMBEDDING_BENCHMARK_REPORT.md) and [multilingual report](reports/NB04_MULTILINGUAL_REPORT.md). To rerun the multilingual section in a fresh kernel, install PyTorch, Sentence Transformers and psutil in the research environment and run `python tools/build_notebooks.py 04 --extension-only`. The run record lists the pinned model revisions, licenses and package versions.

## Known environment note
The data repository's own `python -m src.synthetic.marketplace_release validate` **fails** on this Windows checkout (CRLF working tree + git-ignored upstream inputs absent); this is an unresolved upstream issue and official validation is not claimed. `globiq_search.release.verify_release` performs the equivalent consumer-side checks (pointer, manifest, per-artifact SHA-256/size after CRLF→LF folding, JSON Schemas, counts). Details: Notebook 01 §1 and `reports/WAVE01_REPORT.md`.
