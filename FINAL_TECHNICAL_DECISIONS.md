# Globiq search research decisions, NB05–NB08

**Status — development evidence, partial implementation.** Keep the existing lexical and multilingual candidates available. Defer a final hybrid choice and any held-out run.

## Decisions

1. Keep the canonical SM06B release and the NB02 dev cohort unchanged. The consumer verification passed 70 checks. The historical NB01 upstream validator failure remains separate. The local checkout has inconsistent file permissions. The distribution ZIP supplies a verified, isolated fixture for regression tests.
2. Use explicit identifiers before semantic matching. Preserve leading zeros. Clarify dropped-zero identifiers. Require a user-selected result type where the same wording can mean either a product or a listing. The identical inputs “olive oil” and “frozen tuna” have different grains in NB02.
3. Retain exact-first BM25 and multilingual E5 Small/C_lite as comparison references. The NB06 replay uses only the cached first ten results per method, the original raw text and the annotated grain. Replaying a cached ranking for a different parsed query, grain or candidate mask would be invalid.
4. Consider exact routing and rank fusion for the next live comparison. English semantic nDCG@10 rose from 0.79589 for multilingual E5 Small to 0.84392 for the route variant. The paired 95% family bootstrap interval for the difference was −0.00025 to +0.09932. Weighted fusion with lexical weight 0.25 scored 0.83248, with a pointwise interval of +0.01121 to +0.06677 versus Small. These are exploratory comparisons on the selection data. The first ten positions permit verification of precision, recall and nDCG at 5 and 10. Reciprocal rank is truncated at 10 in this replay.
5. Keep the decision policy provisional. The raw parser has limited ambiguity coverage. Unsupported requirements produce a separate state. Cosine and RRF scores are ranking signals only. The threshold sweep is limited to candidates with no lexical evidence. Do not turn these scores into match percentages.
6. Apply listing eligibility independently of semantic grades. The corrected plan counts Category A pairs before checking commercial status. An initial implementation filtered to active listings too early and counted 1,282 pairs. The corrected check includes unavailable listings for diagnosis and excludes them from purchases. Per-RFQ structural and eligible counts must agree with the corrected commercial quality report. Allocation is never a relevance label.
7. Keep exact vector search as the first live candidate. The visible catalog has 1,667 records, including 888 listings with 279 unique C_lite inputs. Preserve every listing and its independent commercial state. The snapshot uses content-addressed JSON for research and atomic pointer replacement. The vector storage and incremental-reuse paths use test encoders in tests. The real experiment persists metadata in a temporary directory and exports the ID map. Synthetic vector throughput excludes model, filtering, serialization and network work. No service-level target has been approved. SQLite FTS5, PostgreSQL, pgvector and FAISS remain untested.
8. Backend retains authority over permissions, marketplace data, updates and hydration. The current browse-only platform scope and synthetic fixture schema still require review before SM06B integration. No Backend or Frontend change is part of this research.

## Reproduction

Run from the standalone research repository with Python 3.14.6 and requirements-wave2.txt. The sibling data checkout is the default. GLOBIQ_DATA_ROOT can point at another verified checkout. The full data checkout including trade.sqlite and the corrected plan is needed for NB07.

~~~powershell
$py = "../.research-env/Scripts/python.exe"
& $py tools/run_research.py tests --handoff
& $py tools/run_research.py
~~~

The runner also accepts individual numbers 5 through 8. It writes the new notebooks, reports and wave2 v1 artifacts. Repeating a run replaces those outputs. Use the runner for controlled thread counts and a fresh kernel. Each manifest captures the code hashes, input identity, environment and generated artifact digests. The notebook guard blocks the known held-out filenames. It is a workflow safeguard, not a security sandbox.

## Remaining gates

- Review parser labels for spans, ambiguous language, quantity versus packaging, preferences, multiple geographic roles, and unsupported conditions. Current entity scoring projects onto NB02 structured keys. New labels have no independent owner review. The cross-heading ambiguity heuristic was adjusted after seeing dev errors.
- Supply the pinned local encoder cache and matching NB04 dependencies for a separately controlled offline replay. Check repository, revision, weights digest, pooling, prefix, dimensions, and the approved identical dev inputs against the NB04 run record. No new model was downloaded. Verify deterministic outputs before trusting live inference.
- Wire the verified encoder to snapshot publication and the dense ranker callback. Recompute rankings after the actual eligibility mask. Compare raw and annotated requests separately using identical relevance policy. Record model cold start, corpus and query encoding, index refresh, concurrent end-to-end latency and uncertainty. The existing lexical pipeline is the only live raw-query path measured here.
- Add reviewed negative and ambiguous cases only under a separately authorized dataset version. The Arabic sample is small and lacks no-match coverage. There are no mixed dev queries. Existing Arabic results must remain diagnostic.
- Before a separate held-out run, freeze and hash the parser, model, approved dataset identity, index, commercial rules, routing and thresholds. Obtain explicit owner authorization, isolate the evaluator from tuning, exclude Q011 and Q137, and report eligible denominators and failures without further selection on the test results. Do not remove the development guard to run model selection.
