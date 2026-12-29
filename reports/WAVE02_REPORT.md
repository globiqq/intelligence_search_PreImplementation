# Globiq Intelligence Search implementation checkpoint

The four research notebooks have development implementations. The main outstanding experiment is live, mask-aware semantic retrieval after interpretation. See [the decision record](../FINAL_TECHNICAL_DECISIONS.md) for the procedure and gates.

| Notebook | Evidence | Limitation |
|---|---|---|
| [NB05](../notebooks/05_query_understanding.ipynb) | 92/100 English target types, 73/100 intent labels and 95/100 exact NB02 constraint maps. All five annotated comparison operators recovered. Four of seven clarification cases detected. | Ninety-five exact maps include empty maps. Of 34 extracted key/value pairs, 29 matched annotations. New parser fields and span boundaries need independent review. |
| [NB06](../notebooks/06_hybrid_search.ipynb) | Cached semantic nDCG@10 for the routing variant was 0.84392 English and 0.65907 Arabic. English weighted fusion at 25% lexical weight scored 0.83248. | Oracle grain. The decision variant at floor zero scored 0.76047 English and only classified two of twelve expected no-match cases as no match. No final model or threshold selected. |
| [NB07](../notebooks/07_commercial_filtering.ipynb) | All 558 RFQs matched the reference per-request candidate and eligible counts. 1,478 structurally eligible pairs, 1,204 compatible, 274 incompatible and 835 allocated compatible pairs. | Aggregate reconciliation does not independently certify each nonallocated pair. No approved new fixture labels. |
| [NB08](../notebooks/08_search_infrastructure.ipynb) | Reloadable metadata and deduplication map for 1,667 records. Five matrix sizes from 1,000 to 100,000 rows, each measured at one and two workers. | Synthetic vectors only. The raw lexical pipeline is live. No fresh model latency, end-to-end multilingual ranking or production throughput claim. |

## Raw query gap

On the same 81 eligible English development queries with commercial grades, the annotated lexical path reached 0.84751 nDCG@10 and the raw lexical path reached 0.69715. Recall@10 fell from 0.89345 to 0.73189. Different result types, interpreted filters, abstentions and text changes all contribute. Both lexical paths scored zero on the 14 eligible Arabic queries. Arabic support needs the dense path. No mixed-language dev queries exist. Errors are classified by the first observed mismatch, without causal attribution.

## Files and execution

- Modules in src/globiq_search include understanding.py, hybrid.py, eligibility.py and snapshot.py.
- tools/research_wave.py contains shared experiments. tools/run_research.py starts fresh kernels, and tests/test_wave2.py covers the new core behavior.
- [Stage artifacts](../artifacts/wave2/) include manifests, summaries, rankings, metrics, commercial reconciliation and performance records. The per-stage reports sit beside this document.
- Environment setup used uv venv --no-project --python 3.14 --no-cache ../.research-env followed by uv pip install --no-cache --python ../.research-env/Scripts/python.exe -r requirements-research.txt psutil==7.2.2 from the research root. Equivalent requirements are in requirements-wave2.txt.
- Ran ../.research-env/Scripts/python.exe tools/run_research.py and ../.research-env/Scripts/python.exe tools/run_research.py tests --handoff. The guarded test run passed 145 tests in 87.16 seconds using the pinned distribution copy of the schemas and synthetic modules.
- The initial default pytest temporary directory was inaccessible. The runner now uses an isolated temporary directory. Direct checkout tests encountered a protected company-stage manifest, and a separate execution context denied the marketplace pointer. No source permissions were changed. The verified handoff copy addressed regression fixture access. Notebook consumer checks ran on the checkout.
- The guarded suite excludes test_artifacts, test_benchmark, test_evalset, test_nb02_v2 and test_nb03_final_run because these modules include full-dataset dependencies or split fixtures. The result cannot be compared to the older 169-test total. No held-out scoring, model download, deployment, commit or push was performed.
