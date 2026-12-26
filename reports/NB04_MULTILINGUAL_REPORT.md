# NB04 multilingual search extension

## Owner-review decision

**Multilingual candidate for owner review: Multilingual E5 small / C_lite.**
It ranked first on Arabic (0.6591 nDCG@10) and scored 0.7959 on English, ahead of the original MiniLM / B point estimate of 0.7877. The paired English difference was +0.0082, with a 95% interval of -0.0410 to +0.0572. The English result is encouraging, but the interval still allows a loss of about 0.041 nDCG@10. A material-loss margin was not specified. This development experiment does not establish that a single encoder can replace MiniLM within a tighter margin.

**English candidate for owner review: MiniLM / B.**
It remains the lower-cost English candidate. Multilingual E5 base / C_lite had the highest observed English score (0.8020), with a difference of +0.0143 versus MiniLM / B and a 95% interval of -0.0330 to +0.0618. Base gained only 0.0061 over multilingual small / C_lite in English (95% interval -0.0235 to +0.0361), while scoring 0.0796 lower in Arabic (95% interval -0.1619 to +0.0007). No paired interval here establishes a clear base-over-small advantage.

Small / C_lite encoded the three corpora in 24.9 seconds, compared with 9.2 seconds for MiniLM / B and 78.7 seconds for base / C_lite. Median warm English query encoding was 14.65 ms, 8.03 ms and 34.61 ms respectively. Small and MiniLM each require 2.44 MiB of vectors per representation on this catalog, while base needs 4.88 MiB. The higher Arabic point estimate and lower cost support small as the first single-encoder candidate to review. Exact-first BM25 retains demonstrated value for identifiers such as HS 030342 and CMP-000249.

Exact-first BM25 scored **0.7762** in English. All four frozen lexical baselines scored zero on Arabic. The English and Arabic averages describe different query cohorts.

## Scope and method

The approved development set contributed 115 queries and 822 judgments. English contributed 100 queries with 81 eligible for ranking averages. Arabic contributed 15 queries with 14 eligible. The approved development split contains zero mixed-language queries, so no quantitative mixed-language result is available. English ranking queries comprise 56 products, 16 listings and nine companies. Arabic ranking queries comprise 13 products and one company. There were no Arabic listing ranking queries.

The four encoders ran locally on CPU against the original English catalog, using B (name and description), C_lite (B plus compact specifications) and D (structured labeled text). MiniLM uses plain inputs, and the E5 models apply their query and passage prefixes. Every model uses its pinned mean pooling and normalized float32 vectors. Retrieval is exact cosine search over the target grain, with entity-ID order resolving ties. The four lexical configurations are NB03's frozen baselines. Scoring uses semantic grades and disables commercial filters. Precision and recall use grade 2 as the relevance threshold. MRR is truncated at rank 10. Rankings were collected to rank 100 for the benchmark and exported to rank 10 for inspection.

| Model | Revision | License |
| --- | --- | --- |
| English E5 small | `ffb93f3bd4047442299a41ebb6fa998a38507c52` | [mit](https://huggingface.co/intfloat/e5-small-v2/blob/ffb93f3bd4047442299a41ebb6fa998a38507c52/README.md) |
| MiniLM | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | [apache-2.0](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) |
| Multilingual E5 base | `d128750597153bb5987e10b1c3493a34e5a4502a` | [mit](https://huggingface.co/intfloat/multilingual-e5-base/blob/d128750597153bb5987e10b1c3493a34e5a4502a/README.md) |
| Multilingual E5 small | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | [mit](https://huggingface.co/intfloat/multilingual-e5-small/blob/614241f622f53c4eeff9890bdc4f31cfecc418b3/README.md) |

## English ranking quality

| Configuration | n | nDCG@5 | nDCG@10 | R@5 | R@10 | P@5 | P@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual E5 base / C_lite | 81 | 0.7990 | 0.8020 | 0.7904 | 0.8475 | 0.3753 | 0.2296 | 0.8344 |
| Multilingual E5 base / B | 81 | 0.7843 | 0.7980 | 0.7750 | 0.8549 | 0.3605 | 0.2309 | 0.8260 |
| Multilingual E5 small / C_lite | 81 | 0.7894 | 0.7959 | 0.7910 | 0.8499 | 0.3679 | 0.2272 | 0.8313 |
| MiniLM / B | 81 | 0.7750 | 0.7877 | 0.7682 | 0.8467 | 0.3580 | 0.2247 | 0.8017 |
| Multilingual E5 base / D | 81 | 0.7759 | 0.7797 | 0.7690 | 0.8252 | 0.3432 | 0.2074 | 0.8056 |
| Exact-first BM25 | 81 | 0.7613 | 0.7762 | 0.7556 | 0.8257 | 0.3358 | 0.2086 | 0.7977 |
| Multilingual E5 small / B | 81 | 0.7774 | 0.7756 | 0.7858 | 0.8265 | 0.3679 | 0.2136 | 0.8035 |
| Multilingual E5 small / D | 81 | 0.7721 | 0.7700 | 0.7752 | 0.8108 | 0.3506 | 0.2074 | 0.7940 |
| English E5 small / B | 81 | 0.7581 | 0.7688 | 0.7507 | 0.8221 | 0.3531 | 0.2222 | 0.7793 |
| English E5 small / C_lite | 81 | 0.7577 | 0.7651 | 0.7772 | 0.8425 | 0.3630 | 0.2247 | 0.7603 |
| MiniLM / D | 81 | 0.7466 | 0.7615 | 0.7527 | 0.8212 | 0.3358 | 0.2086 | 0.7637 |
| MiniLM / C_lite | 81 | 0.7569 | 0.7572 | 0.7669 | 0.8181 | 0.3556 | 0.2111 | 0.7630 |
| English E5 small / D | 81 | 0.7431 | 0.7465 | 0.7579 | 0.8021 | 0.3383 | 0.2037 | 0.7614 |
| BM25 | 81 | 0.7101 | 0.7249 | 0.7021 | 0.7722 | 0.3185 | 0.2000 | 0.7545 |
| Character TF-IDF | 81 | 0.6732 | 0.6998 | 0.6933 | 0.7778 | 0.2889 | 0.1864 | 0.7315 |
| Exact lookup | 81 | 0.1748 | 0.1746 | 0.1852 | 0.1852 | 0.0543 | 0.0272 | 0.1852 |

## Arabic ranking quality

| Configuration | n | nDCG@5 | nDCG@10 | R@5 | R@10 | P@5 | P@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual E5 small / C_lite | 14 | 0.6253 | 0.6591 | 0.6480 | 0.7619 | 0.2714 | 0.1714 | 0.6709 |
| Multilingual E5 base / D | 14 | 0.5582 | 0.6357 | 0.5510 | 0.7619 | 0.1857 | 0.1500 | 0.6025 |
| Multilingual E5 small / D | 14 | 0.6037 | 0.6187 | 0.6701 | 0.7143 | 0.2286 | 0.1357 | 0.6262 |
| Multilingual E5 base / C_lite | 14 | 0.5732 | 0.5795 | 0.5867 | 0.6207 | 0.2286 | 0.1357 | 0.6071 |
| Multilingual E5 base / B | 14 | 0.5234 | 0.5497 | 0.5663 | 0.6224 | 0.2000 | 0.1357 | 0.5595 |
| Multilingual E5 small / B | 14 | 0.5160 | 0.5319 | 0.5901 | 0.6463 | 0.2286 | 0.1429 | 0.5446 |
| English E5 small / B | 14 | 0.0121 | 0.0349 | 0.0102 | 0.0918 | 0.0143 | 0.0214 | 0.0327 |
| English E5 small / D | 14 | 0.0104 | 0.0267 | 0.0102 | 0.0816 | 0.0143 | 0.0143 | 0.0258 |
| MiniLM / D | 14 | 0.0225 | 0.0176 | 0.0204 | 0.0204 | 0.0286 | 0.0143 | 0.0238 |
| MiniLM / B | 14 | 0.0153 | 0.0174 | 0.0102 | 0.0204 | 0.0143 | 0.0143 | 0.0357 |
| MiniLM / C_lite | 14 | 0.0121 | 0.0095 | 0.0102 | 0.0102 | 0.0143 | 0.0071 | 0.0238 |
| English E5 small / C_lite | 14 | 0.0000 | 0.0063 | 0.0000 | 0.0102 | 0.0000 | 0.0071 | 0.0102 |
| Exact lookup | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| BM25 | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Exact-first BM25 | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Character TF-IDF | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Paired comparisons

The estimates below are first configuration minus comparator in semantic nDCG@10. Intervals are pointwise 95% intervals from 4,000 paired resamples of complete query families. English uses 81 queries in 37 families. Arabic uses 14 queries in 12 families. The small and product-heavy Arabic sample limits generalization to other terms, suppliers and listings. The full CSV contains every tested pair per language.

### English against the original dense candidate

| Multilingual configuration | English comparator | Difference | 95% interval |
| --- | --- | --- | --- |
| Multilingual E5 base / C_lite | MiniLM / B | +0.0143 | -0.0330 to +0.0618 |
| Multilingual E5 base / B | MiniLM / B | +0.0103 | -0.0429 to +0.0621 |
| Multilingual E5 small / C_lite | MiniLM / B | +0.0082 | -0.0410 to +0.0572 |
| Multilingual E5 base / D | MiniLM / B | -0.0080 | -0.0540 to +0.0479 |
| Multilingual E5 small / B | MiniLM / B | -0.0121 | -0.0513 to +0.0337 |
| Multilingual E5 small / D | MiniLM / B | -0.0177 | -0.0591 to +0.0347 |

### Arabic against the original dense candidate

| Multilingual configuration | English-model comparator on Arabic | Difference | 95% interval |
| --- | --- | --- | --- |
| Multilingual E5 small / C_lite | MiniLM / B | +0.6416 | +0.3896 to +0.8720 |
| Multilingual E5 base / D | MiniLM / B | +0.6183 | +0.4310 to +0.8265 |
| Multilingual E5 small / D | MiniLM / B | +0.6013 | +0.3908 to +0.8186 |
| Multilingual E5 base / C_lite | MiniLM / B | +0.5620 | +0.3114 to +0.8189 |
| Multilingual E5 base / B | MiniLM / B | +0.5323 | +0.2872 to +0.7734 |
| Multilingual E5 small / B | MiniLM / B | +0.5145 | +0.2850 to +0.7439 |

### Arabic model and lexical comparisons

| First | Comparator | Difference | 95% interval |
| --- | --- | --- | --- |
| Multilingual E5 small / C_lite | Exact-first BM25 | +0.6591 | +0.4011 to +0.8931 |
| Multilingual E5 small / C_lite | Character TF-IDF | +0.6591 | +0.4011 to +0.8931 |
| Multilingual E5 base / B | Multilingual E5 small / B | +0.0178 | -0.0273 to +0.0768 |
| Multilingual E5 base / C_lite | Multilingual E5 small / C_lite | -0.0796 | -0.1619 to +0.0007 |
| Multilingual E5 base / D | Multilingual E5 small / D | +0.0170 | -0.1468 to +0.1496 |

## No-match and clarification

Counts are queries that received at least one raw candidate. The benchmark does not apply a score-based rejection threshold or infer that retrieval of candidates constitutes a clarification response. The Arabic cohort supplies one clarification example and zero no-match examples. The mixed-language cohort supplies neither.

| Configuration | English no-match | English clarification | Arabic no-match | Arabic clarification |
| --- | --- | --- | --- | --- |
| MiniLM / B | 12/12 | 7/7 | No queries | 1/1 |
| English E5 small / B | 12/12 | 7/7 | No queries | 1/1 |
| Multilingual E5 small / C_lite | 12/12 | 7/7 | No queries | 1/1 |
| Multilingual E5 base / C_lite | 12/12 | 7/7 | No queries | 1/1 |
| BM25 | 10/12 | 6/7 | No queries | 0/1 |
| Exact-first BM25 | 10/12 | 6/7 | No queries | 0/1 |
| Character TF-IDF | 12/12 | 7/7 | No queries | 0/1 |
| Exact lookup | 0/12 | 2/7 | No queries | 0/1 |

## Representative searches

| Query | Original text | Configuration | Rank-one entity | Entity code | Score | Semantic grade at 1 | First relevant rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q087 | زيت الزيتون | Multilingual E5 small / C_lite | Liquid non-virgin olive oil | 150990 | 0.8282 | 3 | 1 |
| Q089 | شاي أخضر | Multilingual E5 small / C_lite | Tea, green | 090210 | 0.7972 | 3 | 1 |
| Q103 | سماعات الرأس | Multilingual E5 small / C_lite | standalone headphones | 851830 | 0.8206 | 3 | 1 |
| Q156 | موردو زيت الزيتون | Multilingual E5 small / C_lite | Kaivadunor Supply Trading | CMP-000446 | 0.8060 | 3 | 1 |
| Q086 | تونة مجمدة | Multilingual E5 small / C_lite | Athletics and gymnastics equipment | 950691 | 0.7971 | 0 | 4 |
| Q090 | تمور | Multilingual E5 small / C_lite | Artificial parts of the body | 902130 | 0.7778 | 0 | None in top 10 |
| Q094 | حقائب يد نسائية | Multilingual E5 small / C_lite | Artificial parts of the body | 902130 | 0.8216 | 0 | None in top 10 |
| Q140 | زيت | Multilingual E5 small / C_lite | Oils | 270900 | 0.8776 | 2 | 1 |
| Q003 | HS 030342 | Multilingual E5 small / C_lite | Artificial parts of the body | 902130 | 0.8035 | 0 | None in top 10 |
| Q003 | HS 030342 | Exact-first BM25 | Fish | 030342 | 1000003.0000 | 3 | 1 |

The Arabic olive-oil, green-tea, headphone and supplier examples show strong cross-lingual matches. Frozen tuna was recoverable at rank 4 despite an unrelated rank-one hit. Dates and women's handbags had no relevant hit in the top 10 on the leading Arabic configuration. The ambiguous Arabic oil query returned a candidate even though the approved behavior calls for clarification. The code lookup illustrates how the lexical ranker can recover a known identifier where dense search misses. Dense scores are cosine similarities. The exact-first score is the baseline's internal ranking score.

### Qualitative demonstration

These demonstration rankings are exported separately and do not contribute to benchmark scores. D01 repeats the wording of approved query Q100 as a qualitative reference. The other demonstration texts do not repeat approved development query text. The table shows the actual rank-one English catalog name. For the Egyptian Arabic canned-tomato request, the multilingual models returned broad categories and MiniLM returned aluminium. The usage-based Arabic lubricant request misses the intended product at rank one. The mixed olive-oil prompt succeeds for MiniLM and multilingual base at rank one, while the mixed identifier prompt misses the intended code for all three displayed configurations. The linked export includes all ten candidates and cosine scores for every dense configuration.

| Example | Style | Original query | Intended topic | MiniLM / B | Multilingual E5 small / C_lite | Multilingual E5 base / C_lite |
| --- | --- | --- | --- | --- | --- | --- |
| D01 | Modern Standard Arabic | بذور السمسم | Sesame seeds | Malt | Oil seeds | Oil seeds |
| D02 | Egyptian Arabic | عايز طماطم في علب للطبخ | Preserved or canned tomatoes | Aluminium | Homogenised composite food preparations | Vegetables |
| D03 | Mixed-language | عايز olive oil للطبخ | Olive oil | Liquid non-virgin olive oil | Homogenised composite food preparations | Liquid non-virgin olive oil |
| D04 | Arabic paraphrase | جهاز أضعه على أذني لسماع الموسيقى | Headphones or earphones | Garments | standalone headphones | standalone headphones |
| D05 | Usage-based Arabic | زيت لتزييت محركات الآلات | Machinery lubricant | Fabrics, woven | Artificial parts of the body | Machinery |
| D06 | Usage-based English | a small brush for cleaning between teeth | Interdental brush or toothbrush | Brushes | Brushes | Brushes |
| D07 | Mixed-language identifier | عايز المنتج بكود 040900 | Product code 040900, natural honey | Food preparations | Artificial parts of the body | Copper ores and concentrates |

## Computational cost

Encode and retrieve columns are median / p95 milliseconds using warm one-query encoding calls and exact search within the query grain. Retrieval timing starts with a ready query vector and includes scoring, sorting and result assembly. Corpus time sums the three grain encodes for one representation at batch size 32. Embedding storage counts float32 arrays for one representation across all grains, excluding model weights and index metadata. Arab and English timings reflect their observed query text and grain mix.

| Configuration | EN encode med | EN encode p95 | AR encode med | AR encode p95 | EN retrieve med | EN retrieve p95 | AR retrieve med | AR retrieve p95 | Corpus s | Vectors MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM / B | 8.03 | 9.88 | 9.06 | 16.02 | 0.064 | 0.109 | 0.061 | 0.077 | 9.2 | 2.44 |
| MiniLM / C_lite | 8.03 | 9.88 | 9.06 | 16.02 | 0.057 | 0.122 | 0.069 | 0.110 | 10.4 | 2.44 |
| MiniLM / D | 8.03 | 9.88 | 9.06 | 16.02 | 0.067 | 0.111 | 0.066 | 0.076 | 8.5 | 2.44 |
| English E5 small / B | 14.09 | 16.82 | 16.87 | 18.19 | 0.066 | 0.114 | 0.063 | 0.113 | 18.5 | 2.44 |
| English E5 small / C_lite | 14.09 | 16.82 | 16.87 | 18.19 | 0.065 | 0.109 | 0.064 | 0.074 | 20.1 | 2.44 |
| English E5 small / D | 14.09 | 16.82 | 16.87 | 18.19 | 0.069 | 0.115 | 0.080 | 0.089 | 17.1 | 2.44 |
| Multilingual E5 small / B | 14.65 | 17.21 | 14.45 | 16.39 | 0.066 | 0.108 | 0.061 | 0.377 | 21.6 | 2.44 |
| Multilingual E5 small / C_lite | 14.65 | 17.21 | 14.45 | 16.39 | 0.064 | 0.124 | 0.061 | 0.099 | 24.9 | 2.44 |
| Multilingual E5 small / D | 14.65 | 17.21 | 14.45 | 16.39 | 0.061 | 0.126 | 0.074 | 0.113 | 20.6 | 2.44 |
| Multilingual E5 base / B | 34.61 | 44.26 | 32.75 | 36.50 | 0.073 | 0.125 | 0.066 | 0.096 | 70.5 | 4.88 |
| Multilingual E5 base / C_lite | 34.61 | 44.26 | 32.75 | 36.50 | 0.070 | 0.139 | 0.066 | 0.124 | 78.7 | 4.88 |
| Multilingual E5 base / D | 34.61 | 44.26 | 32.75 | 36.50 | 0.071 | 0.152 | 0.067 | 0.079 | 63.5 | 4.88 |

Resident memory is sampled in the benchmark kernel at 10 ms intervals while each model loads and runs. These peaks include the interpreter, corpus, earlier allocator state and ranking results accumulated before the sampled model. They describe this sequential notebook run. Model weight sizes come from the verified safetensors files.

| Model | Dimensions | Weight MiB | Baseline RSS MiB | Sampled peak RSS MiB |
| --- | --- | --- | --- | --- |
| MiniLM | 384 | 86.7 | 653.4 | 912.9 |
| English E5 small | 384 | 127.3 | 899.2 | 1027.9 |
| Multilingual E5 small | 384 | 448.8 | 1015.1 | 1576.0 |
| Multilingual E5 base | 768 | 1060.7 | 1446.4 | 1865.0 |

## Verification and reproducibility

The four safetensors weight files matched the SHA-256 values from their pinned repositories. The run checked the development-file digests against the approved manifest and verified the release, projection and frozen lexical digests. All 16,249 ranked hits were checked against the approved development query text and qrels. Precision, recall, MRR and nDCG were independently recomputed from the exports for the applicable per-query rows. The original English aggregates reproduced for all ten original configurations and seven ranking metrics, and the original English artifact hashes were preserved. No held-out query or qrel file was opened by this extension.

A second fresh-kernel run reproduced seven deterministic outputs byte-for-byte, including ranked candidates, scores, metrics, bootstrap results and model metadata. Timing and resident memory are measurements and were excluded from the byte comparison. All 169 regression tests passed.

Run the extension with `python tools/build_notebooks.py 04 --extension-only`. Add `--verify` to compare another fresh-kernel run. A populated model cache also permits offline execution with `HF_HUB_OFFLINE=1`.

## Outputs

- [Updated NB04 notebook](../notebooks/04_embedding_search_benchmark.ipynb)
- [Metrics by language](../artifacts/embeddings_multilingual/dev_metrics_by_language.csv)
- [Per-query metrics](../artifacts/embeddings_multilingual/dev_per_query_metrics.csv)
- [Paired comparisons](../artifacts/embeddings_multilingual/dev_semantic_paired_bootstrap.csv)
- [No-match and clarification counts](../artifacts/embeddings_multilingual/dev_behavior_by_language.csv)
- [Approved development top 10](../artifacts/embeddings_multilingual/dev_top10_rankings.csv)
- [Qualitative top 10](../artifacts/embeddings_multilingual/qualitative_top10_rankings.csv)
- [Query encoding costs](../artifacts/embeddings_multilingual/query_encoding_cost.csv)
- [Retrieval costs](../artifacts/embeddings_multilingual/retrieval_cost.csv)
- [Corpus encoding and vector storage](../artifacts/embeddings_multilingual/corpus_cost.csv)
- [Process memory and model sizes](../artifacts/embeddings_multilingual/model_cost.csv)
- [Run record](../artifacts/embeddings_multilingual/multilingual_run_record.json)
- [Original English report](NB04_EMBEDDING_BENCHMARK_REPORT.md)
