# NB004 embedding search benchmark report

## Findings

MiniLM with representation B had the highest observed semantic nDCG@10 at **0.7877**. Exact-first BM25 scored **0.7762**. The paired difference was **+0.0115** with a 95% family-cluster bootstrap interval of **-0.0602 to +0.0899** across 81 queries in 37 families. The development results leave the overall ordering uncertain. MiniLM / B had a clearer advantage over standalone BM25, with a difference of **+0.0627** and an interval of **+0.0052 to +0.1269**.

Representation B led the overall semantic results for each encoder. Representation D performed best for each encoder on listings and worst for each on companies. MiniLM / B also had the highest observed commercial nDCG@10 at **0.8510**, followed by exact-first BM25 at **0.8475**. The supplied intervals cover semantic comparisons.

## Design and evaluation scope

NB004 evaluates 100 approved English development queries and 733 associated judgment rows. Headline averages include the 81 queries expected to return results with at least one relevant entity. The other 19 comprise 12 no-match and 7 clarification queries. The scored grains are product (56 queries), listing (16), and company (9). Rankings are computed within the target grain and the listing corpus contains catalog-visible entries.

The six dense configurations cross two English encoders with representations B, C_lite and D. B includes name and description, C_lite adds compact specifications, and D uses structured, labeled text. The encoders produce 384-dimensional unit vectors. The notebook uses cosine similarity, stable entity-ID tie-breaking and a retrieval depth of 100. E5 uses query and passage prefixes. The four lexical baselines reuse configurations frozen in NB03.

Semantic scoring uses semantic grades with commercial filters disabled. Commercial scoring uses the final grades and applies supported constraints before ranking. The comparison between scoring modes changes both grades and candidate filtering. Precision, recall and reciprocal rank treat grades of at least 2 as relevant. nDCG uses graded gains and rewards ranking the strongest judgments higher. The notebook reports mean reciprocal rank through rank 10. Metrics average over eligible queries. The paired analysis resamples complete families 4,000 times and provides pointwise 95% intervals.

## Overall results

All rows below use 81 eligible queries. Precision (P), recall (R) and nDCG are shown at ranks 5 and 10. MRR is reported at rank 10.

### Semantic scoring

| Configuration | P@5 | P@10 | R@5 | R@10 | MRR@10 | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM / B | 0.3580 | 0.2247 | 0.7682 | 0.8467 | 0.8017 | 0.7750 | 0.7877 |
| Exact-first BM25 | 0.3358 | 0.2086 | 0.7556 | 0.8257 | 0.7977 | 0.7613 | 0.7762 |
| E5 / B | 0.3531 | 0.2222 | 0.7507 | 0.8221 | 0.7793 | 0.7581 | 0.7688 |
| E5 / C_lite | 0.3630 | 0.2247 | 0.7772 | 0.8425 | 0.7603 | 0.7577 | 0.7651 |
| MiniLM / D | 0.3358 | 0.2086 | 0.7527 | 0.8212 | 0.7637 | 0.7466 | 0.7615 |
| MiniLM / C_lite | 0.3556 | 0.2111 | 0.7669 | 0.8181 | 0.7630 | 0.7569 | 0.7572 |
| E5 / D | 0.3383 | 0.2037 | 0.7579 | 0.8021 | 0.7614 | 0.7431 | 0.7465 |
| BM25 | 0.3185 | 0.2000 | 0.7021 | 0.7722 | 0.7545 | 0.7101 | 0.7249 |
| Character TF-IDF | 0.2889 | 0.1864 | 0.6933 | 0.7778 | 0.7315 | 0.6732 | 0.6998 |
| Exact lookup | 0.0543 | 0.0272 | 0.1852 | 0.1852 | 0.1852 | 0.1748 | 0.1746 |

### Commercial scoring

| Configuration | P@5 | P@10 | R@5 | R@10 | MRR@10 | nDCG@5 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM / B | 0.3778 | 0.2259 | 0.8395 | 0.8968 | 0.8603 | 0.8407 | 0.8510 |
| Exact-first BM25 | 0.3630 | 0.2123 | 0.8297 | 0.8935 | 0.8662 | 0.8338 | 0.8475 |
| E5 / B | 0.3753 | 0.2259 | 0.8264 | 0.8843 | 0.8441 | 0.8261 | 0.8394 |
| MiniLM / D | 0.3654 | 0.2235 | 0.8241 | 0.8894 | 0.8414 | 0.8199 | 0.8372 |
| E5 / D | 0.3753 | 0.2235 | 0.8373 | 0.8802 | 0.8340 | 0.8219 | 0.8303 |
| MiniLM / C_lite | 0.3753 | 0.2222 | 0.8354 | 0.8828 | 0.8236 | 0.8225 | 0.8294 |
| E5 / C_lite | 0.3802 | 0.2259 | 0.8404 | 0.8925 | 0.8224 | 0.8196 | 0.8290 |
| BM25 | 0.3457 | 0.2037 | 0.7762 | 0.8400 | 0.8229 | 0.7826 | 0.7963 |
| Character TF-IDF | 0.3407 | 0.2049 | 0.7813 | 0.8498 | 0.8183 | 0.7706 | 0.7887 |
| Exact lookup | 0.0543 | 0.0272 | 0.1852 | 0.1852 | 0.1852 | 0.1748 | 0.1746 |

MiniLM / B led the semantic nDCG and recall at rank 10. E5 / C_lite had the highest semantic recall at rank 5 and shared the highest precision at rank 10 with MiniLM / B. Under commercial scoring, exact-first BM25 retained the highest MRR@10, while MiniLM / B led nDCG and recall at rank 10. Exact lookup has a narrow identifier role, which the query-type breakdown below captures more directly than the aggregate.

## Results by target grain

Each group of columns reports nDCG@10. The denominator is 56 for product, 16 for listing and 9 for company in each mode.

| Configuration | Semantic product | Semantic listing | Semantic company | Commercial product | Commercial listing | Commercial company |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM / B | 0.8136 | 0.8862 | 0.4512 | 0.8446 | 0.9148 | 0.7778 |
| Exact-first BM25 | 0.8065 | 0.7622 | 0.6122 | 0.8273 | 0.8552 | 0.9596 |
| E5 / B | 0.8032 | 0.8461 | 0.4175 | 0.8325 | 0.8900 | 0.7921 |
| E5 / C_lite | 0.7847 | 0.8543 | 0.4849 | 0.8158 | 0.8971 | 0.7899 |
| MiniLM / D | 0.8034 | 0.9202 | 0.2182 | 0.8366 | 0.9377 | 0.6623 |
| MiniLM / C_lite | 0.7857 | 0.8360 | 0.4392 | 0.8184 | 0.8969 | 0.7778 |
| E5 / D | 0.7879 | 0.9129 | 0.1935 | 0.8205 | 0.9550 | 0.6692 |
| BM25 | 0.7502 | 0.7622 | 0.5011 | 0.7710 | 0.8552 | 0.8485 |
| Character TF-IDF | 0.7606 | 0.6828 | 0.3520 | 0.7952 | 0.7817 | 0.7609 |
| Exact lookup | 0.2003 | 0.0579 | 0.2222 | 0.2003 | 0.0579 | 0.2222 |

Products account for 56 of the 81 headline queries. MiniLM / B led semantic product scoring at 0.8137, close to exact-first BM25 at 0.806. Listings showed the clearest dense gains. MiniLM / D led semantic listing scoring, while E5 / D led under commercial scoring. Exact-first BM25 led company scoring in both modes. The semantic company comparisons use six independent family clusters, and listing comparisons use eight.

## Paired semantic comparisons

The difference is the first configuration's nDCG@10 minus the second's. Pooled comparisons use 81 queries in 37 families. All six dense comparisons against exact-first BM25 have intervals spanning zero. Among the pooled comparisons, only MiniLM / B versus standalone BM25 has an interval excluding zero.

| First | Second | Difference | 95% interval |
| --- | --- | --- | --- |
| MiniLM / B | Exact-first BM25 | +0.0115 | -0.0602 to +0.0899 |
| MiniLM / B | BM25 | +0.0627 | +0.0052 to +0.1269 |
| MiniLM / C_lite | Exact-first BM25 | -0.0190 | -0.0878 to +0.0581 |
| MiniLM / C_lite | BM25 | +0.0323 | -0.0266 to +0.0982 |
| MiniLM / D | Exact-first BM25 | -0.0147 | -0.0866 to +0.0624 |
| MiniLM / D | BM25 | +0.0365 | -0.0208 to +0.1012 |
| E5 / B | Exact-first BM25 | -0.0073 | -0.0835 to +0.0688 |
| E5 / B | BM25 | +0.0439 | -0.0200 to +0.1055 |
| E5 / C_lite | Exact-first BM25 | -0.0110 | -0.0875 to +0.0557 |
| E5 / C_lite | BM25 | +0.0402 | -0.0185 to +0.0919 |
| E5 / D | Exact-first BM25 | -0.0296 | -0.0998 to +0.0456 |
| E5 / D | BM25 | +0.0216 | -0.0363 to +0.0875 |
| MiniLM / B | MiniLM / C_lite | +0.0305 | -0.0094 to +0.0677 |
| MiniLM / B | MiniLM / D | +0.0262 | -0.0001 to +0.0525 |
| MiniLM / C_lite | MiniLM / D | -0.0043 | -0.0459 to +0.0343 |
| E5 / B | E5 / C_lite | +0.0037 | -0.0194 to +0.0293 |
| E5 / B | E5 / D | +0.0223 | -0.0133 to +0.0549 |
| E5 / C_lite | E5 / D | +0.0186 | -0.0206 to +0.0526 |
| E5 / B | MiniLM / B | -0.0188 | -0.0433 to +0.0026 |
| E5 / C_lite | MiniLM / C_lite | +0.0080 | -0.0361 to +0.0473 |
| E5 / D | MiniLM / D | -0.0149 | -0.0388 to +0.0095 |

### Grain comparisons with intervals excluding zero

These are exploratory comparisons with pointwise intervals. The CSV includes the full set of grain-level comparisons. Every product-grain interval spans zero.

| Grain | Queries | Families | First | Second | Difference | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| company | 9 | 6 | MiniLM / D | Exact-first BM25 | -0.3940 | -0.6989 to -0.1524 |
| company | 9 | 6 | MiniLM / D | BM25 | -0.2829 | -0.6718 to -0.0754 |
| company | 9 | 6 | E5 / B | Exact-first BM25 | -0.1947 | -0.4058 to -0.0294 |
| company | 9 | 6 | E5 / B | BM25 | -0.0836 | -0.2508 to -0.0005 |
| company | 9 | 6 | E5 / D | Exact-first BM25 | -0.4187 | -0.7526 to -0.1624 |
| company | 9 | 6 | E5 / D | BM25 | -0.3076 | -0.7257 to -0.0785 |
| company | 9 | 6 | MiniLM / B | MiniLM / D | +0.2330 | +0.0536 to +0.5782 |
| company | 9 | 6 | MiniLM / C_lite | MiniLM / D | +0.2210 | +0.0529 to +0.5236 |
| company | 9 | 6 | E5 / B | E5 / D | +0.2240 | +0.0229 to +0.6032 |
| company | 9 | 6 | E5 / C_lite | E5 / D | +0.2914 | +0.0917 to +0.6225 |
| company | 9 | 6 | E5 / B | MiniLM / B | -0.0337 | -0.0578 to -0.0060 |
| listing | 16 | 8 | MiniLM / B | Exact-first BM25 | +0.1240 | +0.0186 to +0.2449 |
| listing | 16 | 8 | MiniLM / B | BM25 | +0.1240 | +0.0186 to +0.2449 |
| listing | 16 | 8 | MiniLM / C_lite | Exact-first BM25 | +0.0739 | +0.0207 to +0.1396 |
| listing | 16 | 8 | MiniLM / C_lite | BM25 | +0.0739 | +0.0207 to +0.1396 |
| listing | 16 | 8 | MiniLM / D | Exact-first BM25 | +0.1580 | +0.0345 to +0.2754 |
| listing | 16 | 8 | MiniLM / D | BM25 | +0.1580 | +0.0345 to +0.2754 |
| listing | 16 | 8 | E5 / D | Exact-first BM25 | +0.1507 | +0.0165 to +0.2697 |
| listing | 16 | 8 | E5 / D | BM25 | +0.1507 | +0.0165 to +0.2697 |
| listing | 16 | 8 | MiniLM / B | MiniLM / D | -0.0340 | -0.0584 to -0.0023 |
| listing | 16 | 8 | E5 / B | E5 / D | -0.0667 | -0.1623 to -0.0013 |

Within both encoders, D improved semantic listing nDCG@10 over B and reduced it on company queries. These effects point in opposite directions across grains. The pooled representation intervals all span zero.

## Query types and outliers

This semantic breakdown compares the leading dense run with the primary lexical baseline. Exact lookup is included to show its behavior on identifier queries.

| Query type | Queries | MiniLM / B | Exact-first BM25 | Exact lookup |
| --- | --- | --- | --- | --- |
| complex | 7 | 0.8296 | 0.6773 | 0.0000 |
| exact code | 7 | 0.2211 | 0.8062 | 0.8062 |
| exact name | 9 | 0.9881 | 0.9540 | 0.8423 |
| keyword | 21 | 0.9244 | 0.9057 | 0.0437 |
| negation | 2 | 0.5911 | 0.3735 | 0.0000 |
| paraphrase | 15 | 0.9832 | 0.6827 | 0.0000 |
| structured | 10 | 0.5064 | 0.4675 | 0.0000 |
| typo | 10 | 0.7146 | 0.9214 | 0.0000 |

The largest positive MiniLM / B differences included product paraphrases Q056 and Q062 (+1.0000 each), and Q058 (+0.9680). The largest losses included company identifier Q012 and product typo Q079 (-1.0000 each), followed by product identifier Q006 (-0.9173). These examples describe observed ranking differences. The CSVs do not include document-level rankings or text, so they cannot establish which text fields or retrieved candidates caused an individual error.

## No-match and clarification behavior

The counts below show how often a run returned at least one candidate on queries labeled no-match or clarification. They measure the behavior of raw retrieval output. There was no calibrated threshold or clarification component.

| Configuration | Semantic no-match | Semantic clarification | Commercial no-match | Commercial clarification |
| --- | --- | --- | --- | --- |
| BM25 | 10 / 12 | 6 / 7 | 8 / 12 | 6 / 7 |
| Character TF-IDF | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| E5 / B | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| E5 / C_lite | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| E5 / D | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| Exact lookup | 0 / 12 | 2 / 7 | 0 / 12 | 2 / 7 |
| Exact-first BM25 | 10 / 12 | 6 / 7 | 8 / 12 | 6 / 7 |
| MiniLM / B | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| MiniLM / C_lite | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |
| MiniLM / D | 12 / 12 | 7 / 7 | 10 / 12 | 7 / 7 |

All dense runs returned candidates on every semantic no-match and clarification query. In commercial mode, they returned candidates on 10 of 12 no-match queries and all 7 clarification queries. The difference shows the effect of applying the supported candidate filters on this set. Even the highest-ranked dense configuration still needs a separate decision rule to support abstention or clarification.

## Sensitivity and limitations

The primary and grade-1 sensitivity CSVs contain identical paired estimates and confidence endpoints. Checking the variant against the 733 English development judgments found zero changed rows. This run therefore did not measure how the rankings would respond to a changed borderline judgment.

The labels are synthetic and author-generated. The metric implementation assumes exhaustive judgments within the benchmark scope, so incomplete judgments can affect both recall and nDCG. The small company and listing slices and the many exploratory comparisons limit confidence in grain-level findings. Commercial differences lack paired intervals in these outputs. No held-out query was scored, and the results do not establish generalization to other catalogs, languages, or live marketplace traffic.

## Reproducibility and source files

The notebook reproduced NB03's frozen lexical nDCG@10 values at the precision published in NB03. The overall and grain-level CSV means and denominators were independently recomputed from the per-query CSV for this report. The paired sensitivity file was checked against the primary paired file.

The encoders were `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and `intfloat/e5-small-v2` at revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`. The run used CPU, four threads, batches of 32, and bootstrap seed 20260101. MiniLM's complete encoder loop took 31.49 seconds and E5's took 62.15 seconds on this run. Those timings include model loading, encoding and ranking across representations.

Approved dataset fingerprint

`sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3`

- [Executed notebook](../notebooks/04_embedding_search_benchmark.ipynb)
- [Overall metrics](../artifacts/embeddings/dev_metrics.csv)
- [Metrics by grain](../artifacts/embeddings/dev_metrics_by_grain.csv)
- [Per-query metrics](../artifacts/embeddings/dev_per_query_metrics.csv)
- [Paired semantic bootstrap](../artifacts/embeddings/dev_semantic_paired_bootstrap.csv)
- [Grade-1 sensitivity comparisons](../artifacts/embeddings/dev_semantic_grade1_sensitivity.csv)
- [Run metadata](../artifacts/embeddings/nb04_run_record.json)
