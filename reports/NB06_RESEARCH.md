# NB06 development research

Oracle grain, semantic grades, 81 English and 14 Arabic eligible queries. Saved NB04 top tens only. Frozen lexical IDs and six truncated metrics checked. MRR is truncated to ten. No encoder replay. RRF uses k 10/60 and depths 5/10. Weighted fusion uses per-list min-max with constant lists assigned one, missing items zero. Route uses identifier hits first. Decision variants apply parser flags and a dense-only floor. Elapsed times cover only lexical lookup or cached decision processing, excluding encoding. Bootstrap intervals are pointwise paired family estimates over 4,000 draws. No policy selected.

No mixed development queries. Arabic results are diagnostic. Consumer verification passed independently of upstream validation. No held-out evaluation or production approval.

Evidence in artifacts/wave2/nb06/v1/.

~~~json
{
  "ar": {
    "decision_0.0": 0.65907,
    "decision_0.8": 0.53839,
    "decision_0.9": 0.0,
    "exact_then_bm25": 0.0,
    "minilm/B": 0.01744,
    "multilingual-e5-base/C_lite": 0.57948,
    "multilingual-e5-small/C_lite": 0.65907,
    "route": 0.65907,
    "rrf_10_10": 0.65907,
    "rrf_10_5": 0.60111,
    "rrf_60_10": 0.65907,
    "rrf_60_5": 0.60111,
    "weighted_0.25": 0.65907,
    "weighted_0.5": 0.65907,
    "weighted_0.75": 0.65907
  },
  "en": {
    "decision_0.0": 0.76047,
    "decision_0.8": 0.76047,
    "decision_0.9": 0.76047,
    "exact_then_bm25": 0.77616,
    "minilm/B": 0.78765,
    "multilingual-e5-base/C_lite": 0.80199,
    "multilingual-e5-small/C_lite": 0.79589,
    "route": 0.84392,
    "rrf_10_10": 0.82698,
    "rrf_10_5": 0.80522,
    "rrf_60_10": 0.82562,
    "rrf_60_5": 0.80522,
    "weighted_0.25": 0.83248,
    "weighted_0.5": 0.82972,
    "weighted_0.75": 0.82451
  }
}
~~~
