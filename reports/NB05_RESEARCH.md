# NB05 development research

Labels reproduce the approved dev metadata only. New spans and typed fields have no owner labels. Intent includes probe categories that cannot be inferred reliably. Identical text may have different target grains. Entity metrics compare supported NB02 key/value pairs, excluding spans. Clarification uses a provisional cross-heading heuristic.

No mixed development queries. Arabic results are diagnostic. Consumer verification passed independently of upstream validation. No held-out evaluation or production approval.

Evidence in artifacts/wave2/nb05/v1/.

~~~json
{
  "en": {
    "n": 100,
    "accuracy": {
      "grain": 0.92,
      "intent": 0.73,
      "constraints": 0.95,
      "unsupported": 0.99,
      "clarification": 0.94
    },
    "entities": {
      "gold": 29,
      "predicted": 34,
      "tp": 29,
      "precision": 0.8529411764705882,
      "recall": 1.0,
      "f1": 0.9206349206349206
    },
    "operators_correct": 5,
    "operators_total": 5,
    "unsupported": {
      "gold": 5,
      "predicted": 6,
      "tp": 5,
      "precision": 0.8333333333333334,
      "recall": 1.0,
      "f1": 0.9090909090909091
    },
    "clarification": {
      "gold": 7,
      "predicted": 7,
      "tp": 4,
      "precision": 0.5714285714285714,
      "recall": 0.5714285714285714,
      "f1": 0.5714285714285714
    },
    "p50_ms": 1.666,
    "p95_ms": 5.24294,
    "p99_ms": 10.13197
  },
  "ar": {
    "n": 15,
    "accuracy": {
      "grain": 1.0,
      "intent": 0.9333333333333333,
      "constraints": 1.0,
      "unsupported": 1.0,
      "clarification": 0.9333333333333333
    },
    "entities": {
      "gold": 1,
      "predicted": 1,
      "tp": 1,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0
    },
    "operators_correct": 0,
    "operators_total": 0,
    "unsupported": {
      "gold": 0,
      "predicted": 0,
      "tp": 0,
      "precision": null,
      "recall": null,
      "f1": null
    },
    "clarification": {
      "gold": 1,
      "predicted": 0,
      "tp": 0,
      "precision": null,
      "recall": 0.0,
      "f1": 0.0
    },
    "p50_ms": 1.3829,
    "p95_ms": 3.51973,
    "p99_ms": 4.18451
  }
}
~~~
