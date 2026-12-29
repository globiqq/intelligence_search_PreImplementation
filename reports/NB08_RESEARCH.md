# NB08 development research

Reloaded metadata drives the lexical pipeline. Synthetic scale tests time normalized NumPy dot product plus stable sort, one warmup and 20 measured calls at concurrency one and two. No model loading or embedding inference was measured. No dedicated database or approximate index was evaluated. Metadata persistence is an experimental snapshot format.

No mixed development queries. Arabic results are diagnostic. Consumer verification passed independently of upstream validation. No held-out evaluation or production approval.

Evidence in artifacts/wave2/nb08/v1/.

~~~json
{
  "snapshot": "e15c240c86a5544925c4da676e194120079b2b17638776c5f076a07a3df42079",
  "metadata_bytes": 3789121,
  "metadata_build_ms": 126.51180010288954,
  "lexical_build_ms": 408.90449995640665,
  "documents": 1667,
  "listing_documents": 888,
  "unique_listing_inputs": 279,
  "vector_simulation": "seeded random normalized float32, no relevance claims",
  "peak_working_set_bytes": 518762496,
  "lexical_commercial": {
    "ar": {
      "oracle": 0.0,
      "raw": 0.0
    },
    "en": {
      "oracle": 0.8475080213288628,
      "raw": 0.6971521996358887
    }
  },
  "first_error": {
    "decision": 32,
    "grain": 8,
    "retrieval": 3,
    "constraints": 4
  },
  "raw_latency": {
    "p50_ms": 6.9066,
    "p95_ms": 33.79676,
    "p99_ms": 41.46908
  }
}
~~~
