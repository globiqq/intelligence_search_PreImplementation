# Relevance rubric (provisional, dataset 2.0.0-draft)

| Grade | Name | Definition |
|---|---|---|
| 3 | highly relevant | The entity IS what the query asks for and satisfies every supported explicit constraint. |
| 2 | relevant | Clearly within the request (same family, or one plausible reading of an ambiguous query). |
| 1 | marginal | Related neighbour / substitute; not what was asked. Never counts as relevant for binary metrics. |
| 0 | irrelevant | Irrelevant: explicit hard negative, pool-reviewed irrelevant product, topically relevant but ineligible (see semantic_grade), or inactive listing outside the catalog. |

Binary threshold: grade >= 2. Boundary semantics: at most / at least inclusive; under / below strict; 'not from X' = negation. Unsupported requirements (certification, reliability, lead time, packaging, sort order) are never verified (`unverifiable_constraints`).

Unjudged is not irrelevant: a row with `judgment_kind = explicit_irrelevant*` is a reviewed irrelevance; an entity with no row is unjudged and is treated as non-relevant only under the declared exhaustive scope. English scope: `eval_scope = english_core`; Arabic / mixed queries are preserved but deferred. Status of every row: `provisional_generated` until the owner approves.
