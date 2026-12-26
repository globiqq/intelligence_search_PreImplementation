"""Source cells for the English development embedding benchmark."""

FILENAME = "04_embedding_search_benchmark.ipynb"
CELLS = [
    ("md", """
# NB004 · Embedding search benchmark

Compare two small English encoders, MiniLM and E5, on the approved NB02 development
set. Cross both encoders with B, C_lite and D. Rank within the query's target grain
by cosine similarity using the original query text. Use semantic grades and
disable commercial filters for both dense and lexical runs. Commercial results
use final grades with constraints applied before ranking. The held-out protocol
requires separate owner agreement.

Run from the workspace with `python tools/build_notebooks.py 04 --run`.
The kernel needs the research dependencies, PyTorch and Sentence Transformers.
On a fresh cache, the model cell fetches the two pinned revisions from Hugging Face.
"""),
    ("code", r"""
import hashlib
import json
import sys
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from IPython.display import display

sys.path.insert(0, str(Path("../src").resolve()))
from globiq_search import config, evalset, loader, projections, release, textnorm
from globiq_search.benchmark import (
    Retriever, RunConfig, eligible, evaluate_run, run_split, summarize,
)
from globiq_search.constraints import candidate_scope

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

settings = config.load_config()
data_root = config.resolve_data_root(settings)
before = release.repo_file_hashes(data_root)
evaluation = config.artifact_dir("evaluation")
lexical = config.artifact_dir("lexical")
projection_dir = config.artifact_dir("projections")
manifest = read_json(evaluation / "evaluation_manifest.json")
fingerprint = manifest["dataset_fingerprint"]
assert evalset.approval_state(evaluation, fingerprint)["approved"]
for filename, expected in manifest["files"].items():
    assert digest(evaluation / filename) == expected, filename

verified = release.verify_release(data_root, settings)
assert verified["all_passed"]
assert verified["research_release_fingerprint"] == manifest["release_fingerprint"]
projection_manifest = read_json(projection_dir / "projection_manifest.json")
projection_entries = projection_manifest["projections"]
for entry in projection_entries.values():
    assert digest(projection_dir / entry["file"]) == entry["sha256"]
assert projection_entries["company"]["sha256"] == manifest["company_projection_sha256"]

frozen_path = lexical / "frozen_lexical_config.json"
frozen = read_json(frozen_path)
lexical_record = read_json(lexical / "nb03_run_record.json")
assert digest(frozen_path) == lexical_record["frozen_config_sha256"]
assert frozen["dataset_fingerprint"] == fingerprint
assert frozen["release_fingerprint"] == manifest["release_fingerprint"]
assert frozen["projection_company_sha256"] == projection_entries["company"]["sha256"]

queries = [
    q for q in config.read_jsonl(evaluation / "queries_dev.jsonl")
    if q["eval_scope"] == "english_core" and not q.get("held_out_excluded")
]
query_ids = {q["query_id"] for q in queries}
qrels = [
    row for row in config.read_jsonl(evaluation / "qrels_dev.jsonl")
    if row["query_id"] in query_ids
]
assert all(q["language"] == "en" and q["split"] == "dev" for q in queries)
assert all(row["split"] == "dev" for row in qrels)
assert len(queries) == len(query_ids) == 100
tables = loader.load_release_tables(data_root, settings)
retriever = Retriever(
    projections.build_all_projections(tables, settings["documented_release_id"]),
    textnorm.NORMALIZATIONS,
)
print(fingerprint, "| English development queries:", len(queries))
"""),
    ("md", """
## Dense retrieval

MiniLM uses plain text. E5 uses its query and passage prefixes. Both use their
published SentenceTransformer pooling and maximum input lengths. Unit-normalized
vectors make the dot product equal to cosine similarity. Entity ID breaks score
ties. Dense retrieval returns the top candidates even for no-match or ambiguous
queries. This experiment does not calibrate acceptance thresholds.
"""),
    ("code", r"""
import torch
from sentence_transformers import SentenceTransformer

models = {
    "minilm": {
        "id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "query_prefix": "",
        "document_prefix": "",
    },
    "e5": {
        "id": "intfloat/e5-small-v2",
        "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
    },
}
representations = ("B", "C_lite", "D")
torch.set_num_threads(4)
batch_size = 32
top_k = 100
runs = {}
model_details = {}

def encode(model, texts, prefix):
    vectors = model.encode(
        [prefix + text for text in texts],
        batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
    )
    assert np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    return vectors

def ranked(ids, scores, allowed):
    candidates = np.flatnonzero(allowed)
    order = candidates[np.argsort(-scores[candidates], kind="stable")[:top_k]]
    return [(ids[i], float(scores[i])) for i in order]

for name, spec in models.items():
    start = perf_counter()
    model = SentenceTransformer(spec["id"], revision=spec["revision"],
                                device="cpu", local_files_only=False)
    query_vectors = encode(model, [q["text"] for q in queries], spec["query_prefix"])
    for rep in representations:
        semantic, commercial = {}, {}
        for grain, corpus in retriever.corpora.items():
            ids = corpus["entity_id"].to_numpy()
            vectors = encode(model, corpus[f"text_{rep}"].tolist(), spec["document_prefix"])
            for query, vector in zip(queries, query_vectors, strict=True):
                if query["target_grain"] != grain:
                    continue
                scores = vectors @ vector
                qid = query["query_id"]
                semantic[qid] = ranked(ids, scores, np.ones(len(ids), dtype=bool))
                mask = candidate_scope(corpus, grain, query["constraints"], apply_filters=True)
                commercial[qid] = ranked(ids, scores, mask.to_numpy())
        for mode, rankings in (("semantic", semantic), ("commercial", commercial)):
            runs[(mode, f"{name}/{rep}")] = (
                RunConfig(name, rep, apply_filters=mode == "commercial"), rankings,
            )
        print(name, rep, "ranked", len(semantic), "queries", flush=True)
    model_details[name] = {
        **spec, "dimensions": query_vectors.shape[1],
        "max_seq_length": model.max_seq_length, "elapsed_seconds": perf_counter() - start,
    }
    del model
"""),
    ("code", r"""
for name in frozen["recommended_baselines_for_nb04"].values():
    raw = frozen["configs"][name]
    params = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in raw["params"].items())
    for mode in ("semantic", "commercial"):
        cfg = RunConfig(
            raw["method"], raw["representation"], raw["norm"], raw["spell"],
            tuple(raw["weights"].items()), params, apply_filters=mode == "commercial",
        )
        runs[(mode, name)] = (cfg, run_split(retriever, queries, cfg, k=top_k))

def score(judgments):
    frames = []
    for (mode, name), (cfg, rankings) in runs.items():
        assert set(rankings) == query_ids
        frames.append(evaluate_run(
            rankings, queries, judgments, retriever, cfg, grade_mode=mode,
        ).assign(configuration=name))
    return pd.concat(frames, ignore_index=True)

per_query = score(qrels)
summary = summarize(per_query, by=["grade_mode", "configuration"])
by_grain = summarize(per_query, by=["grade_mode", "configuration", "grain"])
assert (summary["n"] == 81).all()

reference = pd.read_csv(lexical / "dev_metrics_semantic_vs_commercial.csv")
for mode, label in (
    ("semantic", "semantic (filters off, semantic grades)"),
    ("commercial", "commercial (filters on, final grades)"),
):
    current = summary[summary["grade_mode"] == mode].set_index("configuration")
    expected = reference[reference["mode"] == label].set_index("method")
    names = list(frozen["recommended_baselines_for_nb04"].values())
    np.testing.assert_allclose(current.loc[names, "ndcg@10"],
                               expected.loc[names, "ndcg@10"], atol=5.1e-6, rtol=0)

for mode in ("semantic", "commercial"):
    display(summary[summary["grade_mode"] == mode].sort_values("ndcg@10", ascending=False).round(4))
display(by_grain.round(4))
"""),
    ("md", """
## Paired semantic comparisons

Report overall and per-grain differences in nDCG@10. Pair on the same queries
and resample whole families within each reported slice. The pooled estimate
retains shared families across grains. Intervals are pointwise and exploratory.
The grade-1 variant checks whether borderline judgments affect the comparisons.
"""),
    ("code", r"""
def paired_comparisons(frame):
    semantic = eligible(frame[frame["grade_mode"] == "semantic"])
    primary = frozen["primary_composite"]
    dense = [f"{model}/{rep}" for model in models for rep in representations]
    pairs = [(name, baseline) for name in dense for baseline in (primary, "bm25")]
    pairs += [(f"{model}/{a}", f"{model}/{b}")
              for model in models for a, b in combinations(representations, 2)]
    pairs += [(f"e5/{rep}", f"minilm/{rep}") for rep in representations]
    rows = []
    for grain, scored in [("all", semantic), *semantic.groupby("grain")]:
        scores = scored.pivot(index=["query_id", "family"], columns="configuration", values="ndcg@10")
        assert scores.notna().all().all()
        family_sizes = scores.groupby(level="family").size().to_numpy()
        rng = np.random.default_rng(settings["seed"])
        draws = rng.integers(len(family_sizes), size=(4000, len(family_sizes)))
        for a, b in pairs:
            difference = scores[a] - scores[b]
            totals = difference.groupby(level="family").sum().to_numpy()
            means = totals[draws].sum(axis=1) / family_sizes[draws].sum(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            rows.append({
                "grain": grain, "a": a, "b": b, "n_queries": len(scores),
                "n_families": len(family_sizes), "delta": difference.mean(),
                "ci95_low": low, "ci95_high": high,
            })
    return pd.DataFrame(rows)

paired = paired_comparisons(per_query)
sensitivity = paired_comparisons(score(evalset.sensitivity_grade1_qrels(queries, qrels)))
display(paired[paired["grain"] == "all"].round(4))
print("Largest absolute shift in paired nDCG@10 under grade-1 sensitivity:",
      (paired["delta"] - sensitivity["delta"]).abs().max())

semantic_summary = summary[summary["grade_mode"] == "semantic"].set_index("configuration")
dense_names = [f"{model}/{rep}" for model in models for rep in representations]
best_dense = semantic_summary.loc[dense_names, "ndcg@10"].idxmax()
primary = frozen["primary_composite"]
comparison = paired[(paired["grain"] == "all") & (paired["a"] == best_dense)
                    & (paired["b"] == primary)].iloc[0]
print(f"Highest dense dev nDCG@10: {best_dense} "
      f"({semantic_summary.loc[best_dense, 'ndcg@10']:.4f}, n={comparison.n_queries}). "
      f"Paired difference from {primary}: {comparison.delta:+.4f} "
      f"(95% interval {comparison.ci95_low:+.4f} to {comparison.ci95_high:+.4f}, "
      f"{comparison.n_families} families).")
"""),
    ("code", r"""
assert before == release.repo_file_hashes(data_root)
out = config.artifact_dir("embeddings")
per_query.to_csv(out / "dev_per_query_metrics.csv", index=False)
summary.to_csv(out / "dev_metrics.csv", index=False)
by_grain.to_csv(out / "dev_metrics_by_grain.csv", index=False)
paired.to_csv(out / "dev_semantic_paired_bootstrap.csv", index=False)
sensitivity.to_csv(out / "dev_semantic_grade1_sensitivity.csv", index=False)
config.write_json(out / "nb04_run_record.json", {
    "split": "dev", "language": "en", "held_out_scored": False,
    "dataset_fingerprint": fingerprint, "release_fingerprint": manifest["release_fingerprint"],
    "projection_sha256": {g: entry["sha256"] for g, entry in projection_entries.items()},
    "frozen_lexical_sha256": digest(frozen_path), "models": model_details,
    "representations": list(representations), "batch_size": batch_size,
    "top_k": top_k, "device": "cpu", "cpu_threads": torch.get_num_threads(),
    "packages": {p: version(p) for p in ("torch", "sentence-transformers", "transformers", "numpy", "pandas")},
    "seed": settings["seed"], "bootstrap_replicates": 4000,
    "queries": len(queries), "eligible_queries": 81,
})
print("Wrote development benchmark results to", out)
"""),
]


EXTENSION_CELLS = [
    ("md", """
# Multilingual extension

Compare the four pinned encoders on the original English catalog with semantic
grades and no commercial filters. Report English, Arabic and mixed-language
development cohorts independently. The approved development split has no
mixed-language rows. Mixed-language demonstrations appear only in the
qualitative output and have no approved relevance grades.

To execute this section in a fresh kernel and preserve the earlier notebook
outputs, run `python tools/build_notebooks.py 04 --extension-only`. For a
second fresh-kernel run and a deterministic output comparison, add `--verify`.
This section reads the approved development query and qrel files.
"""),
    ("code", r"""
import os
import sys
from pathlib import Path
from IPython.display import display

sys.path[:0] = [str(Path("../src").resolve()), str(Path("../tools").resolve())]
from globiq_search import config as nb04_config
from nb04_multilingual import run as run_multilingual

output_override = os.environ.get("GLOBIQ_NB04_MULTILINGUAL_OUT")
multilingual_out = (Path(output_override) if output_override
                    else nb04_config.ARTIFACTS / "embeddings_multilingual")
multilingual = run_multilingual(multilingual_out)
"""),
    ("code", r"""
summary_ml = multilingual["dev_metrics_by_language"]
for language in ("en", "ar", "mixed"):
    print({"en": "English", "ar": "Arabic", "mixed": "Mixed-language"}[language])
    block = summary_ml[summary_ml["language"] == language]
    display(block.drop(columns="language").sort_values("ndcg@10", ascending=False).round(4))
display(multilingual["dev_behavior_by_language"].query("n_queries > 0"))
"""),
    ("code", r"""
corp = multilingual["corpus_cost"].groupby("configuration").agg(
    corpus_encoding_seconds=("corpus_encoding_seconds", "sum"),
    embedding_bytes=("embedding_bytes", "sum"),
)
display(corp.round(3))
display(multilingual["model_cost"].round(3))
for kind, index, column in (
    ("query_encoding", ["model", "language"], "encoding_ms"),
    ("retrieval", ["configuration", "language"], "retrieval_ms"),
):
    groups = multilingual[f"{kind}_cost"].groupby(index)[column]
    display(groups.agg(median="median", p95=lambda s: s.quantile(.95)).round(3))
"""),
    ("code", r"""
examples_ml = multilingual["qualitative_top10_rankings"]
display(examples_ml[(examples_ml["rank"] == 1) & examples_ml["configuration"].str.endswith("/B")][
    ["configuration", "style", "query_text", "intended_topic", "entity_name", "similarity_score"]
])
print("Full ranked results, costs and paired comparisons:", multilingual_out)
"""),
]
