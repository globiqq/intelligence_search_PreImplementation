"""NB04 multilingual development evaluation over the original English catalog."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from sentence_transformers import SentenceTransformer

from globiq_search import config, evalset, loader, projections, release, textnorm
from globiq_search.benchmark import (
    METRIC_KEYS, Retriever, RunConfig, evaluate_run, qrels_index, run_split,
)

REPS = ("B", "C_lite", "D")
LANGUAGES = ("en", "ar", "mixed")
SEED = 20260101
BOOTSTRAPS = 4000
BATCH = 32
THREADS = 4
DEPTH = 100
MIN_PAIRED_QUERIES = 10
MIN_PAIRED_FAMILIES = 8


@dataclass(frozen=True)
class ModelSpec:
    repository: str
    revision: str
    license: str
    weights_sha256: str

    @property
    def prefixes(self):
        return ("query: ", "passage: ") if self.repository.startswith("intfloat/") else ("", "")


MODELS = {
    "minilm": ModelSpec(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "apache-2.0",
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    ),
    "e5": ModelSpec(
        "intfloat/e5-small-v2",
        "ffb93f3bd4047442299a41ebb6fa998a38507c52", "mit",
        "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1",
    ),
    "multilingual-e5-small": ModelSpec(
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3", "mit",
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    ),
    "multilingual-e5-base": ModelSpec(
        "intfloat/multilingual-e5-base",
        "d128750597153bb5987e10b1c3493a34e5a4502a", "mit",
        "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7",
    ),
}

# Owner-review examples; each target is a reading aid for the showcased intent.
DEMO = (
    ("D01", "Modern Standard Arabic", "بذور السمسم", "Sesame seeds"),
    ("D02", "Egyptian Arabic", "عايز طماطم في علب للطبخ", "Preserved or canned tomatoes"),
    ("D03", "Mixed-language", "عايز olive oil للطبخ", "Olive oil"),
    ("D04", "Arabic paraphrase", "جهاز أضعه على أذني لسماع الموسيقى", "Headphones or earphones"),
    ("D05", "Usage-based Arabic", "زيت لتزييت محركات الآلات", "Machinery lubricant"),
    ("D06", "Usage-based English", "a small brush for cleaning between teeth", "Interdental brush or toothbrush"),
    ("D07", "Mixed-language identifier", "عايز المنتج بكود 040900", "Product code 040900, natural honey"),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs():
    settings = config.load_config()
    data_root = config.resolve_data_root(settings)
    evaluation = config.artifact_dir("evaluation")
    lexical = config.artifact_dir("lexical")
    projection_dir = config.artifact_dir("projections")
    manifest = read_json(evaluation / "evaluation_manifest.json")
    fingerprint = manifest["dataset_fingerprint"]
    assert evalset.approval_state(evaluation, fingerprint)["approved"]
    # Access only the two development files. Manifest entries supply their original digests.
    input_hashes = {}
    for file in ("queries_dev.jsonl", "qrels_dev.jsonl"):
        path = evaluation / file
        input_hashes[file] = digest(path)
        assert input_hashes[file] == manifest["files"][file], file
    queries = config.read_jsonl(evaluation / "queries_dev.jsonl")
    qrels = config.read_jsonl(evaluation / "qrels_dev.jsonl")
    assert all(q["split"] == "dev" and not q.get("held_out_excluded") for q in queries)
    assert all(q["split"] == "dev" for q in qrels)
    assert len({q["query_id"] for q in queries}) == len(queries) == manifest["n_dev"]
    assert {q["language"] for q in queries} <= set(LANGUAGES)

    release_check = release.verify_release(data_root, settings)
    assert release_check["all_passed"]
    assert release_check["research_release_fingerprint"] == manifest["release_fingerprint"]
    pm = read_json(projection_dir / "projection_manifest.json")
    assert pm["projections"]["company"]["sha256"] == manifest["company_projection_sha256"]
    for entry in pm["projections"].values():
        assert digest(projection_dir / entry["file"]) == entry["sha256"]
    frozen_path = lexical / "frozen_lexical_config.json"
    frozen = read_json(frozen_path)
    frozen_hash = digest(frozen_path)
    assert frozen_hash == read_json(lexical / "nb03_run_record.json")["frozen_config_sha256"]
    assert frozen["dataset_fingerprint"] == fingerprint
    assert frozen["release_fingerprint"] == manifest["release_fingerprint"]
    assert frozen["projection_company_sha256"] == manifest["company_projection_sha256"]

    tables = loader.load_release_tables(data_root, settings)
    retriever = Retriever(
        projections.build_all_projections(tables, settings["documented_release_id"]),
        textnorm.NORMALIZATIONS,
    )
    for corpus in retriever.corpora.values():
        for rep in REPS:
            assert not corpus[f"text_{rep}"].str.contains("[\u0600-\u06ff]").any()
    provenance = {
        "dataset_fingerprint": fingerprint,
        "release_fingerprint": manifest["release_fingerprint"],
        "input_sha256": input_hashes,
        "projection_sha256": {grain: entry["sha256"] for grain, entry in pm["projections"].items()},
        "frozen_lexical_sha256": frozen_hash,
    }
    return queries, qrels, retriever, frozen, data_root, provenance


def encode(model, texts):
    vectors = model.encode(
        texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False,
    )
    assert vectors.dtype == np.float32 and np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    return vectors


def rank(ids, vectors, vector):
    scores = vectors @ vector
    order = np.argsort(-scores, kind="stable")[:DEPTH]
    return [(ids[index], float(scores[index])) for index in order]


class MemorySampler:
    """Sample absolute process RSS during each model run."""

    def __enter__(self):
        self.process = psutil.Process()
        self.baseline = self.peak = self.process.memory_info().rss
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def encode_queries(model, queries, prefix):
    # Warm the encoder and measure one-query calls, without batching across queries.
    encode(model, [prefix + queries[0]["text"]])
    timings = []
    for q in queries:
        started = perf_counter()
        vector = model.encode(
            [prefix + q["text"]], batch_size=1, normalize_embeddings=True, show_progress_bar=False,
        )[0]
        elapsed = (perf_counter() - started) * 1000
        assert vector.dtype == np.float32 and np.isfinite(vector).all()
        assert np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5)
        timings.append({
            "query_id": q["query_id"], "language": q["language"], "encoding_ms": elapsed,
        })
    vectors = {}
    # Keep the English batch boundaries identical to the original NB04 run.
    for language in LANGUAGES:
        group = [q for q in queries if q["language"] == language]
        if group:
            encoded = encode(model, [prefix + q["text"] for q in group])
            vectors.update((q["query_id"], vector)
                           for q, vector in zip(group, encoded, strict=True))
    return vectors, timings


def dense_runs(name, spec, retriever, queries):
    from huggingface_hub import hf_hub_download

    weight_path = Path(hf_hub_download(
        spec.repository, "model.safetensors", revision=spec.revision,
    ))
    assert digest(weight_path) == spec.weights_sha256, spec.repository
    query_prefix, doc_prefix = spec.prefixes
    runs, qualitative, corpus_costs, retrieval_costs = {}, {}, [], []
    with MemorySampler() as memory:
        start = perf_counter()
        model = SentenceTransformer(
            spec.repository, revision=spec.revision, device="cpu",
            trust_remote_code=False, model_kwargs={"use_safetensors": True},
        )
        load_seconds = perf_counter() - start
        assert model[1].pooling_mode == "mean"
        query_vectors, query_costs = encode_queries(model, queries, query_prefix)
        demo_vectors = encode(model, [query_prefix + row[2] for row in DEMO])
        metadata = {
            **vars(spec), "query_prefix": query_prefix, "document_prefix": doc_prefix,
            "pooling": "mean", "normalized": True,
            "max_seq_length": model.max_seq_length,
            "dimension": model.get_sentence_embedding_dimension(),
            "license_source": f"https://huggingface.co/{spec.repository}/blob/{spec.revision}/README.md",
            "weight_file_bytes": weight_path.stat().st_size,
        }
        for rep in REPS:
            configuration = f"{name}/{rep}"
            rankings = {}
            for grain, corpus in retriever.corpora.items():
                started = perf_counter()
                texts = [doc_prefix + text for text in corpus[f"text_{rep}"]]
                vectors = encode(model, texts)
                corpus_costs.append({
                    "configuration": configuration, "grain": grain, "entities": len(corpus),
                    "corpus_encoding_seconds": perf_counter() - started,
                    "embedding_bytes": vectors.nbytes,
                })
                ids = corpus["entity_id"].to_numpy()
                grain_queries = [q for q in queries if q["target_grain"] == grain]
                if grain_queries:
                    rank(ids, vectors, query_vectors[grain_queries[0]["query_id"]])
                for q in grain_queries:
                    qid = q["query_id"]
                    started = perf_counter()
                    rankings[qid] = rank(ids, vectors, query_vectors[qid])
                    retrieval_costs.append({
                        "configuration": configuration, "query_id": qid, "language": q["language"],
                        "grain": grain, "retrieval_ms": (perf_counter() - started) * 1000,
                    })
                if grain == "product":
                    qualitative[configuration] = {
                        demo[0]: rank(ids, vectors, vector)
                        for demo, vector in zip(DEMO, demo_vectors, strict=True)
                    }
            runs[configuration] = (RunConfig(name, rep, apply_filters=False), rankings)
            print(configuration, f"ranked {len(rankings)} development queries", flush=True)
        del model
    model_cost = {
        "model": name, "load_seconds": load_seconds,
        "rss_baseline_bytes": memory.baseline, "rss_peak_sampled_bytes": memory.peak,
        "rss_increase_bytes": memory.peak - memory.baseline,
        "weight_file_bytes": metadata["weight_file_bytes"], "dimension": metadata["dimension"],
    }
    return runs, qualitative, corpus_costs, retrieval_costs, query_costs, model_cost, metadata


def lexical_runs(retriever, frozen, queries):
    runs = {}
    for label in frozen["recommended_baselines_for_nb04"].values():
        saved = frozen["configs"][label]
        params = tuple((key, tuple(value) if isinstance(value, list) else value)
                       for key, value in saved["params"].items())
        cfg = RunConfig(
            saved["method"], saved["representation"], saved["norm"], saved["spell"],
            tuple(saved["weights"].items()), params, apply_filters=False,
        )
        runs[label] = (cfg, run_split(retriever, queries, cfg, k=DEPTH))
    return runs


def language_tables(per_query, names):
    rows, behavior = [], []
    for language in LANGUAGES:
        for name in names:
            part = per_query[(per_query["language"] == language) & (per_query["configuration"] == name)]
            eligible = part[part["expected_behavior"].eq("results") & part["has_relevant"]]
            rows.append({
                "language": language, "configuration": name, "n_queries": len(part),
                "n_eligible": len(eligible), "n_families": eligible["family"].nunique(),
                **eligible[METRIC_KEYS].mean().to_dict(),
            })
            for status in ("no_match", "clarification"):
                cases = part[part["expected_behavior"] == status]
                behavior.append({
                    "language": language, "configuration": name, "expected_behavior": status,
                    "n_queries": len(cases), "returned_candidates": int(cases["returned_any"].sum()),
                    "returned_rate": cases["returned_any"].mean(),
                })
    return pd.DataFrame(rows), pd.DataFrame(behavior)


def paired(per_query):
    results = []
    for language in LANGUAGES:
        data = per_query[
            per_query["language"].eq(language)
            & per_query["expected_behavior"].eq("results")
            & per_query["has_relevant"]
        ]
        scores = data.pivot(index=["query_id", "family"], columns="configuration", values="ndcg@10")
        sizes = scores.groupby(level="family").size().to_numpy()
        if len(scores) < MIN_PAIRED_QUERIES or len(sizes) < MIN_PAIRED_FAMILIES:
            continue
        assert scores.notna().all().all()
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(sizes), size=(BOOTSTRAPS, len(sizes)))
        denominators = sizes[draws].sum(axis=1)
        for a, b in combinations(scores.columns, 2):
            diff = scores[a] - scores[b]
            sums = diff.groupby(level="family").sum().to_numpy()
            bounds = np.percentile(sums[draws].sum(axis=1) / denominators, [2.5, 97.5])
            results.append({
                "language": language, "a": a, "b": b, "n_queries": len(scores),
                "n_families": len(sizes), "delta_ndcg_at_10": diff.mean(),
                "ci95_low": bounds[0], "ci95_high": bounds[1],
            })
    return pd.DataFrame(results)


def ranked_rows(runs, queries, corpora, judgments):
    lookups = {grain: corpus.set_index("entity_id").to_dict("index") for grain, corpus in corpora.items()}
    grades = qrels_index(judgments, "semantic")
    for name, (_, rankings) in runs.items():
        dense = "/" in name
        for q in queries:
            qid, grain = q["query_id"], q["target_grain"]
            for position, (entity_id, score) in enumerate(rankings[qid][:10], 1):
                doc = lookups[grain][entity_id]
                grade = grades.get(qid, {}).get(entity_id)
                yield {
                    "configuration": name, "query_id": qid, "language": q["language"],
                    "query_text": q["text"], "grain": grain, "expected_behavior": q["expected_behavior"],
                    "rank": position, "entity_id": entity_id, "entity_code": doc["entity_code"],
                    "entity_name": doc["name"], "english_product_description": doc["description"],
                    "score_type": "cosine" if dense else "lexical",
                    "score": score, "similarity_score": score if dense else None,
                    "semantic_grade": 0 if grade is None else grade,
                    "has_explicit_judgment": grade is not None,
                }


def demo_rows(qualitative, corpora):
    products = corpora["product"].set_index("entity_id").to_dict("index")
    for name, rankings in qualitative.items():
        for demo_id, style, query, intended in DEMO:
            for position, (entity_id, score) in enumerate(rankings[demo_id][:10], 1):
                doc = products[entity_id]
                yield {
                    "configuration": name, "demo_id": demo_id, "style": style,
                    "query_text": query, "intended_topic": intended, "rank": position,
                    "entity_id": entity_id, "entity_code": doc["entity_code"],
                    "entity_name": doc["name"], "english_product_description": doc["description"],
                    "similarity_score": score,
                }


def run(out: Path):
    """Run locally and export independent multilingual benchmark tables."""
    torch.set_num_threads(THREADS)
    queries, qrels, retriever, frozen, data_root, provenance = load_inputs()
    before = release.repo_file_hashes(data_root)
    runs = lexical_runs(retriever, frozen, queries)
    qualitative = {}
    costs = {kind: [] for kind in ("corpus", "retrieval", "query_encoding", "model")}
    model_metadata = {}
    for name, spec in MODELS.items():
        scored, demo, corpus, retrieval, query, model, metadata = dense_runs(
            name, spec, retriever, queries,
        )
        runs.update(scored)
        qualitative.update(demo)
        costs["corpus"].extend(corpus)
        costs["retrieval"].extend(retrieval)
        costs["query_encoding"].extend({"model": name, **row} for row in query)
        costs["model"].append(model)
        model_metadata[name] = metadata

    metrics = pd.concat([
        evaluate_run(rankings, queries, qrels, retriever, cfg, grade_mode="semantic")
        .assign(configuration=name)
        for name, (cfg, rankings) in runs.items()
    ], ignore_index=True)
    summary, behavior = language_tables(metrics, runs)
    english = pd.read_csv(config.artifact_dir("embeddings") / "dev_metrics.csv")
    reference = english[english["grade_mode"].eq("semantic")].set_index("configuration")
    observed = summary[summary["language"].eq("en")].set_index("configuration")
    metric_delta = (observed.loc[reference.index, METRIC_KEYS] - reference[METRIC_KEYS]).abs()
    assert metric_delta.max().max() < 1e-12, metric_delta.max()
    assert (observed.loc[reference.index, "n_eligible"] == reference["n"]).all()
    assert before == release.repo_file_hashes(data_root)
    for filename, original in provenance["input_sha256"].items():
        assert digest(config.artifact_dir("evaluation") / filename) == original

    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "dev_metrics_by_language": summary, "dev_per_query_metrics": metrics,
        "dev_behavior_by_language": behavior, "dev_semantic_paired_bootstrap": paired(metrics),
        "dev_top10_rankings": pd.DataFrame(ranked_rows(runs, queries, retriever.corpora, qrels)),
        "qualitative_top10_rankings": pd.DataFrame(demo_rows(qualitative, retriever.corpora)),
        **{f"{kind}_cost": pd.DataFrame(records) for kind, records in costs.items()},
    }
    for filename, frame in tables.items():
        frame.to_csv(out / f"{filename}.csv", index=False, encoding="utf-8")
    config.write_json(out / "multilingual_run_record.json", {
        **provenance, "split": "dev", "held_out_accessed": False,
        "query_counts": {language: sum(q["language"] == language for q in queries) for language in LANGUAGES},
        "judgments": len(qrels), "model_specs": model_metadata, "representations": list(REPS),
        "device": "cpu", "cpu_threads": THREADS, "batch_size": BATCH,
        "depth_for_metrics": DEPTH, "depth_exported": 10,
        "bootstrap_seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_min_queries": MIN_PAIRED_QUERIES, "bootstrap_min_families": MIN_PAIRED_FAMILIES,
        "packages": {p: version(p) for p in ("torch", "sentence-transformers", "transformers", "numpy", "pandas", "psutil")},
        "english_baseline_max_metric_delta": float(metric_delta.max().max()),
        "catalog_entities": {grain: len(corpus) for grain, corpus in retriever.corpora.items()},
    })
    return tables
