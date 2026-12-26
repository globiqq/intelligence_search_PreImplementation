"""NB03 final English-first run: scope, denominators, approval binding, frozen configuration, comparison with the Wave-1 baseline."""
import hashlib
import json

import pandas as pd
import pytest

from globiq_search import evalset as E
from globiq_search.config import ARTIFACTS

EVAL, LEX = ARTIFACTS / "evaluation", ARTIFACTS / "lexical"
pytestmark = pytest.mark.skipif(not (LEX / "nb03_run_record.json").exists(), reason="notebook 03 final run not executed")


def _json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_run_record_binds_dataset_approval_projection_and_frozen_config():
    rec, man = _json(LEX / "nb03_run_record.json"), _json(EVAL / "evaluation_manifest.json")
    assert rec["dataset_fingerprint"] == man["dataset_fingerprint"] == rec["approval_fingerprint"] and rec["parent_dataset_fingerprint"] == man["parent_dataset_fingerprint"]
    assert rec["projection_sha256"]["company"] == man["company_projection_sha256"]
    assert rec["frozen_config_sha256"] == hashlib.sha256((LEX / "frozen_lexical_config.json").read_bytes()).hexdigest()
    assert E.approval_state(EVAL, man["dataset_fingerprint"])["approved"] is True
    assert rec["held_out_scored"] is False and rec["held_out_excluded"] == ["Q011", "Q137"] and rec["grid_configurations"] == 312


def test_only_english_dev_queries_were_scored():
    frame = pd.read_csv(LEX / "dev_per_query_metrics.csv", encoding="utf-8-sig")
    queries = {q["query_id"]: q for n in ("queries_dev", "queries_test") for q in map(json.loads, (EVAL / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())}
    ids = set(frame.query_id)
    assert len(ids) == 100 and set(frame.split) == {"dev"} and set(frame.language) == {"en"}
    assert all(queries[i]["eval_scope"] == "english_core" and queries[i]["split"] == "dev" and not queries[i]["held_out_excluded"] for i in ids)
    assert not ids & {i for i, q in queries.items() if q["eval_scope"] != "english_core"} and not ids & {"Q011", "Q137"}


def test_metric_denominators_are_explicit_and_consistent():
    frame = pd.read_csv(LEX / "dev_per_query_metrics.csv", encoding="utf-8-sig")
    one = frame[frame.method == "bm25"]
    eligible = one[(one.expected_behavior == "results") & one.has_relevant]
    assert len(eligible) == 81 and (one.expected_behavior == "no_match").sum() == 12 and (one.expected_behavior == "clarification").sum() == 7
    final = pd.read_csv(LEX / "dev_metrics_final_configs.csv", index_col=0)
    assert set(final["n"]) == {81}
    sc = pd.read_csv(LEX / "dev_metrics_semantic_vs_commercial.csv")
    assert set(sc["n_eligible (denominator)"]) == {81} and set(sc["mode"]) == {"semantic (filters off, semantic grades)", "commercial (filters on, final grades)", "commercial grades, filters off"}


def test_semantic_and_commercial_numbers_are_reported_separately_and_differ_where_constraints_apply():
    sc = pd.read_csv(LEX / "dev_metrics_semantic_vs_commercial.csv").set_index(["method", "mode"])
    sem, com = sc.loc[("bm25", "semantic (filters off, semantic grades)")], sc.loc[("bm25", "commercial (filters on, final grades)")]
    assert sem["n_constrained"] == com["n_constrained"] > 0 and sem["ndcg@10 constrained only"] < com["ndcg@10 constrained only"]
    assert sc.loc[("bm25", "commercial grades, filters off"), "ndcg@10"] < com["ndcg@10"]            # ignoring constraints costs commercial quality


def test_frozen_configs_come_from_the_unchanged_wave1_grid_and_d_is_outside_it():
    frozen = _json(LEX / "frozen_lexical_config.json")
    assert {c["representation"] for k, c in frozen["configs"].items() if k != "exact"} <= {"B", "C_lite"}
    assert frozen["status"] == "frozen_before_held_out_evaluation" and "D evaluated outside the grid" in frozen["selection_grid"]
    d = pd.read_csv(LEX / "dev_metrics_representation_D.csv")
    assert set(d["method"]) == {"overlap", "word_tfidf", "bm25", "char_tfidf"} and d["rep"].str.startswith("D").sum() == 4
    assert set(frozen["recommended_baselines_for_nb04"]) == {"lexical_floor", "primary_lexical_baseline", "typo_aware_alternative", "identifier_lookup"}
    assert len(pd.read_csv(LEX / "tuning_grid_results_dev.csv")) == 312


def test_wave1_numbers_are_reproduced_before_they_are_compared():
    cmp_ = pd.read_csv(LEX / "dev_vs_baseline_v1.csv", index_col=0)
    assert (cmp_["v1 reported (stored)"] - cmp_["S1 v1 all-lang, v1 labels (reproduced)"]).abs().max() < 1e-9
    assert set(cmp_["n S1"]) == {91} and set(cmp_["n S2"]) == {77} and set(cmp_["n S4"]) == {81}
    assert cmp_["S4b final v2 English dev (re-selected config)"].notna().all()
    backup = LEX / "baseline_v1_provisional"
    assert _json(backup / "frozen_lexical_config.json")["dataset_fingerprint"] == _json(EVAL / "evaluation_manifest.json")["parent_dataset_fingerprint"]


def test_ranked_results_cover_only_scored_queries_and_every_method():
    rows = [json.loads(x) for x in (LEX / "dev_ranked_results_top10.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["query_id"] for r in rows}.isdisjoint({"Q011", "Q137"}) and {r["method"] for r in rows} == {"exact", "overlap", "word_tfidf", "bm25", "char_tfidf", "exact_then_bm25"}
    assert all(r["rank"] <= 10 for r in rows)


def test_representation_d_is_supported_by_the_lexical_rankers(projections):
    from globiq_search import textnorm
    from globiq_search.benchmark import Retriever, RunConfig
    retriever = Retriever(projections, textnorm.NORMALIZATIONS)
    result = retriever.search({"text": "frozen tuna", "target_grain": "product", "constraints": {}}, RunConfig("bm25", "D", "N1_basic", False, (), (("k1", 1.2), ("b", 0.75))), k=3)
    assert result and all(isinstance(score, float) for _, score in result)
