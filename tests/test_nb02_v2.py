"""NB02 v2 hardening: judgment corrections, pool review, boundary semantics, English scope, split clusters, metric policy, owner workflow."""
import copy
import hashlib
import json

import pandas as pd
import pytest

from globiq_search import evalset as E, metrics as M, pool_review as PR, query_bank as qb
from globiq_search.config import ARTIFACTS
from globiq_search.constraints import row_violations

EVAL = ARTIFACTS / "evaluation"


def _row(**kw):
    base = {"market_code": 10, "unit": "KG", "price_currency": "USD", "price_per_unit": "4.5000", "stock": "100", "moq": "10", "status": "active"}
    return pd.Series({**base, **kw})


# ---------------------------------------------------------------- boundary semantics (strict vs inclusive vs negation)
def test_price_boundary_inclusive_versus_strict():
    on_boundary = _row(price_per_unit="4.5000")
    assert row_violations(on_boundary, {"max_unit_price_usd": "4.5"}, "listing") == []                      # at most: inclusive
    assert row_violations(on_boundary, {"lt_unit_price_usd": "4.5"}, "listing") == ["lt_unit_price_usd"]     # below: strict
    assert row_violations(_row(price_per_unit="4.4999"), {"lt_unit_price_usd": "4.5"}, "listing") == []


def test_moq_and_stock_boundaries_and_negation():
    assert row_violations(_row(moq="10"), {"max_moq": 10}, "listing") == []
    assert row_violations(_row(moq="10"), {"lt_moq": 10}, "listing") == ["lt_moq"]
    assert row_violations(_row(stock="100"), {"min_stock": 100}, "listing") == []
    assert row_violations(_row(market_code=10), {"exclude_market_code": 10}, "listing") == ["exclude_market_code"]
    assert row_violations(_row(market_code=11), {"exclude_market_code": 10}, "listing") == []


def test_price_constraints_never_pass_on_non_usd_or_missing_price():
    assert row_violations(_row(price_currency="EUR"), {"max_unit_price_usd": "99"}, "listing") == ["max_unit_price_usd"]
    assert row_violations(_row(price_per_unit=None), {"lt_unit_price_usd": "99"}, "listing") == ["lt_unit_price_usd"]


def test_boundary_query_pair_differs_exactly_on_the_boundary_listing(drafted):
    queries, qrels = drafted
    inc = next(q for q in queries if q["text"].startswith("chocolate at most"))
    strict = next(q for q in queries if q["text"].startswith("chocolate below"))
    assert inc["constraints"]["max_unit_price_usd"] == strict["constraints"]["lt_unit_price_usd"]
    pos = lambda q: {r["entity_code"] for r in qrels if r["query_id"] == q["query_id"] and r["grade"] >= 2}
    assert len(pos(inc) - pos(strict)) >= 1 and pos(strict) <= pos(inc)


# ---------------------------------------------------------------- semantic relevance vs eligibility
def test_semantic_grade_survives_ineligibility_and_unverifiable_is_flagged(drafted):
    queries, qrels = drafted
    inel = [r for r in qrels if r["eligibility"] == "ineligible"]
    assert inel and all(r["grade"] == 0 and r["semantic_grade"] >= 1 and r["violated_constraints"] for r in inel)
    unsup = {q["query_id"] for q in queries if q["unsupported_constraints"]}
    pos = [r for r in qrels if r["grade"] >= 2 and r["query_id"] in unsup]
    assert pos and all(r["unverifiable_constraints"] for r in pos)
    assert not any(r["unverifiable_constraints"] for r in qrels if r["grade"] >= 2 and r["query_id"] not in unsup)


def test_negation_query_marks_excluded_market_ineligible(drafted):
    queries, qrels = drafted
    q = next(q for q in queries if q["query_type"] == "negation" and q["target_grain"] == "listing")
    rows = [r for r in qrels if r["query_id"] == q["query_id"]]
    assert any(r["eligibility"] == "ineligible" and r["violated_constraints"] == ["exclude_market_code"] for r in rows)
    assert any(r["grade"] >= 2 for r in rows)


# ---------------------------------------------------------------- the 239 flagged pairs
def test_all_239_pairs_resolved_and_none_left_unreviewed(projections):
    assert PR.TOTAL_PAIRS == 239 and len(PR.ADDED_MARGINAL) == 3
    assert E.audit_concept_coverage(projections["product"]).empty
    table = E.pool_resolution_table(projections["product"])
    assert (table.origin == "wave1_flagged").sum() == 239 and set(table.decision) == {"added_marginal", "explicit_irrelevant"}


def test_pool_review_rows_are_explicit_grade_zero_and_do_not_overlap_grades():
    for concept, pairs in PR.EXPLICIT_IRRELEVANT.items():
        assert not set(pairs) & set(qb.CONCEPTS[concept][2]), concept          # never both irrelevant and graded
    for (concept, code), (grade, _) in PR.ADDED_MARGINAL.items():
        assert qb.CONCEPTS[concept][2][code] == grade == 1


def test_explicit_irrelevant_rows_carry_their_kind(drafted):
    _, qrels = drafted
    kinds = {r["judgment_kind"] for r in qrels if r["basis"] == "pool_review"}
    assert kinds == {"explicit_irrelevant_pool_review"} and all(r["grade"] == 0 for r in qrels if r["basis"] == "pool_review")


def test_corrected_judgments_took_effect():
    g = lambda c, code: qb.CONCEPTS[c][2].get(code)
    assert g("tuna_frozen", "051191") is None and "051191" in qb.CONCEPTS["tuna_frozen"][3]
    assert g("poultry", "160239") == 1 and g("skincare", "330590") == 1
    assert [g("fasteners", c) for c in ("731815", "731816", "731822", "731824", "731829")] == [3, 3, 2, 2, 2]
    assert g("furniture_office", "940360") is None and "940360" in qb.CONCEPTS["furniture_office"][3]


# ---------------------------------------------------------------- canonical audit
def test_audit_against_canonical_passes_and_detects_tampering(drafted, tables):
    queries, qrels = drafted
    assert all(c["passed"] for c in E.audit_against_canonical(queries, qrels, tables))
    bad = copy.deepcopy(qrels)
    victim = next(r for r in bad if r["grain"] == "listing" and r["eligibility"] == "eligible")
    victim["eligibility"] = "ineligible"; victim["violated_constraints"] = ["max_moq"]; victim["grade"] = 0
    failed = {c["check"] for c in E.audit_against_canonical(queries, bad, tables) if not c["passed"]}
    assert "listing_eligibility_recomputed_from_canonical_equals_stored" in failed


# ---------------------------------------------------------------- English-first scope
def test_english_scope_preserves_non_english_queries_untouched(drafted):
    queries, _ = drafted
    en, other = [q for q in queries if q["eval_scope"] == "english_core"], [q for q in queries if q["eval_scope"] != "english_core"]
    assert all(q["language"] == "en" for q in en) and all(q["language"] in ("ar", "mixed") for q in other) and len(other) == 24
    base = {q["query_id"]: q for n in ("queries_dev", "queries_test") for q in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())}
    for q in other:
        assert q["text"] == base[q["query_id"]]["text"]                      # not translated, not edited
    cov = E.english_coverage(queries)
    assert cov["english_queries"] == len(en) and "arabic" not in cov["by_type"]


def test_existing_queries_keep_ids_text_and_only_documented_splits_move(drafted):
    queries, _ = drafted
    base = {q["query_id"]: q for n in ("queries_dev", "queries_test") for q in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())}
    assert len(base) == 159
    for q in queries[:159]:
        assert q["query_id"] in base and q["text"] == base[q["query_id"]]["text"] and q["family"] == base[q["query_id"]]["family"]
    moved = sorted(q["query_id"] for q in queries[:159] if q["split"] != base[q["query_id"]]["split"])
    assert moved == ["Q011", "Q131", "Q137", "Q140"]


def test_baseline_v1_is_frozen():
    stats = json.loads((EVAL / "baseline_v1" / "baseline_stats.json").read_text(encoding="utf-8"))
    for name, digest in stats["files_sha256"].items():
        assert hashlib.sha256((EVAL / "baseline_v1" / name).read_bytes()).hexdigest() == digest, name


# ---------------------------------------------------------------- split clusters
def test_no_semantic_cluster_spans_both_splits(drafted):
    queries, qrels = drafted
    clusters = E.family_clusters(queries, qrels)
    assert all(len({q["split"] for q in queries if clusters[q["family"]] == c}) == 1 for c in set(clusters.values()))


def test_cluster_leak_is_detected_when_two_overlapping_families_split(drafted, projections):
    queries, qrels = copy.deepcopy(drafted[0]), copy.deepcopy(drafted[1])
    for q in queries:
        if q["family"] == "amb_oil":
            q["split"] = "test" if q["split"] == "dev" else "dev"
    failed = {c["check"] for c in E.validate_dataset(queries, qrels, projections) if not c["passed"]}
    assert "no_semantic_cluster_spans_both_splits" in failed


def test_pins_are_respected_when_no_cluster_conflicts():
    qs = [{"query_id": "a", "family": "f1", "concept": "c1", "target_grain": "product", "query_type": "keyword"},
          {"query_id": "b", "family": "f2", "concept": "c2", "target_grain": "product", "query_type": "keyword"}]
    rows = [{"query_id": "a", "grade": 3, "grain": "product", "entity_code": "111111"}, {"query_id": "b", "grade": 3, "grain": "product", "entity_code": "222222"}]
    corr = E.assign_splits(qs, rows, seed=1, pinned_family_splits={"f1": "test", "f2": "dev"})
    assert corr == [] and [q["split"] for q in qs] == ["test", "dev"]
    rows[1]["entity_code"] = "111111"                                          # now both families share a relevant product
    corr = E.assign_splits(qs, rows, seed=1, pinned_family_splits={"f1": "test", "f2": "dev"})
    assert len(corr) == 1 and qs[0]["split"] == qs[1]["split"]


# ---------------------------------------------------------------- metric policy
def test_query_kind_and_undefined_metrics_for_marginal_only_and_no_relevant():
    r = M.evaluate_ranking(["X", "Y"], {"X": 1, "Y": 0}, ks=(2,))
    assert r["query_kind"] == "marginal_only" and r["ndcg@2"] is None and r["r@2"] is None and not r["has_relevant"]
    assert M.query_kind({"Y": 0}) == "no_relevant" and M.query_kind({"A": 2}) == "relevant"
    ok = M.evaluate_ranking(["A", "B"], {"A": 3, "B": 1}, ks=(2,))
    assert ok["query_kind"] == "relevant" and ok["ndcg@2"] is not None
    assert M.judged_distractor_at_k(["X", "Z", "Y"], {"X": 1, "Y": 0}, 3) == pytest.approx(2 / 3)


def test_marginal_only_and_no_match_queries_coincide(drafted):
    queries, qrels = drafted
    kinds = {}
    for q in queries:
        kinds[q["query_id"]] = M.query_kind({r["entity_id"]: r["grade"] for r in qrels if r["query_id"] == q["query_id"]})
    for q in queries:
        assert (kinds[q["query_id"]] == "relevant") == (q["expected_behavior"] != "no_match"), q["query_id"]


# ---------------------------------------------------------------- owner workflow
def test_owner_corrections_never_mutate_originals_and_void_the_fingerprint(drafted):
    queries, qrels = drafted
    target = next(r for r in qrels if r["grain"] == "product" and r["grade"] == 3)
    new, log = E.apply_owner_corrections(qrels, [{"query_id": target["query_id"], "entity_id": target["entity_id"], "owner_grade": 1, "owner_comment": "marginal"}], owner="owner")
    changed = next(r for r in new if r["query_id"] == target["query_id"] and r["entity_id"] == target["entity_id"])
    assert changed["grade"] == 1 and changed["owner_decision"]["previous_grade"] == 3 and target["grade"] == 3 and target["owner_decision"] is None
    assert changed["judgment_status"] == "provisional_generated" and log[0]["from"] == 3
    assert E.dataset_fingerprint(queries, new, "x") != E.dataset_fingerprint(queries, qrels, "x")
    with pytest.raises(KeyError):
        E.apply_owner_corrections(qrels, [{"query_id": "Q999", "entity_id": "nope", "owner_grade": 1}], owner="o")
    with pytest.raises(ValueError):
        E.apply_owner_corrections(qrels, [{"query_id": target["query_id"], "entity_id": target["entity_id"], "owner_grade": 7}], owner="o")


# ---------------------------------------------------------------- artifacts on disk
def test_shipped_evaluation_artifacts_are_the_v2_dataset(drafted, config):
    queries, qrels = drafted
    manifest = json.loads((EVAL / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_version"] == E.DATASET_VERSION and manifest["n_queries"] == len(queries) and manifest["n_qrels"] == len(qrels)
    assert manifest["parent_dataset_fingerprint"].startswith("sha256:") and manifest["owner_approved"] is False
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((EVAL / name).read_bytes()).hexdigest() == digest, name
        assert b"\r" not in (EVAL / name).read_bytes()
    disk = [json.loads(line) for n in ("queries_dev", "queries_test") for line in (EVAL / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(disk, key=lambda q: q["query_id"]) == sorted(queries, key=lambda q: q["query_id"])
    compat = json.loads((EVAL / "nb03_compatibility.json").read_text(encoding="utf-8"))
    assert compat["status"] == "STALE" and compat["nb03_input_dataset_fingerprint"] == json.loads((EVAL / "baseline_v1" / "baseline_stats.json").read_text(encoding="utf-8"))["dataset_fingerprint"]


# ---------------------------------------------------------------- final-review checks
def test_dev_change_categories_partition_the_union_exactly_once(drafted):
    queries, qrels = drafted
    base_q = [q for n in ("queries_dev", "queries_test") for q in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())]
    base_r = [r for n in ("qrels_dev", "qrels_test") for r in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())]
    cats = E.dev_change_categories(base_q, base_r, queries, qrels)
    v1 = {q["query_id"] for q in base_q if q["split"] == "dev"}
    v2 = {q["query_id"] for q in queries if q["split"] == "dev"}
    assert set(cats) == v1 | v2 and len(v1) == 110 and len(v2) == 115
    assert pd.Series(cats).value_counts().sum() == len(v1 | v2) == 117                      # every query counted exactly once
    by = pd.Series(cats).value_counts().to_dict()
    assert by["A_moved_out_of_dev"] == 2 and by["B_moved_into_dev"] == 2 and by["C_new_in_dev"] == 5
    assert sum(1 for i in cats if i in v1) == 110 and sum(1 for i in cats if i in v2) == 115
    compat = json.loads((EVAL / "nb03_compatibility.json").read_text(encoding="utf-8"))
    assert compat["dev_change_categories_mutually_exclusive"] == {k: by.get(k, 0) for k in E.DEV_CATEGORIES}


def test_english_only_metrics_exclude_every_deferred_query():
    from globiq_search import benchmark as B
    frame = pd.DataFrame({"query_id": ["E1", "E2", "A1", "A2"], "language": ["en", "en", "ar", "mixed"], "eval_scope": ["english_core", "english_core", "deferred_non_english", "deferred_non_english"],
                          "expected_behavior": ["results", "no_match", "results", "no_match"], "has_relevant": [True, False, True, False], "query_type": ["keyword", "no_match", "arabic", "no_match"],
                          "returned_any": [True, True, True, True], **{k: [1.0, 0.0, 0.0, 0.0] for k in B.METRIC_KEYS}})
    assert list(B.eligible(frame).query_id) == ["E1"] and list(B.eligible(frame, english_only=False).query_id) == ["E1", "A1"]
    assert B.summarize(frame).iloc[0]["n"] == 1 and "arabic" not in set(B.summarize(frame, by=["query_type"]).query_type)
    assert B.no_match_report(frame)["n_no_match"] == 1 and B.no_match_report(frame, english_only=False)["n_no_match"] == 2
    assert list(B.eligible(frame.drop(columns="eval_scope")).query_id) == ["E1"]            # pre-v2 frames fall back to language == 'en'


def test_real_evaluate_run_records_scope_and_never_averages_deferred_queries(projections, drafted):
    from globiq_search import benchmark as B, textnorm
    queries, qrels = drafted
    dev = [q for q in queries if q["split"] == "dev"]                                     # development queries only (no held-out scoring)
    retriever = B.Retriever(projections, textnorm.NORMALIZATIONS)
    cfg = B.RunConfig("exact", "B", "N1_basic", False, (("name", 1.0),), (), True)
    frame = B.evaluate_run(B.run_split(retriever, dev, cfg), dev, qrels, retriever, cfg)
    deferred = {q["query_id"] for q in queries if q["eval_scope"] != "english_core"}
    assert set(frame[frame.eval_scope != "english_core"].query_id) == deferred & set(frame.query_id) and deferred & set(frame.query_id)
    assert not set(B.eligible(frame).query_id) & deferred and set(B.eligible(frame, english_only=False).query_id) & deferred


def test_semantic_eligibility_and_unsupported_are_three_separate_fields(drafted):
    queries, qrels = drafted
    from globiq_search.constraints import SUPPORTED_BY_GRAIN
    supported = set().union(*SUPPORTED_BY_GRAIN.values())
    assert {k for r in qrels for k in r["violated_constraints"]} <= supported                  # unsupported requirements never become violations
    assert all(r["semantic_grade"] > 0 for r in qrels if r["eligibility"] == "ineligible")
    free_text = {u for q in queries for u in q["unsupported_constraints"] if "=" not in u}
    assert free_text and not any(u in r["violated_constraints"] for r in qrels for u in free_text)


def test_final_review_summary_matches_the_manifest_fingerprint(drafted):
    summary = json.loads((EVAL / "final_review_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset_fingerprint"] == json.loads((EVAL / "evaluation_manifest.json").read_text(encoding="utf-8"))["dataset_fingerprint"]


# ---------------------------------------------------------------- closure actions
def test_held_out_exclusion_flags_exactly_q011_q137_and_preserves_them(drafted):
    queries, qrels = drafted
    flagged = {q["query_id"] for q in queries if q["held_out_excluded"]}
    assert flagged == {"Q011", "Q137"} and all(q["split"] == "test" and q["held_out_exclusion_reason"] for q in queries if q["held_out_excluded"])
    base_q = {q["query_id"]: q for n in ("queries_dev", "queries_test") for q in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())}
    base_r = [r for n in ("qrels_dev", "qrels_test") for r in map(json.loads, (EVAL / "baseline_v1" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())]
    for i in flagged:
        for k in ("text", "constraints", "target_grain", "query_type", "expected_behavior", "family", "concept"):
            assert queries[int(i[1:]) - 1][k] == base_q[i][k], (i, k)
        old = sorted((r["entity_id"], r["grade"]) for r in base_r if r["query_id"] == i)
        assert old == sorted((r["entity_id"], r["grade"]) for r in qrels if r["query_id"] == i)
    cov = E.english_coverage(queries)
    assert cov["by_split"]["test"] == 45 and cov["by_split_independent"]["test"] == 43 and cov["held_out_excluded"] == ["Q011", "Q137"]


def test_held_out_excluded_queries_are_dropped_from_every_metric_view_and_never_tune_or_score(tmp_path):
    from globiq_search import benchmark as B
    frame = pd.DataFrame({"query_id": ["T1", "T2"], "language": ["en", "en"], "eval_scope": ["english_core"] * 2, "held_out_excluded": [False, True], "expected_behavior": ["results", "results"],
                          "has_relevant": [True, True], "query_type": ["keyword", "exact_code"], "returned_any": [True, True], **{k: [1.0, 0.0] for k in B.METRIC_KEYS}})
    assert list(B.eligible(frame).query_id) == ["T1"] and list(B.eligible(frame, english_only=False).query_id) == ["T1"] and B.summarize(frame).iloc[0]["n"] == 1
    with pytest.raises(AssertionError):
        B.tune_on_dev(None, [{"query_id": "Q011", "split": "dev", "held_out_excluded": True}], [], [])
    with pytest.raises(AssertionError):
        B.tune_on_dev(None, [{"query_id": "Qx", "split": "test", "held_out_excluded": False}], [], [])
    with pytest.raises(E.HeldOutNotApproved):
        B.score_held_out(None, [], [], None, tmp_path, "sha256:x")                      # no approval.json -> nothing is scored


def test_english_dev_reconciliation_100_to_81_with_exclusion_reasons(drafted):
    queries, qrels = drafted
    rec = E.english_dev_reconciliation(queries, qrels, "dev")
    assert rec["english_queries"] == 100 and rec["eligible"] == 81 and sum(rec["reasons"].values()) == 100
    assert rec["reasons"]["metric-eligible"] == 81 and sum(v for k, v in rec["reasons"].items() if k != "metric-eligible") == 19
    assert set(rec["denominators"].values()) == {81} and rec["eligible_by_grain"] == {"product": 56, "company": 9, "listing": 16}
    test = E.english_dev_reconciliation(queries, qrels, "test")
    assert test["english_queries"] == 45 and test["reasons"]["held_out_excluded"] == 2 and test["eligible"] == 39


def test_q164_keeps_semantic_grade_and_semantic_mode_ignores_commercial_eligibility(drafted):
    from globiq_search import benchmark as B
    _, qrels = drafted
    row = next(r for r in qrels if r["query_id"] == "Q164" and r["entity_code"] == "LST-000220")
    assert (row["grade"], row["semantic_grade"], row["eligibility"], row["violated_constraints"]) == (0, 2, "ineligible", ["lt_unit_price_usd"])
    assert B.effective_grade(row, "commercial") == 0 and B.effective_grade(row, "semantic") == 2
    sem, com = B.qrels_index(qrels, "semantic")["Q164"], B.qrels_index(qrels, "commercial")["Q164"]
    assert sum(g >= 2 for g in sem.values()) > sum(g >= 2 for g in com.values())
    inactive = next(r for r in qrels if r["eligibility"] == "out_of_scope_inactive")
    assert B.effective_grade(inactive, "semantic") == 0                                    # catalog visibility still applies in semantic mode
    with pytest.raises(ValueError):
        B.effective_grade(row, "other")


def test_evaluate_run_semantic_mode_scores_with_semantic_grades(projections, drafted):
    from globiq_search import benchmark as B, textnorm
    queries, qrels = drafted
    q164 = [q for q in queries if q["query_id"] == "Q164"]
    retriever = B.Retriever(projections, textnorm.NORMALIZATIONS)
    cfg = B.RunConfig("exact", "B", "N1_basic", False, (("name", 1.0),), (), False)
    run = B.run_split(retriever, q164, cfg)
    com = B.evaluate_run(run, q164, qrels, retriever, cfg, grade_mode="commercial").iloc[0]
    sem = B.evaluate_run(run, q164, qrels, retriever, cfg, grade_mode="semantic").iloc[0]
    assert sem["n_relevant_in_scope"] > com["n_relevant_in_scope"] and sem["grade_mode"] == "semantic" and com["grade_mode"] == "commercial"


def test_sensitivity_variant_is_optional_and_does_not_touch_the_baseline(drafted):
    queries, qrels = drafted
    before = json.dumps(qrels, sort_keys=True)
    variant = E.sensitivity_grade1_qrels(queries, qrels)
    assert json.dumps(qrels, sort_keys=True) == before
    changed = [(a, b) for a, b in zip(qrels, variant) if a["grade"] != b["grade"]]
    assert changed and all(a["grade"] == 0 and b["grade"] == 1 and b["judgment_kind"] == "marginal" for a, b in changed)
    assert all(a["basis"] == "pool_review" for a, _ in changed) and {q["split"] for q in queries if q["query_id"] in {a["query_id"] for a, _ in changed}} == {"test"}
    assert E.dataset_fingerprint(queries, variant, "x") != E.dataset_fingerprint(queries, qrels, "x")


def test_nb02_compatibility_record_is_historical_and_approval_is_bound_to_the_fingerprint(drafted):
    """nb03_compatibility.json documents the state when NB02 v2 was built (NB03 results then bound to v1). NB03 has since been re-run on the approved
    fingerprint (see test_nb03_final_run.py); approval.json, if present, must be bound to exactly the current fingerprint."""
    manifest = json.loads((EVAL / "evaluation_manifest.json").read_text(encoding="utf-8"))
    compat = json.loads((EVAL / "nb03_compatibility.json").read_text(encoding="utf-8"))
    assert compat["status"] == "STALE" and compat["current_dataset_fingerprint"] == manifest["dataset_fingerprint"]
    approval = EVAL / "approval.json"
    if approval.exists():
        assert E.approval_state(EVAL, manifest["dataset_fingerprint"])["approved"] is True
