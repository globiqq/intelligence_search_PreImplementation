"""NB02 v2 final owner-review checks (read-only on the data; writes only review artifacts; never scores test queries,
never re-runs NB03, never creates approval.json).

Run from the workspace root:  python -X utf8 tools/nb02_final_checks.py
Outputs: artifacts/evaluation/final_review_summary.json, artifacts/evaluation/final_review_sample30.csv, reports/NB02_OWNER_REVIEW.md
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from globiq_search import benchmark as B, config as cfgmod, evalset as E, loader, release, textnorm
from globiq_search import projections as P, query_bank as qb

EVAL = cfgmod.ARTIFACTS / "evaluation"
LEX = cfgmod.ARTIFACTS / "lexical"
C = cfgmod.load_config()
ROOT = cfgmod.resolve_data_root(C)
BEFORE = release.repo_file_hashes(ROOT)
T = loader.load_release_tables(ROOT, C)
QUERIES, QRELS, SPLIT_CORR, PRO = E.build_v2(T, C["documented_release_id"], seed=C["seed"], test_fraction=C["split"]["test_fraction"], baseline_dir=EVAL / "baseline_v1")
rd = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
BQ = rd(EVAL / "baseline_v1/queries_dev.jsonl") + rd(EVAL / "baseline_v1/queries_test.jsonl")
BR = rd(EVAL / "baseline_v1/qrels_dev.jsonl") + rd(EVAL / "baseline_v1/qrels_test.jsonl")
MAN = json.loads((EVAL / "evaluation_manifest.json").read_text(encoding="utf-8"))
REL_FP = json.loads((cfgmod.ARTIFACTS / "release/release_fingerprint.json").read_text(encoding="utf-8"))["research_release_fingerprint"]
FP = E.dataset_fingerprint(QUERIES, QRELS, REL_FP)
assert FP == MAN["dataset_fingerprint"], "shipped manifest does not match the rebuilt dataset"
out: dict = {"dataset_fingerprint": FP, "dataset_version": E.DATASET_VERSION, "parent_fingerprint": MAN["parent_dataset_fingerprint"]}

# ============================================================== 1. NB03 impact: mutually exclusive categories
bq = {q["query_id"]: q for q in BQ}
nq = {q["query_id"]: q for q in QUERIES}
v1dev, v2dev = {i for i, q in bq.items() if q["split"] == "dev"}, {i for i, q in nq.items() if q["split"] == "dev"}
defn = lambda q: json.dumps({k: q[k] for k in ("text", "constraints", "target_grain", "query_type", "expected_behavior", "unsupported_constraints")}, sort_keys=True)


def positives(rows, qid):
    return {r["entity_id"]: r["grade"] for r in rows if r["query_id"] == qid and r["grade"] > 0}


def all_rows(rows, qid):
    return {r["entity_id"]: r["grade"] for r in rows if r["query_id"] == qid}


cat = E.dev_change_categories(BQ, BR, QUERIES, QRELS)
cnt = Counter(cat.values())
union = len(cat)
assert sum(cnt.values()) == union == len(v1dev | v2dev)
on_v1 = Counter(c for q, c in cat.items() if q in v1dev)
on_v2 = Counter(c for q, c in cat.items() if q in v2dev)
out["nb03_reconciliation"] = {
    "explanation": "The earlier '33 changed + 84 unchanged = 117' counted the UNION of v1-dev (110) and v2-dev (115) queries (117 distinct ids), not the 110 v1 dev queries; "
                   "'changed' mixed moved, new, re-keyed and judgment-changed queries.",
    "union_dev_v1_or_v2": union, "v1_dev_queries": len(v1dev), "v2_dev_queries": len(v2dev), "v1_and_v2_dev": len(v1dev & v2dev),
    "categories_exclusive_over_union": dict(sorted(cnt.items())), "view_of_v1_dev_110": dict(sorted(on_v1.items())), "view_of_v2_dev_115": dict(sorted(on_v2.items())),
    "ids": {k: sorted(q for q, c in cat.items() if c == k) for k in sorted(cnt) if not k.startswith("G_") and not k.startswith("F_")},
    "queries_whose_nb03_metrics_could_differ_on_a_rerun": sum(v for k, v in cnt.items() if k[0] in "ABCDE"),
    "queries_metric_neutral_or_unchanged": sum(v for k, v in cnt.items() if k[0] in "FG"),
}
assert on_v1.total() == 110 and on_v2.total() == 115

# ============================================================== 2. concept-stratified sample of 30 of the 191 generic-word exclusions
pool = E.pool_resolution_table(PRO["product"])
generic = pool[(pool.origin == "wave1_flagged") & pool.rationale.str.startswith("Shares only the generic word")].copy()
sizes = generic.groupby("concept").size()
quota = {k: 30 * n / len(generic) for k, n in sizes.items()}
alloc = {k: max(1, math.floor(q)) for k, q in quota.items()}
left = 30 - sum(alloc.values())
for k in sorted(quota, key=lambda k: (-(quota[k] - math.floor(quota[k])), k)):
    if left <= 0:
        break
    if alloc[k] < sizes[k]:
        alloc[k] += 1
        left -= 1
desc = dict(zip(PRO["product"].entity_code, PRO["product"].description))
canon_desc = dict(zip(T["products"]["source_product_code"], T["products"]["reference_description"]))
assert all(desc[c] == canon_desc[c] for c in desc)                    # the projection text IS the canonical reference description
rows = []
for k in sorted(alloc):
    sub = generic[generic.concept == k].copy()
    sub["h"] = sub.product_code.map(lambda p: hashlib.sha256(f"{k}|{p}".encode()).hexdigest())
    rows += sub.sort_values("h").head(alloc[k]).to_dict("records")
# manual verdicts, written after reading each canonical description (see NB02_OWNER_REVIEW.md)
BORDERLINE = {
    ("furniture_bedroom", "442090"): "description includes 'wooden articles of furniture not falling in chapter 94' - furniture-like wooden articles; bedroom furniture itself is 940350. Irrelevant is defensible; marginal (1) is arguable.",
    ("furniture_office", "442090"): "same product as above for 'wooden office furniture' (940330): arguable marginal (1).",
    ("wood_articles", "450490"): "agglomerated cork articles: cork is not wood, but is the nearest plant-material neighbour of 'wooden articles' (HS chapter 45); arguable marginal (1).",
}
sample = pd.DataFrame([{"concept": r["concept"], "concept_label": r["label"], "product_code": r["product_code"], "heading": r["heading"], "canonical_description": canon_desc[r["product_code"]],
                        "stored_judgment": "explicit_irrelevant (grade 0)", "reviewer_verdict": "questionable (borderline)" if (r["concept"], r["product_code"]) in BORDERLINE else "confirmed irrelevant",
                        "reviewer_note": BORDERLINE.get((r["concept"], r["product_code"]), "unrelated product; shares only a generic word")} for r in rows])
sample.to_csv(EVAL / "final_review_sample30.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
out["generic_sample"] = {"population": len(generic), "concepts": int(sizes.size), "sample_size": len(sample), "allocation": alloc, "method": "largest-remainder proportional allocation (min 1 per concept), then SHA-256(concept|product) order within a concept",
                         "confirmed_irrelevant": int((sample.reviewer_verdict == "confirmed irrelevant").sum()), "questionable": sample[sample.reviewer_verdict != "confirmed irrelevant"][["concept", "product_code", "reviewer_note"]].to_dict("records"),
                         "clearly_wrong": 0}

# ============================================================== 3. held-out contamination audit of dev -> test migrations
moved = [q["query_id"] for q in QUERIES if q["query_id"] in bq and bq[q["query_id"]]["split"] == "dev" and q["split"] == "test"]
pq = pd.read_csv(LEX / "dev_per_query_metrics.csv", encoding="utf-8-sig")
ea = pd.read_csv(LEX / "error_analysis_dev.csv", encoding="utf-8-sig")
ranked = rd(LEX / "dev_ranked_results_top10.jsonl")
grid = pd.read_csv(LEX / "tuning_grid_results_dev.csv", encoding="utf-8-sig")
elig = B.eligible(pq.assign(eval_scope=pq.language.map(lambda x: "english_core" if x == "en" else "deferred_non_english")), english_only=False)
n_elig = elig.query_id.nunique()
top = grid.sort_values("ndcg@10", ascending=False).groupby("method").head(2).groupby("method")["ndcg@10"].agg(lambda s: s.iloc[0] - s.iloc[1])
contam = []
for qid in moved:
    contam.append({"query_id": qid, "text": nq[qid]["text"], "v1_split": "dev", "v2_split": "test", "family": nq[qid]["family"],
                   "used_in_nb03_tuning_average": bool(qid in set(elig.query_id)), "scored_in_nb03_runs": int((pq.query_id == qid).sum()),
                   "in_top10_ranked_results_file": int(sum(r["query_id"] == qid for r in ranked)), "inspected_in_error_analysis": bool(qid in set(ea.query_id)),
                   "error_analysis_cause": ea[ea.query_id == qid]["cause"].tolist()})
into_dev = [q["query_id"] for q in QUERIES if q["query_id"] in bq and bq[q["query_id"]]["split"] == "test" and q["split"] == "dev"]
out["held_out_contamination"] = {
    "dev_to_test_migrations": contam, "test_to_dev_migrations": into_dev,
    "test_to_dev_were_ever_scored_by_nb03": bool(pq.query_id.isin(into_dev).any() or any(r["query_id"] in into_dev for r in ranked)),
    "nb03_eligible_dev_queries_in_tuning_average": int(n_elig),
    "max_effect_of_one_query_on_a_config_mean": round(1 / (n_elig - 1), 4),
    "gap_between_best_and_second_best_config_per_method_(ndcg@10)": {k: round(float(v), 4) for k, v in top.items()},
    "finding": "CONTAMINATED: two v1-dev queries now sit in the held-out test split. Q011 (exact listing-code lookup) was one of the dev queries averaged for NB03 tuning selection; "
               "Q137 ('wood', ambiguous, expected clarification) is excluded from the tuning average but was scored and appeared in the dev error analysis (the author inspected its failure). "
               "The two test->dev moves (Q131, Q140) were never scored or inspected by NB03, so moving them into dev contaminates nothing (it only shrinks the clean test set).",
    "tuning_influence": "bounded, not zero: dropping one query changes any config's dev mean by at most 1/(N-1); per-method best-vs-second-best gaps are given above. Whether Q011 changed a winner cannot be shown without re-running the 312-configuration grid, which is not permitted before owner approval.",
    "correction_applied": "Q011 and Q137 carry held_out_excluded = true (definitions, judgments and split label preserved for lineage); they are removed from independent test metrics and from configuration selection.",
    "flagged": sorted(q["query_id"] for q in QUERIES if q.get("held_out_excluded")),
    "independent_test_queries": {"all": int(sum(q["split"] == "test" and not q.get("held_out_excluded") for q in QUERIES)), "english_core": int(sum(q["split"] == "test" and q["eval_scope"] == "english_core" and not q.get("held_out_excluded") for q in QUERIES))},
}

# ============================================================== 4. semantic relevance / eligibility / unsupported constraints are separate
qm = {q["query_id"]: q for q in QUERIES}
R = pd.DataFrame(QRELS)
unsupported_keys = {u.split("=")[0] for q in QUERIES for u in q["unsupported_constraints"] if "=" in u}
free_text_unsupported = {u for q in QUERIES for u in q["unsupported_constraints"] if "=" not in u}
viol_keys = {k for v in R.violated_constraints for k in v}
supported_all = set().union(*E.SUPPORTED_BY_GRAIN.values())
checks = {
    "grade_equals_semantic_grade_iff_eligible_or_not_applicable": bool(((R.grade == R.semantic_grade) == R.eligibility.isin(["eligible", "not_applicable"]) | ((R.grade == 0) & (R.semantic_grade == 0))).all()),
    "ineligible_rows_keep_positive_semantic_grade": bool((R[R.eligibility == "ineligible"].semantic_grade > 0).all()),
    "violated_constraints_only_name_supported_keys": viol_keys <= supported_all,
    "no_free_text_unsupported_requirement_ever_appears_as_a_violation": not (free_text_unsupported & viol_keys),
    "unverifiable_flag_only_on_positive_rows_of_queries_with_unsupported_requirements": bool(all(bool(r.unverifiable_constraints) == bool(qm[r.query_id]["unsupported_constraints"]) for r in R[R.grade >= 2].itertuples())
                                                                                              and not R[R.grade < 2].unverifiable_constraints.map(bool).any()),
    "unsupported_only_queries_are_judged_on_semantics_alone": bool(all(set(R[R.query_id == q["query_id"]].eligibility) <= {"eligible", "not_applicable", "out_of_scope_inactive"} for q in QUERIES if q["constraint_support"] == "unsupported_only")),
    "independent_canonical_audit_passes": all(c["passed"] for c in E.audit_against_canonical(QUERIES, QRELS, T)),
}
assert all(checks.values()), checks
ex_unsup = next(q for q in QUERIES if q["constraint_support"] == "unsupported_only" and q["target_grain"] == "listing")
ex_part = [q for q in QUERIES if q["constraint_support"] == "partially_supported"]
q164 = R[(R.query_id == "Q164") & (R.entity_code == "LST-000220")].iloc[0]
assert q164.grade == 0 and q164.semantic_grade == 2 and q164.eligibility == "ineligible" and list(q164.violated_constraints) == ["lt_unit_price_usd"]
com, sem_ = B.qrels_index(QRELS, "commercial")["Q164"], B.qrels_index(QRELS, "semantic")["Q164"]
assert com[q164.entity_id] == 0 and sem_[q164.entity_id] == 2
out["closure"] = {
    "held_out_excluded": sorted(q["query_id"] for q in QUERIES if q.get("held_out_excluded")), "english_independent_test_queries": int(sum(q["split"] == "test" and q["eval_scope"] == "english_core" and not q.get("held_out_excluded") for q in QUERIES)),
    "english_dev_reconciliation": E.english_dev_reconciliation(QUERIES, QRELS, "dev"), "english_test_reconciliation_labels_only": E.english_dev_reconciliation(QUERIES, QRELS, "test"),
    "q164_listing_LST-000220": {"effective_commercial_grade": int(q164.grade), "semantic_grade": int(q164.semantic_grade), "eligibility": q164.eligibility, "violated": list(q164.violated_constraints),
                                 "relevant_items_commercial_mode": int(sum(g >= 2 for g in com.values())), "relevant_items_semantic_mode": int(sum(g >= 2 for g in sem_.values()))},
    "sensitivity_grade1_candidates": [{"concept": c, "product": p_, "baseline_grade": 0, "queries": sorted(q["query_id"] for q in QUERIES if q["concept"] == c)} for (c, p_) in sorted(__import__("globiq_search.pool_review", fromlist=["x"]).SENSITIVITY_GRADE1)],
    "nb03_frozen_fingerprint": json.loads((LEX / "frozen_lexical_config.json").read_text(encoding="utf-8"))["dataset_fingerprint"], "nb03_status": "STALE",
}
assert out["closure"]["nb03_frozen_fingerprint"] == MAN["parent_dataset_fingerprint"] != FP
for qs_ in ([q for q in QUERIES if q["split"] == "test"], [q for q in QUERIES if q["query_id"] in ("Q011", "Q137")]):
    try:
        B.tune_on_dev(None, qs_, QRELS, []); raise SystemExit("tune_on_dev accepted held-out queries")
    except AssertionError:
        pass
out["closure"]["tune_on_dev_refuses_test_and_held_out_excluded"] = True
out["separation"] = {"checks": checks, "rows_by_eligibility": R.eligibility.value_counts().to_dict(), "rows_by_kind": R.judgment_kind.value_counts().to_dict(),
                     "queries_by_constraint_support": Counter(q["constraint_support"] for q in QUERIES),
                     "example_unsupported_only": {"query_id": ex_unsup["query_id"], "text": ex_unsup["text"], "unsupported": ex_unsup["unsupported_constraints"],
                                                  "positives": int(((R.query_id == ex_unsup["query_id"]) & (R.grade >= 2)).sum()), "eligibility": R[R.query_id == ex_unsup["query_id"]].eligibility.value_counts().to_dict()},
                     "example_partially_supported": [{"query_id": q["query_id"], "text": q["text"], "applied": {k: v for k, v in q["constraints"].items()}, "unverifiable": q["unsupported_constraints"],
                                                      "eligibility": R[R.query_id == q["query_id"]].eligibility.value_counts().to_dict()} for q in ex_part]}

# ============================================================== 5. English-only metrics exclude the 24 deferred queries
deferred = {q["query_id"] for q in QUERIES if q["eval_scope"] != "english_core"}
assert len(deferred) == 24 and all(qm[i]["language"] in ("ar", "mixed") for i in deferred)
cov = E.english_coverage(QUERIES)
cov_ids_ok = cov["english_queries"] + cov["deferred_non_english_queries"] == len(QUERIES) == 169 and cov["deferred_non_english_queries"] == 24 and "arabic" not in cov["by_type"]
dev_q = [q for q in QUERIES if q["split"] == "dev"]                                   # development queries only: no held-out scoring
RET = B.Retriever(PRO, textnorm.NORMALIZATIONS)
cfg = B.RunConfig("exact", "B", "N1_basic", False, (("name", 1.0),), (), True)
pq2 = B.evaluate_run(B.run_split(RET, dev_q, cfg), dev_q, QRELS, RET, cfg)
eng = B.eligible(pq2)
all_scope = B.eligible(pq2, english_only=False)
legacy = pq2.drop(columns=["eval_scope"])                                             # a pre-v2 frame (language only)
out["english_scope"] = {
    "deferred_query_ids": sorted(deferred), "coverage_report_english_queries": cov["english_queries"], "coverage_report_deferred": cov["deferred_non_english_queries"], "coverage_counts_consistent": bool(cov_ids_ok),
    "dev_queries_scored_with_a_trivial_exact_run_(not_tuning,_not_test)": len(dev_q), "deferred_among_them": int(pq2.query_id.isin(deferred).sum()),
    "eligible_rows_default_english_only": int(len(eng)), "deferred_in_default_eligible": int(eng.query_id.isin(deferred).sum()),
    "eligible_rows_if_english_only_false_(diagnostic_only)": int(len(all_scope)), "deferred_in_that_diagnostic_view": int(all_scope.query_id.isin(deferred).sum()),
    "summarize_default_n": int(B.summarize(pq2).iloc[0]["n"]), "summarize_by_query_type_has_arabic_slice": bool("arabic" in set(B.summarize(pq2, by=["query_type"]).query_type)),
    "legacy_frame_without_eval_scope_filtered_by_language": int(B.eligible(legacy).query_id.isin(deferred).sum()),
    "no_match_report_excludes_deferred": B.no_match_report(pq2)["n_no_match"] == int(((pq2.expected_behavior == "no_match") & ~pq2.query_id.isin(deferred)).sum()),
    "finding_before_fix": "FAILED: benchmark.eligible / summarize / no_match_report had no scope filter, so a re-run would have averaged the 24 Arabic/mixed queries into every headline and sliced metric (the per-query frame carried only `language`). Fixed minimally: evaluate_run now records eval_scope; eligible / summarize / no_match_report default to english_only=True (english_only=False remains available for a labelled diagnostic).",
}
assert out["english_scope"]["deferred_in_default_eligible"] == 0 and out["english_scope"]["legacy_frame_without_eval_scope_filtered_by_language"] == 0
assert out["english_scope"]["deferred_in_that_diagnostic_view"] > 0 and not out["english_scope"]["summarize_by_query_type_has_arabic_slice"] and out["english_scope"]["no_match_report_excludes_deferred"]

# ============================================================== owner-review material
chg = []
for (concept, code), (g, why) in sorted(__import__("globiq_search.pool_review", fromlist=["x"]).ADDED_MARGINAL.items()):
    chg.append({"concept": concept, "product": code, "v1": "unjudged", "v2": g, "reason": why})
chg += [{"concept": "tuna_frozen", "product": "051191", "v1": 1, "v2": "0 (hard negative)", "reason": "fish by-products unfit for consumption"},
        {"concept": "poultry", "product": "160239", "v1": 2, "v2": 1, "reason": "prepared poultry is a neighbour, like prepared beef"},
        {"concept": "skincare", "product": "330590", "v1": 2, "v2": 1, "reason": "hair preparations are not skin care"},
        {"concept": "fasteners", "product": "731822 / 731824 / 731829", "v1": 3, "v2": 2, "reason": "washers, cotters, other non-threaded: fasteners but not screws, bolts or nuts"},
        {"concept": "furniture_office", "product": "940360", "v1": 1, "v2": "0 (hard negative)", "reason": "description: 'other than for office, kitchen or bedroom use'"}]
bounds = R[R.query_id.isin(["Q163", "Q164"])]
lst = {r["entity_id"]: r for r in PRO["listing"].to_dict("records")}
example = []
for r in bounds[(bounds.grain == "listing") & (bounds.semantic_grade >= 2)].sort_values(["query_id", "entity_code"]).itertuples():
    row = lst[r.entity_id]
    if r.query_id == "Q163" and r.eligibility == "eligible" and row["price_per_unit"] == qm["Q163"]["constraints"]["max_unit_price_usd"]:
        example.append({"query": "Q163 'at most 3.95' (inclusive)", "listing": r.entity_code, "price_per_unit": row["price_per_unit"], "eligibility": r.eligibility, "grade": r.grade})
    if r.query_id == "Q164" and row["price_per_unit"] == qm["Q164"]["constraints"]["lt_unit_price_usd"]:
        example.append({"query": "Q164 'below 3.95' (strict)", "listing": r.entity_code, "price_per_unit": row["price_per_unit"], "eligibility": r.eligibility, "grade": r.grade, "violated": list(r.violated_constraints)})
out["owner_review"] = {"judgment_changes": chg, "split_changes": [{"query_id": q["query_id"], "text": q["text"], "v1": bq[q["query_id"]]["split"], "v2": q["split"], "family": q["family"]} for q in QUERIES if q["query_id"] in bq and bq[q["query_id"]]["split"] != q["split"]],
                       "boundary_examples": example, "boundary_pair": {k: qm[k]["text"] for k in ("Q163", "Q164")}, "fingerprint": FP}
AFTER = release.repo_file_hashes(ROOT)
assert release.diff_hashes(BEFORE, AFTER) == {"added": [], "removed": [], "modified": []}
assert not (EVAL / "approval.json").exists() or E.approval_state(EVAL, FP)["approved"], "an approval on file must be bound to this fingerprint"
out["approval_json_exists"] = (EVAL / "approval.json").exists()
(EVAL / "final_review_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: out[k] for k in ("nb03_reconciliation", "generic_sample", "held_out_contamination", "english_scope")}, indent=1, ensure_ascii=False, default=str)[:9000])
print("separation checks:", checks)
print("boundary examples:", example)
print("fingerprint:", FP)
