"""Build, split, validate and fingerprint the draft evaluation dataset (queries + qrels).

All judgments produced here carry ``judgment_status = "provisional_generated"`` and stay that way until the
owner records an approval in ``artifacts/evaluation/approval.json`` (see :func:`approval_state`).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

from . import pool_review as pr
from . import query_bank as qb
from .constraints import SUPPORTED_BY_GRAIN, row_violations, split_constraints

DATASET_VERSION = "2.0.0-draft"
SPLIT_VERSION = "v2"
JUDGE = "assistant_draft_v2"
STATUS = "provisional_generated"
ENGLISH_SCOPE, DEFERRED_SCOPE = "english_core", "deferred_non_english"

# Held-out contamination (final-review audit): these two v1 development queries were scored by NB03 (Q011 also entered the tuning average;
# Q137 appeared in the dev error analysis) and now sit in the test split. Definitions, judgments and the split label are PRESERVED for lineage;
# the flag removes them from every independent test metric and from any configuration selection.
HELD_OUT_EXCLUDED = {
    "Q011": "v1 dev query; scored by NB03 and part of its tuning-selection average before moving to the test split",
    "Q137": "v1 dev query; scored by NB03 and inspected in its dev error analysis before moving to the test split",
}
GRADE_NAMES = {0: "irrelevant", 1: "marginal", 2: "relevant", 3: "highly relevant"}
SPECIAL_FAMILY = {"listing_code": "special_listing_code", "company_code": "special_company", "company_name": "special_company",
                  "attr_unit_M": "attr_units", "attr_unit_M2": "attr_units", "attr_supplier_market": "attr_company_market",
                  "attr_importer_market": "attr_company_market", "attr_wholesale_bahamas": "attr_company_market",
                  "and_coffee_tea": "coffee"}


def family_of(concept: str) -> str:
    if concept in SPECIAL_FAMILY:
        return SPECIAL_FAMILY[concept]
    return qb.CONCEPTS[concept][0]


# ----------------------------------------------------------------------------- helpers
def _ceil_to(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(rounding="ROUND_CEILING") * step


def _median(values: list[Decimal]) -> Decimal:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _concept_codes(concept: str, min_grade: int = 2) -> set[str]:
    return {c for c, g in qb.CONCEPTS[concept][2].items() if g >= min_grade}


class Context:
    """Frozen look-ups used while drafting."""

    def __init__(self, projections: dict[str, pd.DataFrame], markets: pd.DataFrame):
        self.P, self.L, self.C = projections["product"], projections["listing"], projections["company"]
        self.markets = markets
        self.market_by_name = dict(zip(markets["name"], markets["code"]))
        self.market_name = dict(zip(markets["code"], markets["name"]))
        self.prod_by_code = self.P.set_index("entity_code")
        self.listings_by_code = self.L.groupby("product_code")


def market_code_for(ctx: Context, name: str) -> int:
    if name not in ctx.market_by_name:
        raise KeyError(f"unknown market name {name!r}")
    return int(ctx.market_by_name[name])


# ----------------------------------------------------------------------------- AUTO resolution
def _relevant_listings(ctx: Context, concept: str) -> pd.DataFrame:
    codes = _concept_codes(concept)
    return ctx.L[ctx.L["product_code"].isin(codes) & ctx.L["catalog_visible"]]


def _relevant_companies(ctx: Context, spec: dict) -> pd.DataFrame:
    concept = spec["concept"]
    c = spec["constraints"]
    df = ctx.C
    if concept in qb.CONCEPTS:
        codes = _concept_codes(concept)
        df = df[df["portfolio_codes"].map(lambda p: bool(codes & set(p)))]
    if c.get("role") in ("supplier", "importer"):
        df = df[df["role"] == c["role"]]
    return df


def resolve_auto(spec: dict, ctx: Context) -> tuple[dict, dict]:
    """Return (resolved constraints, text substitutions). Deterministic; no randomness."""
    c = dict(spec["constraints"])
    subs: dict[str, str] = {}
    grain = spec["grain"]
    # explicit market names -> canonical numeric code
    if isinstance(c.get("market_code"), str) and c["market_code"] != "AUTO":
        c["market_code"] = market_code_for(ctx, c["market_code"])
    for mkey in ("market_code", "exclude_market_code"):
        if c.get(mkey) == "AUTO":
            if grain == "listing":
                counts = _relevant_listings(ctx, spec["concept"])["market_code"].value_counts()
            else:
                counts = _relevant_companies(ctx, {**spec, "constraints": {k: v for k, v in c.items() if k not in ("market_code", "exclude_market_code")}})["market_code"].value_counts()
            best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            c[mkey] = int(best)
    for mkey in ("market_code", "exclude_market_code"):
        if mkey in c:
            subs["market"] = ctx.market_name[int(c[mkey])]
    keys = ("max_unit_price_usd", "lt_unit_price_usd", "max_moq", "lt_moq", "min_stock")
    if grain == "listing" and any(c.get(k) in ("AUTO", "MEDIAN_ACTUAL") for k in keys):
        pool = _relevant_listings(ctx, spec["concept"])
        if "market_code" in c:
            pool = pool[pool["market_code"] == c["market_code"]]
        if "unit" in c:
            pool = pool[pool["unit"] == c["unit"]]
        if pool.empty:
            raise ValueError(f"AUTO resolution has no candidates for {spec['text']!r}")
        for key in ("max_unit_price_usd", "lt_unit_price_usd"):
            if c.get(key) in ("AUTO", "MEDIAN_ACTUAL"):
                prices = sorted(Decimal(x) for x in pool["price_per_unit"])
                if c[key] == "MEDIAN_ACTUAL":      # an ACTUAL listing price, so the boundary (<= versus <) matters for at least one listing
                    value = prices[len(prices) // 2]
                else:
                    value = _ceil_to(_median(prices), Decimal("0.5"))
                c[key] = format(value, "f")
                subs["price"] = format(value.quantize(Decimal("0.01")), "f")
        for key in ("max_moq", "lt_moq"):
            if c.get(key) == "AUTO":
                value = _ceil_to(_median([Decimal(x) for x in pool["moq"]]), Decimal("1"))
                c[key] = int(value)
                subs["moq"] = str(int(value))
        if c.get("min_stock") == "AUTO":
            value = _median([Decimal(x) for x in pool["stock"]]).to_integral_value(rounding="ROUND_FLOOR")
            c["min_stock"] = int(value)
            subs["stock"] = str(int(value))
    return c, subs


# ----------------------------------------------------------------------------- relevance
_KIND_BY_BASIS = {"hard_negative": "explicit_irrelevant_hard_negative", "pool_review": "explicit_irrelevant_pool_review",
                  "constraint_violation": "relevant_but_ineligible", "status_policy": "out_of_scope_inactive_listing"}


def _row(qid, grain, entity_id, entity_code, grade, rationale, basis, *, semantic_grade=None, eligibility="not_applicable",
         violated=(), unverifiable=(), product_code=None):
    """One judgment. ``semantic_grade`` = topical relevance BEFORE commercial constraints; ``grade`` = the final gain used by
    metrics (semantic grade if the entity is eligible, else 0). ``judgment_kind`` separates an explicit irrelevance
    judgment from an ineligible-but-relevant one; an entity with NO row is unjudged (see metrics.py for the policy)."""
    grade = int(grade)
    sem = grade if semantic_grade is None else int(semantic_grade)
    kind = _KIND_BY_BASIS.get(basis) or ("relevant" if grade >= 2 else "marginal" if grade == 1 else "explicit_irrelevant")
    row = {"query_id": qid, "grain": grain, "entity_id": entity_id, "entity_code": entity_code, "grade": grade,
           "grade_name": GRADE_NAMES[grade], "semantic_grade": sem, "judgment_kind": kind, "eligibility": eligibility,
           "violated_constraints": sorted(violated), "unverifiable_constraints": sorted(unverifiable) if grade >= 2 else [],
           "rationale": rationale, "basis": basis, "judgment_status": STATUS, "judged_by": JUDGE, "owner_decision": None}
    if product_code is not None:
        row["product_code"] = product_code
    return row


def _concept_rationale(label, grade, heading):
    word = {3: "directly matches", 2: "clearly falls within", 1: "is a related/marginal neighbour of", 0: "is a hard negative for"}[grade]
    return f"Product '{heading}' {word} the request '{label}'."


def build_qrels_for(spec: dict, qid: str, ctx: Context, constraints: dict, unverifiable: tuple = ()) -> list[dict]:
    grain, concept = spec["grain"], spec["concept"]
    rows: list[dict] = []
    P, L, C = ctx.P, ctx.L, ctx.C

    # ---------- special concepts (not product maps)
    if concept == "listing_code":
        hit = L[L["entity_code"] == spec["target"]]
        return [_row(qid, "listing", r.entity_id, r.entity_code, 3, "Exact display-code match.", "identifier", eligibility="eligible", product_code=r.product_code) for r in hit.itertuples()]
    if concept == "company_code":
        hit = C[C["entity_code"] == spec["target"]]
        return [_row(qid, "company", r.entity_id, r.entity_code, 3, "Exact display-code match.", "identifier", eligibility="eligible") for r in hit.itertuples()]
    if concept == "company_name":
        hit = C[C["name"] == spec["target"]]
        return [_row(qid, "company", r.entity_id, r.entity_code, 3, "Exact company-name match.", "identifier", eligibility="eligible") for r in hit.itertuples()]
    if concept.startswith("attr_unit_"):
        unit = concept.split("_")[-1]
        return [_row(qid, "product", r.entity_id, r.entity_code, 3, f"Product is sold in unit {unit} (structural attribute).", "structural_attribute")
                for r in P[P["unit"] == unit].itertuples()]
    if concept in ("attr_supplier_market", "attr_importer_market", "attr_wholesale_bahamas"):
        for r in C.itertuples():
            if not row_violations(pd.Series(r._asdict()), constraints, "company"):
                rows.append(_row(qid, "company", r.entity_id, r.entity_code, 3,
                                 "Satisfies every structured company constraint (role / market / business type).", "structural_attribute"))
        return rows
    if concept == "and_coffee_tea":
        coffee, tea = _concept_codes("coffee"), _concept_codes("tea")
        for r in C.itertuples():
            if constraints.get("role") and r.role != constraints["role"]:
                continue
            port = set(r.portfolio_codes)
            has_c, has_t = bool(port & coffee), bool(port & tea)
            if has_c and has_t:
                rows.append(_row(qid, "company", r.entity_id, r.entity_code, 3, "Portfolio contains both a coffee and a tea product.", "portfolio_join"))
            elif has_c or has_t:
                rows.append(_row(qid, "company", r.entity_id, r.entity_code, 1, "Portfolio contains only one of coffee / tea.", "portfolio_join"))
        return rows

    # ---------- concept maps
    family, label, grades, hard_neg = qb.CONCEPTS[concept]
    missing = [c for c in list(grades) + list(hard_neg) if c not in ctx.prod_by_code.index]
    if missing:
        raise KeyError(f"concept {concept} references unknown product codes {missing}")
    heading = {c: ctx.prod_by_code.loc[c, "heading"] for c in list(grades) + list(hard_neg)}

    pool_irrelevant = pr.EXPLICIT_IRRELEVANT.get(concept, {})
    hard = {c: ("hard_negative", _concept_rationale(label, 0, heading[c])) for c in hard_neg}
    for c, why in pool_irrelevant.items():
        if c not in grades and c not in hard and c in ctx.prod_by_code.index:
            hard[c] = ("pool_review", why)

    if grain == "product":
        for code, g in grades.items():
            p = ctx.prod_by_code.loc[code]
            rows.append(_row(qid, "product", p["entity_id"], code, g, _concept_rationale(label, g, heading[code]), "concept_map", unverifiable=unverifiable))
        for code, (basis, why) in hard.items():
            p = ctx.prod_by_code.loc[code]
            rows.append(_row(qid, "product", p["entity_id"], code, 0, why, basis))
        return rows

    if grain == "listing":
        for code, g in {**{c: 0 for c in hard}, **grades}.items():
            hn = code in hard and code not in grades
            for l in L[L["product_code"] == code].itertuples():
                series = pd.Series(l._asdict())
                kw = {"product_code": code}
                if hn:
                    basis, why = hard[code]
                    rows.append(_row(qid, "listing", l.entity_id, l.entity_code, 0, why, basis, semantic_grade=0, eligibility="not_applicable", **kw))
                    continue
                if not l.catalog_visible:
                    rows.append(_row(qid, "listing", l.entity_id, l.entity_code, 0, "Listing is inactive and therefore outside the catalog scope (documented visibility policy).",
                                     "status_policy", semantic_grade=g, eligibility="out_of_scope_inactive", **kw))
                    continue
                bad = row_violations(series, constraints, "listing")
                if bad:
                    rows.append(_row(qid, "listing", l.entity_id, l.entity_code, 0, "Topically relevant but violates mandatory constraint(s): " + ", ".join(bad) + ".",
                                     "constraint_violation", semantic_grade=g, eligibility="ineligible", violated=bad, **kw))
                else:
                    rows.append(_row(qid, "listing", l.entity_id, l.entity_code, g, _concept_rationale(label, g, heading[code]) + " Listing satisfies every supported explicit constraint"
                                     + (f"; NOT verifiable from the data: {', '.join(unverifiable)}." if unverifiable and g >= 2 else "."),
                                     "derived_from_product_grade", semantic_grade=g, eligibility="eligible", unverifiable=unverifiable, **kw))
        return rows

    if grain == "company":
        for r in C.itertuples():
            port = set(r.portfolio_codes)
            hits = {c: grades[c] for c in port if c in grades and grades[c] > 0}
            if not hits:
                continue
            best_code = max(hits, key=lambda c: (hits[c], c))
            bad = row_violations(pd.Series(r._asdict()), constraints, "company")
            if bad:
                rows.append(_row(qid, "company", r.entity_id, r.entity_code, 0,
                                 "Portfolio is topically relevant but the company violates mandatory constraint(s): " + ", ".join(bad) + ".", "constraint_violation",
                                 semantic_grade=hits[best_code], eligibility="ineligible", violated=bad))
            else:
                rows.append(_row(qid, "company", r.entity_id, r.entity_code, hits[best_code],
                                 f"Portfolio includes product {best_code} ('{heading[best_code]}') judged grade {hits[best_code]} for '{label}'.", "portfolio_join",
                                 semantic_grade=hits[best_code], eligibility="eligible", unverifiable=unverifiable))
        return rows
    raise ValueError(grain)


# ----------------------------------------------------------------------------- drafting
def _constraint_support(constraints: dict, unsupported: list, grain: str) -> str:
    applicable, _ = split_constraints(constraints, grain)
    if not applicable and not unsupported:
        return "none_requested"
    if applicable and not unsupported:
        return "fully_supported"
    return "partially_supported" if applicable else "unsupported_only"


def draft_dataset(projections: dict[str, pd.DataFrame], markets: pd.DataFrame, *, seed: int, test_fraction: float = 0.3,
                  pinned_family_splits: dict[str, str] | None = None, corrections_out: list | None = None):
    """Deterministic draft. ``pinned_family_splits`` (family -> dev/test from the previous dataset version) keeps existing
    splits wherever they are still valid; see :func:`assign_splits`. Returns (queries, qrels)."""
    ctx = Context(projections, markets)
    queries, qrels = [], []
    for i, spec in enumerate(qb.SPECS, start=1):
        qid = f"Q{i:03d}"
        constraints, subs = resolve_auto(spec, ctx)
        text = spec["text"].format(**subs) if subs else spec["text"]
        _, unsupported_here = split_constraints(constraints, spec["grain"])
        unsupported = list(spec.get("unsupported", [])) + [f"{k}={v}" for k, v in unsupported_here.items()]
        rows = build_qrels_for({**spec, "text": text}, qid, ctx, constraints, tuple(unsupported))
        positives = [r for r in rows if r["grade"] >= 2]
        intent = qb.INTENT[spec["type"]] if spec["grain"] == "product" else (
            qb.INTENT[spec["type"]] if spec["type"] in ("exact_code", "exact_name", "no_match", "ambiguous", "negation") else qb.GRAIN_INTENT[spec["grain"]])
        queries.append({
            "query_id": qid, "text": text, "language": spec["language"], "target_grain": spec["grain"],
            "eval_scope": ENGLISH_SCOPE if spec["language"] == "en" else DEFERRED_SCOPE,
            "query_type": spec["type"], "intent": intent,
            "constraints": constraints, "unsupported_constraints": unsupported,
            "constraint_support": _constraint_support(constraints, unsupported, spec["grain"]),
            "expected_behavior": spec.get("expected", "results"),
            "family": family_of(spec["concept"]), "concept": spec["concept"],
            "judgment_scope": "exhaustive_catalog_review_provisional",
            "n_relevant_judged": len(positives), "gloss": spec.get("gloss"), "note": spec.get("note"),
            "judgment_status": STATUS, "dataset_version": DATASET_VERSION,
            "held_out_excluded": qid in HELD_OUT_EXCLUDED, "held_out_exclusion_reason": HELD_OUT_EXCLUDED.get(qid), "split": None, "split_version": SPLIT_VERSION, "split_origin": None,
        })
        qrels.extend(rows)
    corrections = assign_splits(queries, qrels, seed=seed, test_fraction=test_fraction, pinned_family_splits=pinned_family_splits)
    if corrections_out is not None:
        corrections_out.extend(corrections)
    split_of = {q["query_id"]: q["split"] for q in queries}
    for r in qrels:
        r["split"] = split_of[r["query_id"]]
    return queries, qrels


_STRUCTURAL_PREFIXES = ("attr_",)


def family_clusters(queries: list[dict], qrels: list[dict]) -> dict[str, str]:
    """Union families whose queries share a relevant (grade >= 2) PRODUCT. Product identity is the canonical product code
    (listing rows carry it; company-grain and purely structural queries are skipped: their overlap is inherent, not semantic).
    Returns family -> cluster id (smallest family name in the cluster)."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_query: dict[str, set] = defaultdict(set)
    qmeta = {q["query_id"]: q for q in queries}
    for r in qrels:
        q = qmeta[r["query_id"]]
        if r["grade"] < 2 or q["concept"].startswith(_STRUCTURAL_PREFIXES) or q["target_grain"] == "company":
            continue
        code = r["entity_code"] if r["grain"] == "product" else r.get("product_code")
        if code:
            by_query[r["query_id"]].add(code)
    owner: dict[str, str] = {}
    for qid, codes in by_query.items():
        fam = qmeta[qid]["family"]
        find(fam)
        for code in codes:
            if code in owner:
                a, b = find(owner[code]), find(fam)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[code] = fam
    for q in queries:
        find(q["family"])
    return {f: find(f) for f in {q["family"] for q in queries}}


def assign_splits(queries: list[dict], qrels: list[dict], *, seed: int, test_fraction: float = 0.3,
                  pinned_family_splits: dict[str, str] | None = None) -> list[dict]:
    """Split by CLUSTER of semantically overlapping families (a cluster is never divided between dev and test).

    * Previously assigned families (``pinned_family_splits``) keep their split. If a cluster contains families pinned to
      different splits, the cluster takes the split of the majority of its queries (ties: dev) and the move is recorded.
    * Unpinned clusters are placed greedily (then hill-climbed) to approach ``test_fraction`` overall and per query type.
    Returns the list of split corrections (empty when nothing had to move)."""
    pinned = dict(pinned_family_splits or {})
    cluster_of = family_clusters(queries, qrels)
    members: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        members[cluster_of[q["family"]]].append(q)
    corrections: list[dict] = []
    decided: dict[str, str] = {}
    origin: dict[str, str] = {}
    for cid, qs in members.items():
        fams = {q["family"] for q in qs}
        pins = {f: pinned[f] for f in fams if f in pinned}
        if not pins:
            continue
        if len(set(pins.values())) == 1 and len(pins) == len(fams):
            decided[cid], origin[cid] = next(iter(pins.values())), "pinned_v1"
            continue
        n_by = Counter(pinned[q["family"]] for q in qs if q["family"] in pinned)
        target = "test" if n_by["test"] > n_by["dev"] else "dev"
        decided[cid], origin[cid] = target, "corrected_v2" if len(set(pins.values())) > 1 else "pinned_v1"
        for f, old in sorted(pins.items()):
            if old != target:
                corrections.append({"family": f, "cluster": cid, "from": old, "to": target,
                                    "reason": "family shares relevant products with a family of the other split (semantic leakage)",
                                    "queries_moved": sum(q["family"] == f for q in qs)})
    free = sorted(c for c in members if c not in decided)
    rng = random.Random(seed)
    rng.shuffle(free)
    free.sort(key=lambda c: -len(members[c]))
    total_by_type = Counter(q["query_type"] for q in queries)
    n_total = len(queries)
    counts = {c: Counter(q["query_type"] for q in members[c]) for c in members}
    base_test = [c for c, v in decided.items() if v == "test"]

    def cost(test_clusters: set[str]) -> float:
        by_type: Counter = Counter()
        n_test = 0
        for c in test_clusters | set(base_test):
            by_type.update(counts[c])
            n_test += sum(counts[c].values())
        total = 3 * (n_test / n_total - test_fraction) ** 2
        for t, n in total_by_type.items():
            total += (by_type[t] / n - test_fraction) ** 2
        return total

    test: set[str] = set()
    for c in free:
        if cost(test | {c}) < cost(test):
            test.add(c)
    for _ in range(50):
        improved = False
        for c in free:
            candidate = test ^ {c}
            if cost(candidate) < cost(test) - 1e-12:
                test, improved = candidate, True
        if not improved:
            break
    for c in free:
        decided[c], origin[c] = ("test" if c in test else "dev"), "new_v2"
    for cid, qs in members.items():
        for q in qs:
            q["split"], q["split_origin"] = decided[cid], origin[cid]
    return corrections


def pinned_splits_from(baseline_queries: list[dict]) -> dict[str, str]:
    """family -> split of the previous dataset version (families are unique to one split there by construction)."""
    out: dict[str, str] = {}
    for q in baseline_queries:
        out.setdefault(q["family"], q["split"])
    return out


# ----------------------------------------------------------------------------- validation
def validate_dataset(queries: list[dict], qrels: list[dict], projections: dict[str, pd.DataFrame]) -> list[dict]:
    """Return a list of check results (never raises). Used by notebook 02 and the automated tests."""
    out = []

    def chk(name, ok, detail=""):
        out.append({"check": name, "passed": bool(ok), "detail": detail})

    ids = [q["query_id"] for q in queries]
    chk("unique_query_ids", len(ids) == len(set(ids)))
    chk("grains_valid", all(q["target_grain"] in projections for q in queries))
    chk("splits_valid", all(q["split"] in ("dev", "test") for q in queries))
    fam_splits = defaultdict(set)
    for q in queries:
        fam_splits[q["family"]].add(q["split"])
    leaks = sorted(f for f, s in fam_splits.items() if len(s) > 1)
    chk("no_family_split_overlap", not leaks, f"leaking families: {leaks}")
    concept_splits = defaultdict(set)
    for q in queries:
        concept_splits[q["concept"]].add(q["split"])
    chk("no_concept_split_overlap", all(len(s) == 1 for s in concept_splits.values()))
    texts = Counter((q["target_grain"], q["text"], json.dumps(q["constraints"], sort_keys=True)) for q in queries)
    chk("no_duplicate_query_definitions", all(n == 1 for n in texts.values()),
        str([k for k, n in texts.items() if n > 1]))
    known = {g: set(df["entity_id"]) for g, df in projections.items()}
    bad_ref = [r for r in qrels if r["entity_id"] not in known[r["grain"]]]
    chk("qrels_reference_existing_entities", not bad_ref, f"{len(bad_ref)} dangling")
    chk("qrels_grades_in_0_3", all(r["grade"] in (0, 1, 2, 3) for r in qrels))
    qset = set(ids)
    chk("qrels_reference_existing_queries", all(r["query_id"] in qset for r in qrels))
    grain_of = {q["query_id"]: q["target_grain"] for q in queries}
    chk("qrels_grain_matches_query_grain", all(grain_of[r["query_id"]] == r["grain"] for r in qrels))
    keys = Counter((r["query_id"], r["entity_id"]) for r in qrels)
    chk("no_duplicate_qrels", all(n == 1 for n in keys.values()))
    chk("all_qrels_provisional", all(r["judgment_status"] == STATUS for r in qrels))
    chk("qrels_split_matches_query_split", all(r["split"] == next(q["split"] for q in queries if q["query_id"] == r["query_id"])
                                              for r in qrels[:: max(1, len(qrels) // 500)]))
    pos = Counter(r["query_id"] for r in qrels if r["grade"] >= 2)
    bad_nomatch = [q["query_id"] for q in queries if q["expected_behavior"] == "no_match" and pos[q["query_id"]] > 0]
    chk("no_match_queries_have_no_relevant", not bad_nomatch, str(bad_nomatch))
    bad_results = [q["query_id"] for q in queries if q["expected_behavior"] in ("results", "clarification") and pos[q["query_id"]] == 0]
    chk("results_queries_have_relevant", not bad_results, str(bad_results))
    bad_cons = []
    for q in queries:
        applicable, _ = split_constraints(q["constraints"], q["target_grain"])
        for k in q["constraints"]:
            if k not in SUPPORTED_BY_GRAIN[q["target_grain"]] and not any(u.startswith(k) for u in q["unsupported_constraints"]):
                bad_cons.append((q["query_id"], k))
    chk("constraints_supported_or_declared_unsupported", not bad_cons, str(bad_cons))
    chk("no_unresolved_auto_constraints", not any("AUTO" in json.dumps(q["constraints"]) for q in queries))
    chk("text_has_no_unfilled_placeholders", not any("{" in q["text"] for q in queries))
    # ---- v2 checks
    chk("eval_scope_matches_language", all(q["eval_scope"] == (ENGLISH_SCOPE if q["language"] == "en" else DEFERRED_SCOPE) for q in queries))
    chk("dataset_and_split_version_present", all(q.get("dataset_version") == DATASET_VERSION and q.get("split_version") == SPLIT_VERSION for q in queries))
    kinds = {"relevant", "marginal", "explicit_irrelevant", "explicit_irrelevant_hard_negative", "explicit_irrelevant_pool_review", "relevant_but_ineligible",
             "out_of_scope_inactive_listing"}
    chk("judgment_kind_valid", all(r["judgment_kind"] in kinds for r in qrels))
    chk("eligibility_values_valid", all(r["eligibility"] in ("eligible", "ineligible", "out_of_scope_inactive", "not_applicable") for r in qrels))
    chk("final_grade_is_semantic_grade_only_when_eligible",
        all((r["grade"] == r["semantic_grade"]) if r["eligibility"] in ("eligible", "not_applicable") else r["grade"] == 0 for r in qrels))
    chk("ineligible_rows_name_their_violated_constraints", all(r["violated_constraints"] for r in qrels if r["eligibility"] == "ineligible"))
    chk("hard_negative_and_pool_rows_are_grade_0", all(r["grade"] == 0 for r in qrels if r["basis"] in ("hard_negative", "pool_review")))
    by_q_unsup = {q["query_id"]: bool(q["unsupported_constraints"]) for q in queries}
    chk("unsupported_constraints_flagged_unverifiable_on_every_positive",
        all(bool(r["unverifiable_constraints"]) == by_q_unsup[r["query_id"]] for r in qrels if r["grade"] >= 2))
    max_grade = defaultdict(int)
    for r in qrels:
        max_grade[r["query_id"]] = max(max_grade[r["query_id"]], r["grade"])
    marginal_only = [q["query_id"] for q in queries if max_grade.get(q["query_id"], 0) == 1]
    chk("marginal_only_queries_are_declared_no_match", all(next(q for q in queries if q["query_id"] == i)["expected_behavior"] == "no_match" for i in marginal_only), str(marginal_only))
    cluster_of = family_clusters(queries, qrels)
    split_by_cluster = defaultdict(set)
    for q in queries:
        split_by_cluster[cluster_of[q["family"]]].add(q["split"])
    chk("no_semantic_cluster_spans_both_splits", all(len(v) == 1 for v in split_by_cluster.values()),
        str(sorted(c for c, v in split_by_cluster.items() if len(v) > 1)))
    chk("every_concept_hard_negative_is_not_also_graded",
        all(not (set(g) & set(h)) for _, _, g, h in qb.CONCEPTS.values()))
    chk("pool_review_covers_all_239_pairs_and_none_is_graded_as_irrelevant",
        pr.TOTAL_PAIRS == 239 and pr.TOTAL_PAIRS_V2 >= 239 and all(code not in qb.CONCEPTS[c][2] for c, d in pr.EXPLICIT_IRRELEVANT.items() for code in d))
    qdict = {q["query_id"]: q for q in queries}
    chk("held_out_excluded_queries_are_exactly_the_documented_contaminated_test_queries",
        {i for i, q in qdict.items() if q.get("held_out_excluded")} == set(HELD_OUT_EXCLUDED) and all(qdict[i]["split"] == "test" for i in HELD_OUT_EXCLUDED))
    chk("sensitivity_candidates_are_baseline_grade_0_and_not_graded", all(code in pr.EXPLICIT_IRRELEVANT.get(c, {}) and code not in qb.CONCEPTS[c][2] for (c, code) in pr.SENSITIVITY_GRADE1))
    chk("pool_added_marginals_present_in_concepts", all(qb.CONCEPTS[c][2].get(code) == g for (c, code), (g, _) in pr.ADDED_MARGINAL.items()))
    return out


# ----------------------------------------------------------------------------- fingerprint + approval
def dataset_fingerprint(queries: list[dict], qrels: list[dict], release_fingerprint: str) -> str:
    h = hashlib.sha256()
    h.update(release_fingerprint.encode())
    for row in sorted(queries, key=lambda r: r["query_id"]):
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
    for row in sorted(qrels, key=lambda r: (r["query_id"], r["entity_id"])):
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
    return "sha256:" + h.hexdigest()


def approval_state(evaluation_dir: Path, expected_fingerprint: str | None = None) -> dict:
    """Owner approval is a file the *owner* writes; code never creates it. Missing/invalid => not approved."""
    path = Path(evaluation_dir) / "approval.json"
    if not path.is_file():
        return {"approved": False, "reason": "approval.json absent: qrels are provisional"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"approved": False, "reason": f"approval.json unreadable: {error}"}
    if data.get("approved") is not True or not data.get("approved_by"):
        return {"approved": False, "reason": "approval.json lacks approved=true and approved_by"}
    if expected_fingerprint and data.get("dataset_fingerprint") != expected_fingerprint:
        return {"approved": False, "reason": "approval fingerprint does not match the current dataset (labels changed after approval)"}
    return {"approved": True, "reason": "owner approval on file", "approval": data}


class HeldOutNotApproved(RuntimeError):
    pass


def require_test_approval(evaluation_dir: Path, expected_fingerprint: str | None = None) -> dict:
    state = approval_state(evaluation_dir, expected_fingerprint)
    if not state["approved"]:
        raise HeldOutNotApproved("Held-out test evaluation is blocked: " + state["reason"])
    return state


# ----------------------------------------------------------------------------- pooling audit
GENERIC_LABEL_WORDS = frozenset("""frozen fresh code name lookup heading several readings products product and or the of for with
 from sold hand articles other equipment preparations goods items item parts part pieces""".split())


def audit_concept_coverage(projection: pd.DataFrame) -> pd.DataFrame:
    """Lexical *pooling* audit (NOT relevance truth): for every concept, list products whose full reference
    description shares a distinctive label token (light-stemmed) but which are neither graded nor a declared hard
    negative. These are the places where the manual concept map is most likely to have missed a relevant product,
    so they are surfaced to the owner for review. Pairs already resolved in ``pool_review`` (added as marginal or judged
    explicitly irrelevant) are not listed again, so a non-empty result means NEW unreviewed pairs."""
    from .textnorm import N2, tokenize
    docs = {r.entity_code: set(tokenize(r.description + " " + r.name, N2)) for r in projection.itertuples()}
    headings = dict(zip(projection["entity_code"], projection["heading"]))
    rows = []
    for cid, (family, label, grades, hard) in qb.CONCEPTS.items():
        if cid.startswith(("amb_", "nm_", "code_", "heading_", "name_")):
            continue
        distinctive = [t for t in tokenize(label, N2) if len(t) >= 4 and t not in GENERIC_LABEL_WORDS]
        tokens = {distinctive[-1]} if distinctive else set()      # head noun of the concept label only (keeps the list reviewable)
        for code, toks in docs.items():
            hit = tokens & toks
            if hit and code not in grades and code not in hard and code not in pr.EXPLICIT_IRRELEVANT.get(cid, {}):
                rows.append({"concept": cid, "label": label, "product_code": code, "heading": headings[code], "shared_tokens": ",".join(sorted(hit))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- independent audit against CANONICAL data
def audit_against_canonical(queries: list[dict], qrels: list[dict], tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Re-derive every judgment's entity facts and eligibility from the canonical release tables (NOT the projections, NOT
    ``constraints.row_violations``) with Decimal arithmetic, and compare with the stored judgments."""
    from .commercial import parse_decimal as dec

    out: list[dict] = []

    def chk(name, bad, detail=""):
        out.append({"check": name, "passed": not bad, "detail": f"{len(bad)} mismatches {bad[:5]}" if bad else detail})

    products = tables["products"].set_index("external_id")
    code_to_pid = dict(zip(tables["products"]["source_product_code"], tables["products"]["external_id"]))
    listings = tables["listings"].set_index("external_id")
    companies = tables["companies"].set_index("external_id")
    role = dict(zip(tables["company_roles"]["company_external_id"], tables["company_roles"]["role"]))
    portfolio = tables["company_products"].groupby("company_external_id")["source_product_code"].apply(set).to_dict()
    qmeta = {q["query_id"]: q for q in queries}

    prod_rows = [r for r in qrels if r["grain"] == "product"]
    chk("product_rows_exist_in_canonical_products_with_matching_code",
        [r["entity_code"] for r in prod_rows if r["entity_id"] not in products.index or products.loc[r["entity_id"], "source_product_code"] != r["entity_code"]])
    expected_pg = []
    for r in prod_rows:
        q = qmeta[r["query_id"]]
        if q["concept"] in qb.CONCEPTS:
            g = qb.CONCEPTS[q["concept"]][2].get(r["entity_code"])
            if g is not None and r["semantic_grade"] != g:
                expected_pg.append((r["query_id"], r["entity_code"]))
    chk("product_grades_equal_concept_map", expected_pg)

    list_rows = [r for r in qrels if r["grain"] == "listing"]
    chk("listing_rows_exist_with_matching_display_code_and_product",
        [r["entity_code"] for r in list_rows if r["entity_id"] not in listings.index or listings.loc[r["entity_id"], "display_code"] != r["entity_code"]
         or ("product_code" in r and listings.loc[r["entity_id"], "source_product_code"] != r["product_code"])])
    mism_elig, mism_viol, mism_sem = [], [], []
    for r in list_rows:
        q = qmeta[r["query_id"]]
        if r["basis"] in ("hard_negative", "pool_review", "identifier"):
            continue
        row = listings.loc[r["entity_id"]]
        visible = row["status"] in ("active", "out_of_stock")
        price = row["price"]
        amount, basis_q = dec(price.get("amount")), dec(price.get("basis_quantity"))
        per_unit = (amount / basis_q) if (amount is not None and basis_q not in (None, 0) and price.get("basis_unit") == row["unit"]) else None
        usd = price.get("currency") == "USD"
        stock, moq = dec(row["stock"]), dec(row["moq"])
        viol = []
        for key, val in q["constraints"].items():
            if key == "unit" and row["unit"] != val: viol.append("unit")
            elif key == "market_code" and int(row["market_code"]) != int(val): viol.append("market_code")
            elif key == "exclude_market_code" and int(row["market_code"]) == int(val): viol.append("exclude_market_code")
            elif key == "max_unit_price_usd" and not (usd and per_unit is not None and per_unit <= Decimal(str(val))): viol.append("max_unit_price_usd")
            elif key == "lt_unit_price_usd" and not (usd and per_unit is not None and per_unit < Decimal(str(val))): viol.append("lt_unit_price_usd")
            elif key == "min_stock" and not (stock is not None and stock >= Decimal(str(val))): viol.append("min_stock")
            elif key == "max_moq" and not (moq is not None and moq <= Decimal(str(val))): viol.append("max_moq")
            elif key == "lt_moq" and not (moq is not None and moq < Decimal(str(val))): viol.append("lt_moq")
            elif key == "status_scope" and val == "active_only" and row["status"] != "active": viol.append("status_scope")
        if not visible:
            exp = "out_of_scope_inactive"
        else:
            exp = "ineligible" if viol else "eligible"
        if exp != r["eligibility"]:
            mism_elig.append((r["query_id"], r["entity_code"], exp, r["eligibility"]))
        elif exp == "ineligible" and sorted(viol) != r["violated_constraints"]:
            mism_viol.append((r["query_id"], r["entity_code"], sorted(viol), r["violated_constraints"]))
        if q["concept"] in qb.CONCEPTS:
            sg = qb.CONCEPTS[q["concept"]][2].get(row["source_product_code"], 0)
            if sg != r["semantic_grade"]:
                mism_sem.append((r["query_id"], r["entity_code"]))
    chk("listing_eligibility_recomputed_from_canonical_equals_stored", mism_elig)
    chk("listing_violated_constraints_recomputed_equal_stored", mism_viol)
    chk("listing_semantic_grade_equals_canonical_product_grade", mism_sem)
    # completeness: every canonical listing of a graded product has a row (nothing silently unjudged)
    missing = []
    have = defaultdict(set)
    for r in list_rows:
        have[r["query_id"]].add(r["entity_id"])
    by_code = tables["listings"].groupby("source_product_code")["external_id"].apply(set).to_dict()
    for q in queries:
        if q["target_grain"] == "listing" and q["concept"] in qb.CONCEPTS:
            graded = qb.CONCEPTS[q["concept"]][2]
            need = set().union(*[by_code.get(c, set()) for c in graded]) if graded else set()
            if need - have[q["query_id"]]:
                missing.append(q["query_id"])
    chk("every_canonical_listing_of_a_graded_product_has_a_judgment", missing)

    comp_rows = [r for r in qrels if r["grain"] == "company"]
    chk("company_rows_exist_with_matching_display_code",
        [r["entity_code"] for r in comp_rows if r["entity_id"] not in companies.index or companies.loc[r["entity_id"], "display_code"] != r["entity_code"]])
    mism_c = []
    for r in comp_rows:
        q = qmeta[r["query_id"]]
        if r["basis"] in ("identifier",):
            continue
        co = companies.loc[r["entity_id"]]
        viol = []
        for key, val in q["constraints"].items():
            if key == "role" and role.get(r["entity_id"]) != val: viol.append("role")
            elif key == "market_code" and int(co["market_code"]) != int(val): viol.append("market_code")
            elif key == "business_type" and co["business_type"] != val: viol.append("business_type")
        if r["basis"] in ("portfolio_join", "constraint_violation") and q["concept"] in qb.CONCEPTS:
            grades = qb.CONCEPTS[q["concept"]][2]
            best = max([grades.get(c, 0) for c in portfolio.get(r["entity_id"], set())] or [0])
            if best != r["semantic_grade"]:
                mism_c.append((r["query_id"], r["entity_code"], "semantic"))
        if r["basis"] in ("portfolio_join", "constraint_violation", "structural_attribute") and (bool(viol) != (r["eligibility"] == "ineligible")):
            mism_c.append((r["query_id"], r["entity_code"], "eligibility"))
    chk("company_semantic_grade_and_eligibility_recomputed_from_canonical_equal_stored", mism_c)
    unit_bad = []
    for r in prod_rows:
        q = qmeta[r["query_id"]]
        if q["concept"].startswith("attr_unit_") and products.loc[r["entity_id"], "unit"] != q["concept"].split("_")[-1]:
            unit_bad.append(r["entity_code"])
    chk("structural_unit_queries_match_canonical_product_unit", unit_bad)
    return out


# ----------------------------------------------------------------------------- English-first coverage
def english_coverage(queries: list[dict]) -> dict:
    """English-scope counts by type x grain x split (non-English queries are preserved but excluded here)."""
    en = [q for q in queries if q["eval_scope"] == ENGLISH_SCOPE]
    table = Counter((q["query_type"], q["target_grain"], q["split"]) for q in en)
    return {"english_queries": len(en), "deferred_non_english_queries": len(queries) - len(en),
            "by_type": dict(Counter(q["query_type"] for q in en)), "by_grain": dict(Counter(q["target_grain"] for q in en)),
            "by_split": dict(Counter(q["split"] for q in en)),
            "held_out_excluded": sorted(q["query_id"] for q in en if q.get("held_out_excluded")),
            "by_split_independent": dict(Counter(q["split"] for q in en if not q.get("held_out_excluded"))),
            "by_type_grain_split": {f"{t}|{g}|{sp}": n for (t, g, sp), n in sorted(table.items())}}


# ----------------------------------------------------------------------------- owner review workflow
CORRECTION_COLUMNS = ("query_id", "entity_id", "owner_grade", "owner_comment")


def apply_owner_corrections(qrels: list[dict], corrections: list[dict], owner: str) -> tuple[list[dict], list[dict]]:
    """Apply owner grade corrections WITHOUT touching the originals. ``corrections`` rows hold query_id, entity_id,
    owner_grade (0-3) and owner_comment. Returns (new qrels, applied log). A corrected row keeps its provenance:
    ``owner_decision`` records old grade, new grade, comment and owner; judgment_status stays ``provisional_generated``
    until the owner writes approval.json for the NEW dataset fingerprint (approval never carries over)."""
    index = {(r["query_id"], r["entity_id"]): i for i, r in enumerate(qrels)}
    new = [dict(r) for r in qrels]
    applied = []
    for c in corrections:
        key = (c["query_id"], c["entity_id"])
        if key not in index:
            raise KeyError(f"correction refers to an unknown judgment {key}; add new rows via the query bank, not here")
        grade = int(c["owner_grade"])
        if grade not in (0, 1, 2, 3):
            raise ValueError(f"owner_grade must be 0-3, got {grade!r}")
        row = new[index[key]]
        applied.append({"query_id": key[0], "entity_id": key[1], "from": row["grade"], "to": grade, "comment": c.get("owner_comment", "")})
        row["owner_decision"] = {"owner": owner, "previous_grade": row["grade"], "grade": grade, "comment": c.get("owner_comment", "")}
        row["grade"], row["grade_name"] = grade, GRADE_NAMES[grade]
        if row["eligibility"] in ("eligible", "not_applicable"):
            row["semantic_grade"] = grade
    return new, applied


def pool_resolution_table(projection: pd.DataFrame) -> pd.DataFrame:
    """The 239 Wave-1 pooling pairs with their v2 resolution (one row per pair): added marginal vs explicitly irrelevant."""
    heading = dict(zip(projection["entity_code"], projection["heading"]))
    rows = []
    for (concept, code), (grade, why) in sorted(pr.ADDED_MARGINAL.items()):
        rows.append({"concept": concept, "label": qb.CONCEPTS[concept][1], "product_code": code, "heading": heading[code], "decision": "added_marginal",
                     "grade": grade, "rationale": why, "concept_used_by_a_query": concept in {s["concept"] for s in qb.SPECS}, "origin": "wave1_flagged"})
    for concept, d in sorted(pr.EXPLICIT_IRRELEVANT.items()):
        for code, why in sorted(d.items()):
            rows.append({"concept": concept, "label": qb.CONCEPTS[concept][1], "product_code": code, "heading": heading[code], "decision": "explicit_irrelevant",
                         "grade": 0, "rationale": why, "concept_used_by_a_query": concept in {s["concept"] for s in qb.SPECS}})
            rows[-1]["origin"] = "v2_new_concept" if code in pr.V2_NEW_IRRELEVANT.get(concept, {}) else "wave1_flagged"
    df = pd.DataFrame(rows).sort_values(["concept", "product_code"]).reset_index(drop=True)
    df["OWNER_decision(keep/overturn)"] = ""
    df["OWNER_grade"] = ""
    return df


# ----------------------------------------------------------------------------- v1 -> v2 development-split change categories
DEV_CATEGORIES = ("A_moved_out_of_dev", "B_moved_into_dev", "C_new_in_dev", "D_definition_changed", "E_graded_judgments_changed",
                  "F_only_explicit_grade0_rows_added", "G_unchanged")


def dev_change_categories(base_queries: list[dict], base_qrels: list[dict], queries: list[dict], qrels: list[dict]) -> dict[str, str]:
    """Mutually exclusive category of every query that is in the v1 development split OR the v2 development split.
    Precedence A > B > C > D > E > F > G, so each query is counted exactly once:
    A moved dev->test; B moved test->dev; C new; D same split but definition/constraints changed; E same definition but a graded
    judgment (grade of an existing row, or the set of positive rows) changed; F only explicit grade-0 rows were added (no metric can move);
    G identical. Only A-E can change a re-run of NB03's metrics."""
    bq = {q["query_id"]: q for q in base_queries}
    nq = {q["query_id"]: q for q in queries}
    v1, v2 = {i for i, q in bq.items() if q["split"] == "dev"}, {i for i, q in nq.items() if q["split"] == "dev"}
    keys = ("text", "constraints", "target_grain", "query_type", "expected_behavior", "unsupported_constraints")
    rows = lambda qs, qid: {r["entity_id"]: r["grade"] for r in qs if r["query_id"] == qid}
    out: dict[str, str] = {}
    for qid in sorted(v1 | v2):
        old, new = rows(base_qrels, qid), rows(qrels, qid)
        if qid in v1 and qid not in v2:
            out[qid] = DEV_CATEGORIES[0]
        elif qid in v2 and qid in bq and qid not in v1:
            out[qid] = DEV_CATEGORIES[1]
        elif qid not in bq:
            out[qid] = DEV_CATEGORIES[2]
        elif {k: bq[qid][k] for k in keys} != {k: nq[qid][k] for k in keys}:
            out[qid] = DEV_CATEGORIES[3]
        elif {e: g for e, g in old.items() if g > 0} != {e: g for e, g in new.items() if g > 0} or any(new[e] != g for e, g in old.items() if e in new):
            out[qid] = DEV_CATEGORIES[4]
        elif old != new:
            out[qid] = DEV_CATEGORIES[5]
        else:
            out[qid] = DEV_CATEGORIES[6]
    return out


# ----------------------------------------------------------------------------- deterministic build (shared by NB02 and the CLI)
def build_v2(tables: dict, release_id: str, *, seed: int, test_fraction: float, baseline_dir: Path):
    """Returns (queries, qrels, split_corrections, projections). Pure function of the release tables, the query bank and the v1 baseline."""
    from .projections import build_all_projections
    projections = build_all_projections(tables, release_id)
    base = []
    for name in ("queries_dev", "queries_test"):
        base += [json.loads(line) for line in (Path(baseline_dir) / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    corrections: list = []
    queries, qrels = draft_dataset(projections, tables["markets"], seed=seed, test_fraction=test_fraction,
                                   pinned_family_splits=pinned_splits_from(base), corrections_out=corrections)
    return queries, qrels, corrections, projections


def write_core_files(queries: list[dict], qrels: list[dict], outdir: Path, projection: pd.DataFrame) -> dict[str, str]:
    """Write the hash-sensitive core files (LF, sorted keys) and return {name: sha256}. Used by NB02 and by the independent-build CLI."""
    from .config import write_jsonl
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("queries_dev", [q for q in queries if q["split"] == "dev"]), ("queries_test", [q for q in queries if q["split"] == "test"]),
                       ("qrels_dev", [r for r in qrels if r["split"] == "dev"]), ("qrels_test", [r for r in qrels if r["split"] == "test"])):
        write_jsonl(outdir / f"{name}.jsonl", rows)
    pool_resolution_table(projection).to_csv(outdir / "ground_truth_audit_239.csv", index=False, encoding="utf-8-sig", lineterminator=chr(10))
    core = ("queries_dev.jsonl", "queries_test.jsonl", "qrels_dev.jsonl", "qrels_test.jsonl", "ground_truth_audit_239.csv")
    return {name: hashlib.sha256((outdir / name).read_bytes()).hexdigest() for name in core}


def main(argv: list[str] | None = None) -> int:
    """``python -m globiq_search.evalset --out DIR``: independent, read-only rebuild of the core evaluation files."""
    import sys
    from . import config as cfg, loader, release
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[argv.index("--out") + 1])
    config = cfg.load_config()
    root = cfg.resolve_data_root(config)
    release.verify_release(root, config, validate_schema=False)
    tables = loader.load_release_tables(root, config)
    queries, qrels, _, projections = build_v2(tables, config["documented_release_id"], seed=config["seed"], test_fraction=config["split"]["test_fraction"],
                                              baseline_dir=cfg.ARTIFACTS / "evaluation" / "baseline_v1")
    hashes = write_core_files(queries, qrels, out, projections["product"])
    print(json.dumps(hashes, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def sensitivity_grade1_qrels(queries: list[dict], qrels: list[dict]) -> list[dict]:
    """OPTIONAL sensitivity variant (never the baseline): the three borderline pool judgments raised from grade 0 to grade 1 where the
    row is a plain explicit irrelevance (constraints cannot make a grade-1 row eligible or not). Returns a modified COPY."""
    concept_of = {q["query_id"]: q["concept"] for q in queries}
    out = []
    for r in qrels:
        r = dict(r)
        code = r["entity_code"] if r["grain"] == "product" else r.get("product_code")
        if r["basis"] == "pool_review" and (concept_of[r["query_id"]], code) in pr.SENSITIVITY_GRADE1:
            r["grade"] = r["semantic_grade"] = 1
            r["grade_name"] = GRADE_NAMES[1]
            r["judgment_kind"] = "marginal"
            r["rationale"] = "SENSITIVITY VARIANT (grade 1): " + pr.SENSITIVITY_GRADE1[(concept_of[r["query_id"]], code)]
        out.append(r)
    return out


def english_dev_reconciliation(queries: list[dict], qrels: list[dict], split: str = "dev") -> dict:
    """Reconcile the English queries of a split with the metric-eligible set, from labels alone (no retrieval, no scoring).
    Exclusion reasons are mutually exclusive: deferred non-English (reported separately), held-out excluded, no_match, clarification,
    results-but-no-relevant, then eligible. Also returns the metric-specific denominators."""
    positives = Counter(r["query_id"] for r in qrels if r["grade"] >= 2)
    en = [q for q in queries if q["split"] == split and q["eval_scope"] == ENGLISH_SCOPE]
    reasons = Counter()
    eligible_ids = []
    for q in en:
        if q.get("held_out_excluded"):
            reasons["held_out_excluded"] += 1
        elif q["expected_behavior"] == "no_match":
            reasons["no_match (scored separately: false-positive rate, judged_distractor@k)"] += 1
        elif q["expected_behavior"] == "clarification":
            reasons["ambiguous / clarification (scored separately)"] += 1
        elif positives[q["query_id"]] == 0:
            reasons["results but no relevant item"] += 1
        else:
            reasons["metric-eligible"] += 1
            eligible_ids.append(q["query_id"])
    k_ok = lambda k: sum(1 for i in eligible_ids if positives[i] >= 1)
    return {"split": split, "english_queries": len(en), "reasons": dict(reasons), "eligible": len(eligible_ids), "eligible_by_type": dict(Counter(next(q["query_type"] for q in en if q["query_id"] == i) for i in eligible_ids)),
            "eligible_by_grain": dict(Counter(next(q["target_grain"] for q in en if q["query_id"] == i) for i in eligible_ids)),
            "denominators": {"precision@k (k=5,10)": len(eligible_ids), "recall@k (k=5,10)": k_ok(5), "mrr": len(eligible_ids), "ndcg@k (k=5,10)": k_ok(10)},
            "eligible_with_fewer_relevant_than_5": sum(1 for i in eligible_ids if positives[i] < 5), "eligible_with_fewer_relevant_than_10": sum(1 for i in eligible_ids if positives[i] < 10)}
