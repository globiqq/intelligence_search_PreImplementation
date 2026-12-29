"""NB06. Rank fusion, guarded exact routing and provisional decisions."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from .eligibility import assess, State


def fuse(lexical, dense, *, allowed, depth=10, k=60, weight=None):
    """Missing ranks contribute zero. Constant nonempty lists contribute one before weighting."""
    if k < 0 or depth < 1 or (weight is not None and not 0 <= weight <= 1):
        raise ValueError("Invalid fusion parameters")
    scores = defaultdict(float)
    for source, items in enumerate((lexical, dense)):
        candidates = {}
        for key, value in items:
            if key in allowed and isfinite(value):
                candidates.setdefault(key, value)
        pairs = list(candidates.items())[:depth]
        if not pairs:
            continue
        lo, hi = min(v for _, v in pairs), max(v for _, v in pairs)
        for rank, (key, value) in enumerate(pairs, 1):
            if weight is None:
                scores[key] += 1 / (k + rank)
            else:
                factor = weight if source == 0 else 1 - weight
                if factor:
                    scores[key] += factor * ((value - lo) / (hi - lo) if hi > lo else 1)
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))


@dataclass
class Result:
    status: str
    reason: str
    hits: list


def decide(q, lexical, dense, *, allowed, threshold=0., margin=0., **fusion):
    if q.unsupported:
        return Result("UNSUPPORTED_CONSTRAINTS", ",".join(q.unsupported), [])
    if q.ambiguity:
        return Result("CLARIFICATION_REQUIRED", ",".join(q.ambiguity), [])
    lex = [(i, s) for i, s in lexical if i in allowed]
    sem = [(i, s) for i, s in dense if i in allowed]
    if q.exact_identifier:
        return Result("RESULTS", "identifier", lex) if lex else Result("NO_MATCH", "identifier_absent", [])
    if not lex and not sem:
        return Result("NO_MATCH", "no_evidence", [])
    agreement = bool(lex and sem and lex[0][0] == sem[0][0])
    if not lex and sem[0][1] < threshold:
        return Result("NO_MATCH", "weak_dense_only", [])
    if not lex and len(sem) > 1 and sem[0][1] - sem[1][1] < margin:
        return Result("CLARIFICATION_REQUIRED", "small_margin", [])
    if lex and not sem:
        return Result("RESULTS", "lexical", lex)
    return Result("RESULTS", "agreement" if agreement else "fusion", fuse(lex, sem, allowed=allowed, **fusion))


def search(q, rows, revision, allowed, lexical, dense=None, units=None, **policy):
    """Rankers receive the permitted candidate mask before top-k selection."""
    if q.unsupported or q.ambiguity:
        return decide(q, [], [], allowed=set())
    candidates, unknown = set(), False
    for row in rows:
        key = row["entity_id"]
        if key not in allowed:
            continue
        result = assess(row, q, revision, authorized=True, units=units)
        if result.state == State.UNKNOWN:
            unknown = True
        if result.state == State.ELIGIBLE:
            candidates.add(key)
    if not candidates:
        if unknown:
            return Result("UNKNOWN", "unverifiable_eligibility", [])
        return Result("NO_MATCH", "no_eligible_listing" if q.target_grain == "listing" else "empty_scope", [])
    if q.exact_identifier:
        code = q.exact_identifier
        hits = sorted((row["entity_id"], 1.) for row in rows if row["entity_id"] in candidates
                      and (row["entity_code"] == code or (len(code) == 4 and row["entity_code"].startswith(code))))
        return decide(q, hits, [], allowed=candidates)
    if not q.semantic_query:
        return Result("RESULTS", "filters_only", [(i, 0.) for i in sorted(candidates)])
    lex = lexical(q.semantic_query, candidates)
    sem = dense(q.semantic_query, candidates) if dense else []
    return decide(q, lex, sem, allowed=candidates, **policy)
