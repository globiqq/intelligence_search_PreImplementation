"""Semantic data-quality diagnostics for the searchable text representations.

TF-IDF cosine similarity is used here ONLY as a descriptive diagnostic of how repetitive the text is. It says nothing
about how well an embedding model would separate the documents.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .textnorm import N1, normalize_text, tokenize

TEMPLATE_DF = 0.25          # a token present in >= 25% of documents is "template-like"


def duplicate_stats(texts: pd.Series) -> dict:
    """Exact-duplicate statistics over a series of texts (one row per entity)."""
    counts = texts.value_counts()
    groups = counts[counts > 1]
    n = len(texts)
    return {"records": n, "unique_texts": int(counts.size), "distinct_ratio": round(counts.size / n, 4) if n else None,
            "duplicate_groups": int(groups.size), "records_in_duplicate_groups": int(groups.sum()),
            "records_in_duplicate_groups_pct": round(100 * float(groups.sum()) / n, 1) if n else None,
            "largest_duplicate_group": int(counts.iloc[0]) if n and counts.iloc[0] > 1 else 1,
            "singleton_texts": int((counts == 1).sum()), "empty_texts": int((texts.str.strip() == "").sum())}


def duplicate_kind(df: pd.DataFrame, text_col: str, parent_col: str | None) -> dict:
    """Separate duplicate *text* from duplicate *entities*.

    For every duplicate-text group: if all members share the same ``parent_col`` value (e.g. several supplier listings of
    one product) the repetition is legitimate inherited text; otherwise distinct parents (distinct products/companies)
    share one text, i.e. the representation cannot tell different entities apart.
    """
    groups = df.groupby(text_col)
    same_parent = cross_parent = same_parent_records = cross_parent_records = 0
    for _, members in groups:
        if len(members) < 2:
            continue
        if parent_col is not None and members[parent_col].nunique() == 1:
            same_parent += 1; same_parent_records += len(members)
        else:
            cross_parent += 1; cross_parent_records += len(members)
    return {"groups_same_parent_legitimate": same_parent, "records_same_parent": same_parent_records,
            "groups_across_distinct_entities": cross_parent, "records_across_distinct_entities": cross_parent_records}


def exact_text_evidence(df: pd.DataFrame, text_col: str, parent_col: str | None) -> dict:
    """Exact-equality evidence for "identical text" claims (SHA-256 of the UTF-8 text; NO similarity measure involved).

    Reports, per representation: how many records have at least one other record with a byte-identical text (a "twin"),
    whether every parent (e.g. product) has exactly one text across its children, and how many identical-text groups
    span more than one parent. Hash equality is cross-checked against plain string equality.
    """
    import hashlib
    texts = df[text_col]
    hashes = texts.map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    size = hashes.map(hashes.value_counts())
    out = {"records": int(len(df)), "distinct_texts_by_hash": int(hashes.nunique()), "distinct_texts_by_string": int(texts.nunique()),
           "hash_equals_string_equality": bool(hashes.nunique() == texts.nunique() and
                                               pd.concat([hashes, texts], axis=1).drop_duplicates().shape[0] == hashes.nunique()),
           "records_with_identical_text_twin": int((size > 1).sum()), "records_without_twin": int((size == 1).sum())}
    if parent_col is not None:
        per_parent = hashes.groupby(df[parent_col]).nunique()
        parents_per_hash = df[parent_col].groupby(hashes).nunique()
        out.update({"parents": int(per_parent.size), "parents_with_a_single_text": int((per_parent == 1).sum()),
                    "parents_with_several_texts": int((per_parent > 1).sum()),
                    "hashes_spanning_several_parents": int((parents_per_hash > 1).sum()),
                    "records_in_cross_parent_hash_groups": int(hashes.map(parents_per_hash).gt(1).sum())})
    return out


def _similarity(texts: pd.Series) -> np.ndarray:
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)
    X = vec.fit_transform(texts.map(lambda t: normalize_text(t, N1)))
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, -1.0)          # exclude self; -1 so an all-different row cannot win
    return S


def nn_similarity(texts: pd.Series, parents: pd.Series | None = None) -> dict:
    """Nearest-neighbour TF-IDF cosine. With ``parents`` a second statistic excludes neighbours of the same parent
    (e.g. sibling listings of one product), measuring distinctiveness between genuinely different entities."""
    S = _similarity(texts)
    nn = S.max(axis=1)
    nn = np.clip(nn, 0.0, 1.0)

    def stats(values: np.ndarray) -> dict:
        return {"mean": round(float(values.mean()), 4), "median": round(float(np.median(values)), 4),
                "p90": round(float(np.percentile(values, 90)), 4), "p95": round(float(np.percentile(values, 95)), 4),
                "min": round(float(values.min()), 4), "max": round(float(values.max()), 4),
                "share_identical_text_neighbour_pct": round(100 * float((values >= 0.9999).mean()), 1)}

    out = {"nearest_neighbour": stats(nn)}
    if parents is not None:
        codes = parents.to_numpy()
        masked = S.copy()
        masked[codes[:, None] == codes[None, :]] = -1.0
        other = np.clip(masked.max(axis=1), 0.0, 1.0)
        out["nearest_neighbour_other_parent"] = stats(other)
    return out


def text_stats(texts: pd.Series) -> dict:
    tokens = texts.map(lambda t: tokenize(t, N1))
    flat = Counter(t for ts in tokens for t in ts)
    total = sum(flat.values())
    lengths = texts.str.len()
    doc_freq = Counter(t for ts in tokens for t in set(ts))
    template = {t for t, n in doc_freq.items() if n / len(texts) >= TEMPLATE_DF}
    template_share = float(np.mean([sum(t in template for t in ts) / len(ts) if ts else 0.0 for ts in tokens]))
    return {"chars_mean": round(float(lengths.mean()), 1), "chars_median": float(lengths.median()),
            "tokens_mean": round(float(tokens.map(len).mean()), 1), "tokens_median": float(tokens.map(len).median()),
            "vocabulary": len(flat), "type_token_ratio": round(len(flat) / total, 4) if total else None,
            "hapax_share_of_vocab": round(sum(v == 1 for v in flat.values()) / len(flat), 3) if flat else None,
            "template_like_token_types": len(template), "template_token_share_of_text_pct": round(100 * template_share, 1)}


def repeated_phrases(texts: pd.Series, n: int = 3, top: int = 6, min_doc_share: float = 0.0) -> pd.DataFrame:
    """Most widespread word n-grams (document frequency), a direct view of boilerplate."""
    counter: Counter = Counter()
    for t in texts:
        toks = tokenize(t, N1)
        counter.update({" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)})
    rows = [{"phrase": p, "documents": c, "doc_share_pct": round(100 * c / len(texts), 1)} for p, c in counter.most_common(top)
            if c / len(texts) >= min_doc_share]
    return pd.DataFrame(rows, columns=["phrase", "documents", "doc_share_pct"])


def field_presence(df: pd.DataFrame, fields: dict[str, str]) -> pd.DataFrame:
    """Share of records where each descriptive source column is present (non-empty after stripping)."""
    rows = []
    for label, column in fields.items():
        s = df[column]
        empty = s.map(lambda v: v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, (str, list, tuple)) and len(v) == 0)
                      or (isinstance(v, str) and not v.strip()))
        rows.append({"field": label, "column": column, "present": int((~empty).sum()), "missing": int(empty.sum()),
                     "present_pct": round(100 * float((~empty).mean()), 1)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- language / script scope
def _leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _leaves(v)


def script_of(text: str) -> set[str]:
    """Unicode scripts present among the letters of ``text`` (by the first word of each character's Unicode name)."""
    found = set()
    for ch in text:
        if ch.isalpha():
            found.add(unicodedata.name(ch, "UNKNOWN").split()[0])
    return found


MOJIBAKE = re.compile(r"Ã|Â|â€")


def script_scan(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per table: string cells inspected and how many contain Arabic / non-Latin letters / non-ASCII / mojibake.

    The result is scoped to exactly the tables and columns passed in; absence of Arabic is a statement about THOSE cells.
    """
    rows = []
    for name, df in tables.items():
        cells = arabic = non_latin = non_ascii = moji = 0
        for column in df.columns:
            for value in df[column]:
                for s in _leaves(value):
                    cells += 1
                    scripts = script_of(s)
                    arabic += "ARABIC" in scripts
                    non_latin += bool(scripts - {"LATIN"})
                    non_ascii += not s.isascii()
                    moji += bool(MOJIBAKE.search(s))
        rows.append({"table": name, "columns": len(df.columns), "string_cells_inspected": cells, "cells_with_arabic": arabic,
                     "cells_with_non_latin_letters": non_latin, "cells_with_non_ascii": non_ascii, "cells_with_mojibake_marker": moji})
    return pd.DataFrame(rows)
