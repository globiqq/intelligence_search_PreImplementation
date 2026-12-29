"""NB08 immutable, content-addressed snapshots with exact vector lookup."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def mapping(rows, spec):
    """Hash exactly the prefixed text the encoder receives, preserving all IDs."""
    ids, texts = {}, {}
    for row in sorted(rows, key=lambda x: x["entity_id"]):
        key = row["entity_id"]
        if key in ids:
            raise ValueError("Duplicate entity")
        text = spec["document_prefix"] + row["text_" + spec["representation"]]
        token = digest(encode([spec, text]))
        ids[key], texts[token] = token, text
    return ids, texts


def publish(root, rows, revision, spec, encoder=None, previous=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda x: x["entity_id"])
    if not revision or any(r["release_id"] != revision for r in rows):
        raise ValueError("Stale rows")
    ids, texts = mapping(rows, spec)
    cached = previous["vectors"] if previous else {}
    vectors = {k: cached[k] for k in texts if k in cached}
    missing = [k for k in texts if k not in cached]
    if encoder and missing:
        batch = np.asarray(encoder([texts[k] for k in missing]), dtype=np.float32)
        if batch.shape != (len(missing), spec["dimension"]) or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid vectors")
        vectors.update(zip(missing, batch.tolist()))
    if vectors and len(vectors) != len(texts):
        raise ValueError("Incomplete refresh")
    body = encode(dict(version=1, revision=revision, spec=spec, rows=rows, ids=ids, vectors=vectors))
    stamp = digest(body)
    for dest, data in ((root / (stamp + ".json"), body), (root / "CURRENT", stamp.encode())):
        with NamedTemporaryFile(dir=root, delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, dest)
    return stamp


def read(root, revision, spec):
    root = Path(root)
    stamp = (root / "CURRENT").read_text(encoding="ascii")
    if len(stamp) != 64 or any(c not in "0123456789abcdef" for c in stamp):
        raise ValueError("Invalid pointer")
    data = (root / (stamp + ".json")).read_bytes()
    obj = json.loads(data)
    if digest(data) != stamp or obj["revision"] != revision or obj["spec"] != spec or obj["version"] != 1:
        raise ValueError("Stale or corrupt index")
    return obj


def nearest(snapshot, query, allowed, limit=10, offset=0):
    if not snapshot["vectors"]:
        if not snapshot["ids"]:
            return []
        raise ValueError("Dense index unavailable")
    if offset < 0 or limit < 1:
        raise ValueError("Invalid page")
    entries = [(i, k) for i, k in snapshot["ids"].items() if i in allowed]
    tokens = list(dict.fromkeys(k for _, k in entries))
    if not tokens:
        return []
    matrix = np.asarray([snapshot["vectors"][k] for k in tokens], dtype=np.float32)
    scores = dict(zip(tokens, matrix @ np.asarray(query, dtype=np.float32)))
    return sorted(((i, float(scores[k])) for i, k in entries),
                  key=lambda p: (-p[1], p[0]))[offset:offset + limit]
