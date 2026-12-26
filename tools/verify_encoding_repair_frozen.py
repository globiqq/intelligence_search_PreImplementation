"""Run from the workspace root (set GLOBIQ_DATA_ROOT if the data repo is elsewhere): python -X utf8 tools/verify_encoding_repair_frozen.py
Old (unrepaired) vs new (repaired) projections: exhaustive ranking comparison over ALL dev queries,
every frozen config, with the representation swapped through A/B/C/C_lite (D is not supported by the lexical rankers). Read-only; no model, no qrels change."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.abspath("src"))
from globiq_search import config as cfgmod, loader, projections as P, textnorm
from globiq_search.benchmark import Retriever, RunConfig

C = cfgmod.load_config(); root = cfgmod.resolve_data_root(C)
T = loader.load_release_tables(root, C)
new = P.build_all_projections(T, C["documented_release_id"])
orig = P.repair_mojibake
P.repair_mojibake = lambda v: (v, False)
old = P.build_all_projections(T, C["documented_release_id"])
P.repair_mojibake = orig
diff_cols = {g: [c for c in new[g].columns if not new[g][c].equals(old[g][c])] for g in new}
print("columns that differ old->new:", diff_cols)
print("rows that differ (company):", sorted(new["company"].loc[new["company"].text_C != old["company"].text_C, "entity_code"]))

EVAL = cfgmod.ARTIFACTS / "evaluation"; LEX = cfgmod.ARTIFACTS / "lexical"
DEV = cfgmod.read_jsonl(EVAL / "queries_dev.jsonl")
FROZEN = json.loads((LEX / "frozen_lexical_config.json").read_text(encoding="utf-8"))
r_old, r_new = Retriever(old, textnorm.NORMALIZATIONS), Retriever(new, textnorm.NORMALIZATIONS)
tot = same = 0; changed = []
for name, c in FROZEN["configs"].items():
    for rep in ("A", "B", "C", "C_lite"):
        cfg = RunConfig(c["method"], rep, c["norm"], c["spell"], tuple(c["weights"].items()), tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in c["params"].items()), c["apply_filters"])
        for q in DEV:
            a = [(i, round(s, 12)) for i, s in r_old.search(q, cfg, k=100)]
            b = [(i, round(s, 12)) for i, s in r_new.search(q, cfg, k=100)]
            tot += 1; same += a == b
            if a != b:
                changed.append((name, rep, q["query_id"], q.get("grain"), [i for i, _ in a] == [i for i, _ in b]))
print(f"dev queries x frozen configs x representations: {tot} runs, identical ranked lists AND scores: {same}")
frozen_reps = sorted({(n, c["representation"]) for n, c in FROZEN["configs"].items()})
print("frozen config representations:", frozen_reps)
print("changed runs in the frozen representations:", [x for x in changed if x[1] == dict(frozen_reps).get(x[0])])
print("changed runs (other representations):", len(changed), "| by (config, rep):", sorted({(x[0], x[1]) for x in changed}), "| ids-only order identical in all:", all(x[4] for x in changed))
print("example:", changed[:3])

