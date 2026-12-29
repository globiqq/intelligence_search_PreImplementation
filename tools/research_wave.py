"""Development-only experiments for NB05–08. Evaluation labels never enter parse()."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import re
import sqlite3
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from globiq_search import config as c, release, snapshot
from globiq_search.benchmark import Retriever, RunConfig, qrels_index, METRIC_KEYS
from globiq_search.eligibility import assess, State
from globiq_search.hybrid import decide, fuse, search, Result
from globiq_search.metrics import evaluate_ranking
from globiq_search.textnorm import NORMALIZATIONS
from globiq_search.understanding import parse, Bound, Request

A = c.ARTIFACTS
E = A / "evaluation"
M = A / "embeddings_multilingual"
FINGERPRINT = "sha256:4ddc77f3cb18f4bda45598a0341776cbae7e61c121ed6a044e5579bbc44306f3"
SMALL = "multilingual-e5-small/C_lite"
BASE = "multilingual-e5-base/C_lite"
LEX = "exact_then_bm25"
SEED = 20260101


def check(value, msg):
    if not value:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return snapshot.digest(path.read_bytes())


def timing(values):
    return {f"p{p}_ms": round(float(np.percentile(values, p)), 5) for p in (50, 95, 99)}


def binary(actual, predicted):
    hit = len(actual & predicted)
    return dict(gold=len(actual), predicted=len(predicted), tp=hit,
                precision=hit/len(predicted) if predicted else None,
                recall=hit/len(actual) if actual else None,
                f1=2*hit/(len(actual)+len(predicted)) if actual or predicted else None)


def fields(q):
    out = {k: getattr(q, k) for k in ("role", "unit", "business_type") if getattr(q, k)}
    if q.markets:
        out["market_code"] = q.markets[0]
    if q.excluded:
        out["exclude_market_code"] = q.excluded[0]
    if q.active:
        out["status_scope"] = "active_only"
    for field, suffix in (("price", "unit_price_usd"), ("moq", "moq"), ("stock", "stock"), ("quantity", "quantity")):
        b = getattr(q, field)
        if b:
            prefix = {"le": "max", "ge": "min"}.get(b.operator, b.operator)
            out[prefix + "_" + suffix] = b.value
    return out


def entities(qid, data):
    return {(qid, k, str(Decimal(str(v)).normalize()) if k.endswith(("usd", "moq", "stock")) else str(v))
            for k, v in data.items()}


class Study:
    def __init__(self):
        cfg = c.load_config()
        self.root = c.resolve_data_root(cfg)
        validation = release.verify_release(self.root, cfg)
        self.release = cfg["documented_release_id"]
        self.directory = self.root / "data/synthetic/releases" / self.release
        self.nb04 = load(M / "multilingual_run_record.json")
        manifest = load(E / "evaluation_manifest.json")
        approval = load(E / "approval.json")
        check(approval["approved"] and approval["dataset_fingerprint"] == manifest["dataset_fingerprint"]
              == self.nb04["dataset_fingerprint"] == FINGERPRINT, "Approval mismatch")
        check(validation["all_passed"] and validation["research_release_fingerprint"] ==
              self.nb04["release_fingerprint"] == manifest["release_fingerprint"], "Release mismatch")
        self.pins = {}
        def verify(path, expected):
            check(sha(path) == expected, str(path))
            self.pins[path.relative_to(A).as_posix()] = expected
        verify(M/"multilingual_run_record.json","30aa428016f9faf251ad60a02b416cca354eeada359364e38057b469bf03da53")
        for key in ("queries_dev.jsonl", "qrels_dev.jsonl"):
            verify(E/key, manifest["files"][key])
            check(self.nb04["input_sha256"][key] == manifest["files"][key], key)
        self.queries = c.read_jsonl(E/"queries_dev.jsonl")
        self.qrels = c.read_jsonl(E/"qrels_dev.jsonl")
        check(all(q["split"] == "dev" and not q.get("held_out_excluded") for q in self.queries + self.qrels), "Scope")
        self.grades = {m: qrels_index(self.qrels, m) for m in ("commercial", "semantic")}
        self.rows = {}
        for grain, stamp in self.nb04["projection_sha256"].items():
            path = A / "projections" / f"{grain}_projection.jsonl"
            verify(path, stamp)
            records = c.read_jsonl(path)
            if grain == "listing":
                self.all_listings = {r["entity_id"]: r for r in records}
            self.rows[grain] = [x for x in records if x.get("catalog_visible", True)]
        commercial = self.root/"configs/synthetic/commercial.v1.json"
        self.pins["data/commercial.v1.json"] = sha(commercial)
        check(sha(commercial) == "535310c23c23715e5d82c9b8b905227727710c4dce3c2576d9e92b4e7ebf6d2f", "Commercial configuration drift")
        self.units = load(commercial)["units"]
        permitted = {x["entity_id"]: x["allowed_uoms"] for x in self.rows["product"]}
        for row in self.all_listings.values():
            row["allowed_uoms"] = permitted[row["product_id"]]
        self.by_id = {x["entity_id"]: x for rows in self.rows.values() for x in rows}
        frozen = A / "lexical/frozen_lexical_config.json"
        verify(frozen, self.nb04["frozen_lexical_sha256"])
        check(load(frozen)["dataset_fingerprint"] == FINGERPRINT, "Lexical mismatch")
        cfg = load(frozen)["configs"][LEX]
        for key in ("weights", "params"):
            cfg[key] = tuple(cfg[key].items())
        self.cfg = RunConfig(**cfg)
        self.names = {r["name"].casefold(): g for g in ("product", "company") for r in self.rows[g]}
        # Single words shared by different catalog headings need disambiguation.
        headings = defaultdict(set)
        for r in self.rows["product"]:
            for word in re.findall("[a-z]+", r["description"].casefold()):
                headings[word].add(r["entity_code"][:4])
        self.broad = {word for word, codes in headings.items() if len(codes) > 1}
        self.markets = {r["name"]: r["code"] for r in load(self.directory/"markets.json")["records"]}
        self.markets.update({"مصر":818, "الجزائر":12, "البرازيل":76, "المغرب":504, "تركيا":792})
        self.identity = dict(dataset=FINGERPRINT, release=self.release, consumer_checks=len(validation["checks"]),
                             dev=Counter(q["language"] for q in self.queries), mixed=0)
        self.spec = dict(self.nb04["model_specs"]["multilingual-e5-small"], representation="C_lite", preprocessing="NB01")
        self.scores, self.rankings = [], []

    def setup(self):
        self.retriever = Retriever({g: pd.DataFrame(rows) for g, rows in self.rows.items()}, NORMALIZATIONS)
        self.indices = {g: self.retriever.index(g, self.cfg) for g in self.rows}

    def interpret(self, text):
        return parse(text, self.markets, self.names, self.broad)

    def save(self, name, data):
        (self.out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str)
                                   + "\n", encoding="utf8", newline="\n")

    def csv(self, name, data):
        pd.DataFrame(data).to_csv(self.out/name, index=False, lineterminator="\n")

    def parsing(self):
        labels, predictions, errors, summary = [], [], [], {}
        for lang in ("en", "ar"):
            actual, predicted, unsupported, detected, clarify, asked = (set() for _ in range(6))
            latency, hits = [], Counter()
            for q in self.queries:
                if q["language"] != lang:
                    continue
                qid = q["query_id"]
                label = {k:q[k] for k in ("query_id", "language", "target_grain", "intent", "constraints",
                                            "unsupported_constraints", "expected_behavior")}
                labels.append(label)
                start = perf_counter()
                p = self.interpret(q["text"])
                latency.append(1000*(perf_counter()-start))
                predictions.append(dict(query_id=qid, **asdict(p),
                    provenance={"explicit": sorted({s[0] for s in p.spans}),
                                "inferred": ["intent", "target_grain"], "absent": "unknown"}))
                a, b = entities(qid, q["constraints"]), entities(qid, fields(p))
                actual.update(a)
                predicted.update(b)
                for truth, group in [(q["unsupported_constraints"], unsupported), (p.unsupported, detected),
                                     (q["expected_behavior"] == "clarification", clarify), (p.ambiguity, asked)]:
                    if truth:
                        group.add(qid)
                for k, ok in (("grain", p.target_grain == q["target_grain"]), ("intent", p.intent == q["intent"]),
                              ("constraints", a == b), ("unsupported", (qid in unsupported) == (qid in detected)),
                              ("clarification", (qid in clarify) == (qid in asked))):
                    hits[k] += int(ok)
                    if not ok:
                        errors.append(dict(query_id=qid, field=k, missing=sorted(a-b), extra=sorted(b-a)))
            operators = {(i, k) for i,k,v in actual if k.startswith(("lt_", "max_", "min_"))}
            observed = {(i,k) for i,k,v in predicted}
            summary[lang] = dict(n=len(latency), accuracy={k:v/len(latency) for k,v in hits.items()},
                                 entities=binary(actual, predicted), operators_correct=len(operators & observed),
                                 operators_total=len(operators), unsupported=binary(unsupported, detected),
                                 clarification=binary(clarify, asked), **timing(latency))
        self.save("labels.json", labels)
        self.save("predictions.json", predictions)
        self.csv("errors.csv", errors)
        return summary

    def record(self, q, method, mode, result, elapsed=None):
        qid = q["query_id"]
        grades = self.grades[mode][qid]
        ranked = result.hits[:10]
        metrics = evaluate_ranking([i for i,s in ranked], grades)
        self.scores.append(dict(query_id=qid, method=method, mode=mode, grain=q["target_grain"],
                                language=q["language"], family=q["family"], kind=q["query_type"],
                                expected=q["expected_behavior"], behavior=result.status, reason=result.reason,
                                elapsed_ms=elapsed, **metrics))
        for rank, (i, s) in enumerate(ranked, 1):
            self.rankings.append(dict(query_id=qid, query=q["text"], method=method, rank=rank, entity_id=i,
                                      grain=self.by_id[i]["grain"], name=self.by_id[i]["name"], score=s,
                                      grade=grades.get(i), semantic_grade=self.grades["semantic"][qid].get(i)))

    def aggregate(self):
        scores = pd.DataFrame(self.scores)
        self.csv("per_query.csv", scores)
        self.csv("rankings.csv", self.rankings)
        eligible = scores[(scores.expected == "results") & scores.has_relevant]
        for group in ([], ["grain"], ["kind"]):
            table = eligible.groupby(["language", "method", *group])[METRIC_KEYS].mean()
            table["n"] = eligible.groupby(["language","method",*group]).size()
            self.csv("metrics_" + (group or ["overall"])[0] + ".csv", table.reset_index())
        behavior = []
        for (lang, method), group in scores.groupby(["language","method"]):
            for exp, status in [("no_match","NO_MATCH"), ("clarification","CLARIFICATION_REQUIRED"), ("results","RESULTS")]:
                a = set(group[group.expected == exp].query_id)
                b = set(group[group.behavior == status].query_id)
                behavior.append(dict(language=lang, method=method, expected=exp, false_accept=len(b-a),
                                     false_reject=len(a-b), **binary(a,b)))
        self.csv("behavior.csv", behavior)
        return eligible

    def hybrid(self):
        self.setup()
        path = M/"dev_top10_rankings.csv"
        check(sha(path) == "877f2c6d9c192626b22c57d9db6ebb528fbbe24d54f6f234c468a2cecd659acf", "Rank cache drift")
        self.pins[path.relative_to(A).as_posix()] = sha(path)
        cache = defaultdict(list)
        queries = {q["query_id"]:q for q in self.queries}
        for row in pd.read_csv(path).itertuples():
            if row.configuration not in (SMALL, BASE, LEX, "minilm/B"):
                continue
            q = queries[row.query_id]
            hits = cache[row.query_id, row.configuration]
            check(row.query_text == q["text"] and self.by_id[row.entity_id]["grain"] == q["target_grain"]
                  and row.rank == len(hits)+1 and row.entity_id not in dict(hits), "Invalid cache")
            hits.append((row.entity_id, row.score))
        for q in self.queries:
            qid, grain = q["query_id"], q["target_grain"]
            allowed = set(self.retriever.corpora[grain].entity_id)
            tick = perf_counter()
            lex = self.indices[grain].search(q["text"], k=10)
            lexical_ms = 1000*(perf_counter()-tick)
            check([i for i,_ in lex] == [i for i,_ in cache[qid,LEX]], "Lexical drift " + qid)
            dense = cache[qid,SMALL]
            p = self.interpret(q["text"])
            methods = {LEX:lex, SMALL:dense, BASE:cache[qid,BASE], "minilm/B":cache[qid,"minilm/B"]}
            for depth in (5,10):
                for k in (10,60):
                    methods[f"rrf_{k}_{depth}"] = fuse(lex,dense,allowed=allowed,k=k,depth=depth)[:10]
            for w in (.25,.5,.75):
                methods[f"weighted_{w}"] = fuse(lex,dense,allowed=allowed,weight=w)[:10]
            exact = [(i,s) for i,s in lex if s >= 1e6]
            methods["route"] = exact if p.exact_identifier else dense if not lex else methods["rrf_60_10"]
            for name, hits in methods.items():
                self.record(q,name,"semantic",Result("RESULTS" if hits else "NO_MATCH","oracle_grain",hits),
                            lexical_ms if name == LEX else None)
            for threshold in (0.,.8,.9):
                tick = perf_counter()
                decision = decide(p, exact if p.exact_identifier else lex, dense, allowed=allowed, threshold=threshold)
                self.record(q,f"decision_{threshold}","semantic",decision,1000*(perf_counter()-tick))
        eligible = self.aggregate()
        table = eligible.groupby(["language","method"])[METRIC_KEYS].mean()
        for row in pd.read_csv(M/"dev_metrics_by_language.csv").itertuples(index=False, name=None):
            if (row[0],row[1]) in table.index:
                # MRR in NB04 used depth 100, unavailable in saved top tens.
                for k in ("p@5","p@10","r@5","r@10","ndcg@5","ndcg@10"):
                    check(abs(table.loc[(row[0],row[1]),k]-row[5+METRIC_KEYS.index(k)]) < 1e-8, "Metric drift "+k)
        boot = []
        for lang, subset in eligible.groupby("language"):
            wide = subset.pivot(index=["family","query_id"],columns="method",values="ndcg@10")
            delta = wide.sub(wide[SMALL],axis=0)
            groups = delta.groupby(level=0)
            rng = np.random.default_rng(SEED)
            draws = rng.integers(0,len(groups),size=(4000,len(groups)))
            samples = groups.sum().to_numpy()[draws].sum(1)/groups.size().to_numpy()[draws].sum(1)[:,None]
            for name, (low,high) in zip(wide.columns,np.percentile(samples,[2.5,97.5],axis=0).T):
                boot.append(dict(language=lang,method=name,vs=SMALL,delta=delta[name].mean(),low=low,high=high))
        self.csv("bootstrap.csv",boot)
        self.csv("errors.csv",[row for row in self.scores if row["method"] in ("route","decision_0.0")
                   and ((row["expected"]=="results" and not row["r@10"]) or
                        (row["expected"]!="results" and row["behavior"]=="RESULTS"))])
        self.save("provisional.json",dict(reference=SMALL,k=60,depth=10,threshold=0,margin=0,
                                          status="diagnostic only, no selection",exact_priority=True))
        return {lang: vals.droplevel(0)["ndcg@10"].round(5).to_dict() for lang, vals in table.groupby(level=0)}

    def cohort(self):
        def records(name):
            return load(self.directory/(name+".json"))["records"]
        rfqs, listings = records("rfqs"), records("listings")
        allocated = {(r["rfq_external_id"],r["listing_external_id"]) for r in records("offers")}
        codes = {r["source_product_code"] for r in rfqs}
        database = self.root/"data/processed/trade.sqlite"
        db = sqlite3.connect(database.as_uri()+"?mode=ro&immutable=1", uri=True)
        try:
            links = {(p,e,i) for p,e,i in db.execute(
                "SELECT product_code, exporter_code, importer_code FROM enriched_trade_data WHERE year=2024")
                if p in codes}
        finally:
            db.close()
        plan = load(self.root/"data/planning/commercial_feasibility/corrected_plan_manifest.json")
        quality = self.root/plan["artifact_directory"]/"commercial_quality_report.json"
        self.pins["data/commercial_quality_report.json"] = sha(quality)
        reference = {row["request_id"]:row for row in load(quality)["by_rfq"]}
        pairs, latency = [], []
        for r in rfqs:
            start = len(pairs)
            q = Request("", "", "listing", "sourcing_request", quantity=Bound(r["requested_quantity"], r["unit"]))
            for x in listings:
                if (x["market_code"] == r["destination_market"] or r["product_external_id"] != x["product_external_id"]
                        or r["specification_key"] != x["specification_key"]
                        or (r["type"] == "targeted" and r["target_supplier_external_id"] != x["supplier_external_id"])
                        or (x["source_product_code"], x["market_code"], r["destination_market"]) not in links):
                    continue
                # Structural cohort includes inactive and out-of-stock rows for diagnostics only.
                row = self.all_listings[x["external_id"]]
                tick = perf_counter()
                result = assess(row,q,self.release,authorized=True,units=self.units)
                latency.append(1000*(perf_counter()-tick))
                pairs.append(dict(rfq=r["external_id"],listing=x["external_id"],state=result.state.value,
                                  allocated=(r["external_id"], x["external_id"]) in allocated,reasons=result.reasons))
            expected = reference[r["planning_rfq_id"]]
            check(len(pairs)-start == expected["structurally_eligible_candidates"] and
                  sum(x["state"]=="ELIGIBLE" for x in pairs[start:]) == expected["commercially_compatible"],
                  "Cohort drift " + r["planning_rfq_id"])
        self.csv("cohort.csv",pairs)
        return dict(verified_requests=len(rfqs),latency=timing(latency),structural=len(pairs), **Counter(x["state"] for x in pairs),
                    allocated_eligible=sum(x["allocated"] and x["state"]=="ELIGIBLE" for x in pairs))

    def pipeline(self, q):
        p = self.interpret(q)
        grain = p.target_grain
        ids = self.retriever.corpora[grain].entity_id
        def rank(text, allowed):
            return self.indices[grain].search(text,mask=ids.isin(allowed).to_numpy(),k=10)
        return p, search(p,self.rows[grain],self.release,set(ids),rank,units=self.units)

    def commercial(self):
        errors, timings = [], []
        for q in self.queries:
            oracle = self.retriever.search(q,self.cfg,k=10)
            self.record(q,"oracle","commercial",Result("RESULTS" if oracle else "NO_MATCH","NB03",oracle))
            start = perf_counter()
            parsed, result = self.pipeline(q["text"])
            timings.append((perf_counter()-start)*1000)
            self.record(q,"raw","commercial",result,timings[-1])
            if parsed.target_grain != q["target_grain"]:
                layer = "grain"
            elif entities("",fields(parsed)) != entities("",q["constraints"]):
                layer = "constraints"
            elif result.status != q["expected_behavior"].upper().replace("CLARIFICATION","CLARIFICATION_REQUIRED"):
                layer = "decision"
            elif q["expected_behavior"] == "results" and not self.scores[-1]["r@10"]:
                layer = "retrieval"
            else:
                continue
            errors.append(dict(query_id=q["query_id"],layer=layer,reason=result.reason))
        self.csv("errors.csv",errors)
        eligible = self.aggregate()
        return dict(lexical_commercial={lang: part.groupby("method")["ndcg@10"].mean().to_dict()
                                       for lang,part in eligible.groupby("language")},
                    first_error=Counter(e["layer"] for e in errors),raw_latency=timing(timings))

    def infrastructure(self):
        rows = list(self.by_id.values())
        _, distinct = snapshot.mapping(self.rows["listing"],self.spec)
        with tempfile.TemporaryDirectory() as directory:
            start = perf_counter()
            stamp = snapshot.publish(directory,rows,self.release,self.spec)
            build = 1000*(perf_counter()-start)
            saved = snapshot.read(directory,self.release,self.spec)
            check(saved["rows"] == sorted(rows,key=lambda x:x["entity_id"]), "Restart drift")
            self.save("id_mapping.json",saved["ids"])
            size = (Path(directory)/(stamp+".json")).stat().st_size
            self.rows = {g:[x for x in saved["rows"] if x["grain"]==g] for g in self.rows}
        start = perf_counter()
        self.setup()
        lexical_build = 1000*(perf_counter()-start)
        pipeline = self.commercial()
        rng = np.random.default_rng(SEED)
        measurements = []
        for n in (1000,len(rows),10000,50000,100000):
            matrix = rng.standard_normal((n,384),dtype=np.float32)
            matrix /= np.linalg.norm(matrix,axis=1)[:,None]
            query = matrix[0].copy()
            def retrieve(_):
                tick = perf_counter()
                order = np.argsort(-(matrix @ query),kind="stable")[:10]
                check(order[0] == 0, "Self retrieval")
                return 1000*(perf_counter()-tick)
            for workers in (1,2):
                retrieve(0)
                with ThreadPoolExecutor(workers) as pool:
                    start = perf_counter()
                    times = list(pool.map(retrieve,range(20)))
                    elapsed = perf_counter()-start
                measurements.append(dict(n=n,workers=workers,repetitions=20,warmup=1,qps=20/elapsed,
                                         bytes=matrix.nbytes,**timing(times)))
            del matrix
        self.csv("synthetic_performance.csv",measurements)
        return dict(snapshot=stamp,metadata_bytes=size,metadata_build_ms=build,lexical_build_ms=lexical_build,
                    documents=len(rows),listing_documents=len(self.rows["listing"]),unique_listing_inputs=len(distinct),
                    vector_simulation="seeded random normalized float32, no relevance claims",
                    peak_working_set_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None),**pipeline)

    def report(self,n):
        return c.REPORTS / f"NB{n:02}_RESEARCH.md"

    def run(self,n):
        self.out = A / "wave2" / f"nb{n:02}" / "v1"
        self.out.mkdir(parents=True, exist_ok=True)
        if n == 5:
            summary = self.parsing()
            note = ("Labels reproduce the approved dev metadata only. New spans and typed fields have no owner labels. "
                    "Intent includes probe categories that cannot be inferred reliably. Identical text may have different target grains. "
                    "Entity metrics compare supported NB02 key/value pairs, excluding spans. Clarification uses a provisional cross-heading heuristic.")
        elif n == 6:
            summary = self.hybrid()
            note = ("Oracle grain, semantic grades, 81 English and 14 Arabic eligible queries. Saved NB04 top tens only. "
                    "Frozen lexical IDs and six truncated metrics checked. MRR is truncated to ten. No encoder replay. "
                    "RRF uses k 10/60 and depths 5/10. Weighted fusion uses per-list min-max with constant lists assigned one, missing items zero. "
                    "Route uses identifier hits first. Decision variants apply parser flags and a dense-only floor. "
                    "Elapsed times cover only lexical lookup or cached decision processing, excluding encoding. "
                    "Bootstrap intervals are pointwise paired family estimates over 4,000 draws. No policy selected.")
        elif n == 7:
            self.setup()
            summary = dict(cohort=self.cohort(),**self.commercial())
            note = ("Category A pairs use observed directed 2024 trade links. Offers are allocation evidence only. "
                    "Decimal multiples start at zero. Null maximum means no specified cap. Only product-approved compatible units convert. FX is unavailable. "
                    "Commercial ranking uses NB02 judgments, with lexical retrieval only. The oracle uses NB03 masks. "
                    "The raw path uses independently parsed constraints, including abstention. No full dense commercial rerun.")
        else:
            summary = self.infrastructure()
            note = ("Reloaded metadata drives the lexical pipeline. Synthetic scale tests time normalized NumPy dot product plus stable sort, "
                    "one warmup and 20 measured calls at concurrency one and two. No model loading or embedding inference was measured. "
                    "No dedicated database or approximate index was evaluated. Metadata persistence is an experimental snapshot format.")
        self.save("summary.json",summary)
        code = [Path(__file__),Path(__file__).with_name("run_research.py"),
                *sorted((c.WORKSPACE_ROOT/"src/globiq_search").glob("*.py"))]
        self.save("manifest.json",dict(schema=1,stage=n,identity=self.identity,seed=SEED,inputs=self.pins,
                  command=f"python tools/run_research.py {n}",python=platform.python_version(),os=platform.platform(),
                  cpu=platform.processor(),ram=psutil.virtual_memory().total,logical_cores=os.cpu_count(),
                  threads=os.environ.get("OPENBLAS_NUM_THREADS"),numpy=np.__version__,pandas=pd.__version__,
                  code={p.name:sha(p) for p in code},model=self.spec,live_dense=False,
                  outputs={p.name:sha(p) for p in sorted(self.out.iterdir()) if p.name!="manifest.json"}))
        self.report(n).write_text(f"# NB{n:02} development research\n\n{note}\n\n"
            "No mixed development queries. Arabic results are diagnostic. Consumer verification passed independently of upstream validation. "
            "No held-out evaluation or production approval.\n\n"
            f"Evidence in artifacts/wave2/nb{n:02}/v1/.\n\n~~~json\n" +
            json.dumps(summary,indent=2) + "\n~~~\n", encoding="utf8")
        return summary
