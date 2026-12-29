"""Run new notebooks in isolated kernels, or run regression tests with a held-out read guard."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {5: "query_understanding", 6: "hybrid_search", 7: "commercial_filtering", 8: "search_infrastructure"}
INTRO = {
    5: "Compare deterministic raw-text interpretation to NB02 development annotations. Extra parser fields remain unreviewed.",
    6: "Compare frozen lexical and saved semantic top tens on identical oracle grains. This is a truncated ranking replay, never live dense inference.",
    7: "Check independent RFQ eligibility, then compare commercial oracle constraints with parsing on the frozen lexical retriever.",
    8: "Measure exact synthetic vector workloads separately from the real lexical pipeline. Exercise snapshot recovery and scope isolation.",
}


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(args[0])).name
        if name in {"queries_test.jsonl", "qrels_test.jsonl", "review_sheet_queries.csv", "review_sheet_qrels.csv"}:
            raise PermissionError("Held-out file blocked")


def main():
    os.chdir(ROOT)
    scratch = tempfile.TemporaryDirectory(dir=ROOT.parent)
    os.environ.update(TMP=scratch.name, TEMP=scratch.name, TMPDIR=scratch.name,
                      JUPYTER_RUNTIME_DIR=scratch.name, IPYTHONDIR=scratch.name)
    tempfile.tempdir = scratch.name
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", HF_HUB_OFFLINE="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.path.insert(0, str(ROOT / "src"))
    if "tests" in sys.argv:
        sys.addaudithook(guard)
        if "--handoff" in sys.argv:
            from globiq_search.config import resolve_data_root
            import hashlib
            import zipfile
            archive = resolve_data_root() / "docs/handoffs/backend/data_generation_v1/distribution/globiq_backend_handoff_v1.zip"
            if hashlib.sha256(archive.read_bytes()).hexdigest() != "15c2caa92f38f23dcc6a9f2ada029bc1dadc54eeda831b706f4f3f347894a9cd":
                raise ValueError("Unexpected handoff archive")
            target = Path(scratch.name) / "handoff"
            with zipfile.ZipFile(archive) as package:
                for name in package.namelist():
                    if name.startswith(("data/synthetic/", "schemas/")):
                        package.extract(name, target)
            os.environ["GLOBIQ_DATA_ROOT"] = str(target)
        import pytest
        # Modules depending on the full dataset or its pinned v1 split stay out of this run.
        excluded = ["artifacts", "benchmark", "evalset", "nb02_v2", "nb03_final_run"]
        return pytest.main(["-p", "no:cacheprovider", "tests",
                            *["--ignore=tests/test_" + name + ".py" for name in excluded]])
    import nbformat as nb
    from nbclient import NotebookClient
    for n in (list(map(int, sys.argv[1:])) or NAMES):
        title = f"NB{n:02} " + NAMES[n].replace("_", " ").title()
        book = nb.v4.new_notebook(cells=[
            nb.v4.new_markdown_cell(f"# {title}\n\n{INTRO[n]}\n\nDevelopment only. See the adjacent report for limitations."),
            nb.v4.new_code_cell("import sys\nfrom pathlib import Path\n"
                                "root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'tools/run_research.py').exists())\n"
                                "sys.path[:0] = [str(root/'tools'), str(root/'src')]\n"
                                "from run_research import guard\nsys.addaudithook(guard)\n"
                                "from research_wave import Study\nstudy = Study()\nprint(study.identity)"),
            nb.v4.new_markdown_cell("## Experiment\n\nAll inputs are release-pinned. Metrics exclude clarification and no-match probes from ranking denominators."),
            nb.v4.new_code_cell(f"summary = study.run({n})\nsummary"),
            nb.v4.new_markdown_cell("## Evidence and limitations"),
            nb.v4.new_code_cell(f"print(study.report({n}).read_text(encoding='utf8'))"),
        ])
        client = NotebookClient(book, timeout=600, kernel_name="python3")
        client.km = client.create_kernel_manager()
        client.km.kernel_spec.argv[0] = sys.executable
        client.execute()
        nb.write(book, ROOT / "notebooks" / f"{n:02}_{NAMES[n]}.ipynb")
        print(title, "executed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
