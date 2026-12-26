"""Build (and optionally execute) notebooks from tools/nb*_cells.py definitions. Usage: python tools/build_notebooks.py NN [--run]"""
import importlib.util, os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]

def execute(nb):
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()


def create_cells(sources):
    return [
        (new_markdown_cell if kind == "md" else new_code_cell)(source.strip("\n"))
        for kind, source in sources
    ]


def build(num: str, run: bool, extension_only: bool = False, verify: bool = False):
    spec = importlib.util.spec_from_file_location(f"nb{num}", ROOT / "tools" / f"nb{num}_cells.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    nb = new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                "language_info": {"name": "python"}})
    nb.cells = create_cells(mod.CELLS)
    path = ROOT / "notebooks" / mod.FILENAME
    extension = create_cells(getattr(mod, "EXTENSION_CELLS", []))
    if extension_only:
        if num != "04" or not extension:
            raise ValueError("--extension-only applies to NB04")
        existing = nbformat.read(path, as_version=4)
        base_count = len(nb.cells)
        if [c.source for c in existing.cells[:base_count]] != [c.source for c in nb.cells]:
            raise ValueError("The saved English notebook differs from its source cells")
        nb.cells = extension
        if verify:
            expected = ROOT / "artifacts" / "embeddings_multilingual"
            filenames = (
                "dev_metrics_by_language.csv", "dev_per_query_metrics.csv",
                "dev_behavior_by_language.csv", "dev_semantic_paired_bootstrap.csv",
                "dev_top10_rankings.csv", "qualitative_top10_rankings.csv",
                "multilingual_run_record.json",
            )
            for filename in filenames:
                if not (expected / filename).is_file():
                    raise FileNotFoundError(expected / filename)
            with TemporaryDirectory(prefix="nb04-repro-") as directory:
                os.environ["GLOBIQ_NB04_MULTILINGUAL_OUT"] = directory
                try:
                    execute(nb)
                finally:
                    os.environ.pop("GLOBIQ_NB04_MULTILINGUAL_OUT", None)
                for filename in filenames:
                    baseline = (expected / filename).read_text(encoding="utf-8")
                    replay = (Path(directory) / filename).read_text(encoding="utf-8")
                    if baseline != replay:
                        raise ValueError(f"Fresh-kernel reproducibility check failed for {filename}")
            print("Fresh-kernel reproducibility verified for", len(filenames), "deterministic outputs")
            return
        execute(nb)
        existing.cells = existing.cells[:base_count] + nb.cells
        nbformat.write(existing, path)
        print("wrote", path, "with multilingual extension executed in a fresh kernel")
        return
    if verify:
        raise ValueError("--verify requires --extension-only")
    nb.cells.extend(extension)
    if run:
        execute(nb)
    nbformat.write(nb, path)
    print("wrote", path, "executed" if run else "unexecuted")

if __name__ == "__main__":
    build(sys.argv[1], "--run" in sys.argv, "--extension-only" in sys.argv, "--verify" in sys.argv)
