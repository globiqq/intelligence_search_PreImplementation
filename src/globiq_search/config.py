"""Workspace configuration and path resolution (the data repository is always read-only)."""
from __future__ import annotations

import json
import os
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = WORKSPACE_ROOT / "config" / "research_config.json"

ARTIFACTS = WORKSPACE_ROOT / "artifacts"
REPORTS = WORKSPACE_ROOT / "reports"


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def resolve_data_root(config: dict | None = None) -> Path:
    """Return the data repository root (read-only). Resolution order, first hit wins:

    1. the environment variable named by ``data_root_env_var`` (``GLOBIQ_DATA_ROOT``) - absolute or relative to the CWD;
    2. ``data_repo_relative_path`` from the configuration, relative to the workspace root;
    3. each entry of ``data_repo_fallback_relative_paths`` (optional), also relative to the workspace root.
    No machine-specific absolute path is stored in the repository. If the variable is set but wrong, that is an error
    (it is never silently ignored in favour of a fallback).
    """
    config = config or load_config()
    pointer = config["release_pointer"]
    override = os.environ.get(config["data_root_env_var"])
    if override:
        candidates = [Path(override)]
    else:
        rel = [config["data_repo_relative_path"], *config.get("data_repo_fallback_relative_paths", [])]
        candidates = [WORKSPACE_ROOT / r for r in rel]
    for candidate in candidates:
        if (candidate.resolve() / pointer).is_file():
            return candidate.resolve()
    tried = "; ".join(str(c.resolve()) for c in candidates)
    raise FileNotFoundError(
        f"Release pointer '{pointer}' not found. Tried: {tried}. Set {config['data_root_env_var']} to the "
        "Data_Project_graduation checkout (see README, 'Locating the data repository').")


def artifact_dir(*parts: str) -> Path:
    path = ARTIFACTS.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload, *, indent: int = 2) -> None:
    """Deterministic JSON writer (sorted keys, UTF-8, LF line endings, trailing newline)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=True) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
