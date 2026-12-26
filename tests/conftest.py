"""Shared fixtures. Real-data fixtures are session-scoped (load once) and strictly read-only."""
import pytest

from globiq_search.config import ARTIFACTS, load_config, resolve_data_root
from globiq_search.evalset import build_v2
from globiq_search.loader import load_release_tables
from globiq_search.projections import build_all_projections


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def data_root(config):
    return resolve_data_root(config)


@pytest.fixture(scope="session")
def tables(data_root, config):
    return load_release_tables(data_root, config)


@pytest.fixture(scope="session")
def projections(tables, config):
    return build_all_projections(tables, config["documented_release_id"])


@pytest.fixture(scope="session")
def drafted(tables, config):
    """The v2 dataset exactly as NB02 builds it (pinned to the frozen Wave-1 splits)."""
    queries, qrels, _, _ = build_v2(tables, config["documented_release_id"], seed=config["seed"], test_fraction=config["split"]["test_fraction"],
                                    baseline_dir=ARTIFACTS / "evaluation" / "baseline_v1")
    return queries, qrels
