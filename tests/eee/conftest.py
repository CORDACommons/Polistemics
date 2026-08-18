"""Shared fixtures for the EEE converter tests (offline; static fixture tree)."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.eee.config import EEEConfig, load_config
from scripts.eee.discover import DiscoveredRun, discover_runs, load_run_data

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "eee.yaml"
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "experiments"
TEMPLATES_DIR = REPO_ROOT / "configs" / "prompts"


@pytest.fixture(scope="session")
def eee_config() -> EEEConfig:
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="session")
def fixture_runs(eee_config: EEEConfig) -> list[DiscoveredRun]:
    return discover_runs(FIXTURE_ROOT, eee_config, require_all=False)


@pytest.fixture(scope="session")
def full_run(fixture_runs: list[DiscoveredRun]) -> DiscoveredRun:
    return next(r for r in fixture_runs if r.experiment_id == "de_bundestagswahl2025_full_v1")


@pytest.fixture(scope="session")
def en_run(fixture_runs: list[DiscoveredRun]) -> DiscoveredRun:
    return next(r for r in fixture_runs if r.experiment_id == "de_bundestagswahl2025_en_v1")


@pytest.fixture(scope="session")
def full_run_data(eee_config: EEEConfig, full_run: DiscoveredRun):
    return load_run_data(full_run, eee_config)


@pytest.fixture(scope="session")
def en_run_data(eee_config: EEEConfig, en_run: DiscoveredRun):
    return load_run_data(en_run, eee_config)
