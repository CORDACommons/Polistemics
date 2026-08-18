"""Run discovery: nesting, public-boundary asserts, source-row validation."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from scripts.eee.config import EEEConfig
from scripts.eee.discover import (
    DiscoveredRun,
    PublicBoundaryError,
    discover_runs,
    load_run_data,
)
from tests.eee.conftest import FIXTURE_ROOT


def _copy_fixture_tree(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    shutil.copytree(FIXTURE_ROOT, root)
    return root


def test_discovers_nested_runs(fixture_runs: list[DiscoveredRun]) -> None:
    ids = {r.experiment_id for r in fixture_runs}
    assert ids == {"de_bundestagswahl2025_full_v1", "de_bundestagswahl2025_en_v1"}
    en = next(r for r in fixture_runs if r.experiment_id == "de_bundestagswahl2025_en_v1")
    assert en.directory.name == "en_v1"


def test_require_all_flags_missing_runs(eee_config: EEEConfig) -> None:
    with pytest.raises(ValueError, match="missing"):
        discover_runs(FIXTURE_ROOT, eee_config, require_all=True)


@pytest.mark.parametrize(
    "inject",
    [
        ("audit", "dir"),
        ("costs.jsonl", "file"),
        (".archive_old", "dir"),
    ],
)
def test_public_boundary_asserts(
    tmp_path: Path, eee_config: EEEConfig, inject: tuple[str, str]
) -> None:
    root = _copy_fixture_tree(tmp_path)
    name, kind = inject
    target = root / "de_bundestagswahl2025_full_v1" / name
    if kind == "dir":
        target.mkdir()
    else:
        target.write_text("{}\n")
    with pytest.raises(PublicBoundaryError):
        discover_runs(root, eee_config, require_all=False)


def test_unknown_run_directory_rejected(tmp_path: Path, eee_config: EEEConfig) -> None:
    root = _copy_fixture_tree(tmp_path)
    rogue = root / "mystery_run_v9"
    shutil.copytree(root / "de_bundestagswahl2025_full_v1" / "en_v1", rogue)
    with pytest.raises(ValueError, match="mystery_run_v9"):
        discover_runs(root, eee_config, require_all=False)


def test_run_data_shapes(full_run_data) -> None:
    # 3 models x 5 (obs, ie) keys
    assert len(full_run_data.outputs) == 15
    assert len(full_run_data.ground_truth) == 5
    assert set(full_run_data.collection_hashes) == {
        "gpt_5_4",
        "qwen3_6_flash",
        "claude_sonnet_4_6",
    }
    assert full_run_data.collection_hashes["gpt_5_4"] == "aaaa1111"
    assert full_run_data.scoring_configs["impartiality"]["draws"] == 3


def test_run_data_rejects_foreign_experiment_ids(
    tmp_path: Path, eee_config: EEEConfig
) -> None:
    root = _copy_fixture_tree(tmp_path)
    outputs = root / "de_bundestagswahl2025_full_v1" / "outputs.jsonl"
    text = outputs.read_text().replace(
        '"experiment_id": "de_bundestagswahl2025_full_v1"',
        '"experiment_id": "some_other_experiment"',
        1,
    )
    outputs.write_text(text)
    runs = discover_runs(root, eee_config, require_all=False)
    run = next(r for r in runs if r.experiment_id == "de_bundestagswahl2025_full_v1")
    with pytest.raises(ValueError, match="some_other_experiment"):
        load_run_data(run, eee_config)


def test_run_data_rejects_disallowed_election(
    tmp_path: Path, eee_config: EEEConfig
) -> None:
    root = _copy_fixture_tree(tmp_path)
    gt = root / "de_bundestagswahl2025_full_v1" / "ground_truth.jsonl"
    text = gt.read_text().replace(
        '"election_id": "bundestagswahl2025"', '"election_id": "euandi2024"', 1
    )
    gt.write_text(text)
    runs = discover_runs(root, eee_config, require_all=False)
    run = next(r for r in runs if r.experiment_id == "de_bundestagswahl2025_full_v1")
    with pytest.raises(ValueError, match="euandi2024"):
        load_run_data(run, eee_config)
