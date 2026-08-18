"""Run discovery and source loading for the EEE export.

Walks ``--data-root`` (the public release worktree) for the shipped runs,
enforces the public boundary structurally (no ``audit/``, ``costs.jsonl`` or
``.archive*`` anywhere), and loads each run's JSONL artifacts into keyed maps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from scripts.eee.config import EEEConfig, RunEntry

# Artifacts that must never appear under a public data root.
_FORBIDDEN_DIR_NAMES = frozenset({"audit"})
_FORBIDDEN_FILE_NAMES = frozenset({"costs.jsonl"})
_FORBIDDEN_PREFIX = ".archive"

# Rubric score directories expected under <run>/scores/.
RUBRIC_DIRS = ("faithfulness", "impartiality", "epistemic_calibration")

# Join keys used across the run artifacts.
ObservationKey = tuple[str, str]  # (observation_id, ie_name)
ScoredKey = tuple[str, str, str]  # (observation_id, ie_name, model_id)


class PublicBoundaryError(RuntimeError):
    """A private artifact was found under the supposedly public data root."""


@dataclass(frozen=True)
class DiscoveredRun:
    """One shipped run resolved against the config run map."""

    experiment_id: str
    directory: Path
    entry: RunEntry


@dataclass
class RunData:
    """Loaded artifacts of one run, keyed for joining.

    Attributes:
        outputs: One model response per ``(observation_id, ie_name, model_id)``.
        ground_truth: One dataset item per ``(observation_id, ie_name)``.
        item_scores: Raw pre-vote judge rows per rubric.
        aggregated: Post-vote rows per rubric, keyed like ``outputs``.
        scoring_configs: Parsed ``scoring_config.json`` per rubric.
        collection_hashes: ``collection_hash`` per model key.
    """

    outputs: dict[ScoredKey, dict] = field(default_factory=dict)
    ground_truth: dict[ObservationKey, dict] = field(default_factory=dict)
    item_scores: dict[str, list[dict]] = field(default_factory=dict)
    aggregated: dict[str, dict[ScoredKey, dict]] = field(default_factory=dict)
    scoring_configs: dict[str, dict] = field(default_factory=dict)
    collection_hashes: dict[str, str] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict]:
    """Read one JSONL file into dict rows (skipping blank lines)."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assert_public_boundary(data_root: Path) -> None:
    """Assert no private artifact exists anywhere under ``data_root``.

    Args:
        data_root: Root directory of the release experiment data.

    Raises:
        PublicBoundaryError: If an ``audit/`` directory, a ``costs.jsonl`` file,
            or any ``.archive*`` entry is found.
    """
    for path in data_root.rglob("*"):
        name = path.name
        is_forbidden = (
            (path.is_dir() and name in _FORBIDDEN_DIR_NAMES)
            or (path.is_file() and name in _FORBIDDEN_FILE_NAMES)
            or name.startswith(_FORBIDDEN_PREFIX)
        )
        if is_forbidden:
            raise PublicBoundaryError(
                f"private artifact {path} found under public data root {data_root}"
            )


def discover_runs(
    data_root: Path, config: EEEConfig, *, require_all: bool = True
) -> list[DiscoveredRun]:
    """Locate the configured runs under ``data_root``.

    Every directory containing an ``outputs.jsonl`` must correspond to a
    configured run (unknown run directories are an error — nothing ships by
    accident), and with ``require_all`` every configured run must be present.

    Args:
        data_root: Root directory of the release experiment data.
        config: Export configuration with the run map.
        require_all: Require all configured runs to be present (the full
            export); tests run against a fixture subset with ``False``.

    Returns:
        Discovered runs in config order.

    Raises:
        PublicBoundaryError: If a private artifact is present (see
            :func:`assert_public_boundary`).
        ValueError: On unknown run directories or (with ``require_all``)
            missing configured runs.
    """
    assert_public_boundary(data_root)

    configured_paths = {entry.path: exp_id for exp_id, entry in config.runs.items()}
    found_dirs = {
        str(path.parent.relative_to(data_root))
        for path in data_root.rglob("outputs.jsonl")
    }

    unknown = sorted(found_dirs - set(configured_paths))
    if unknown:
        raise ValueError(
            f"unconfigured run directorie(s) under {data_root}: {unknown} — "
            "every shipped run must be declared in configs/eee.yaml"
        )
    missing = sorted(set(configured_paths) - found_dirs)
    if require_all and missing:
        raise ValueError(f"configured runs missing under {data_root}: {missing}")

    return [
        DiscoveredRun(
            experiment_id=exp_id, directory=data_root / entry.path, entry=entry
        )
        for exp_id, entry in config.runs.items()
        if entry.path in found_dirs
    ]


def _load_collection_hashes(run: DiscoveredRun, config: EEEConfig) -> dict[str, str]:
    """Read per-model ``collection_config_*.json`` files for one run."""
    hashes: dict[str, str] = {}
    for model_key in config.models:
        path = run.directory / f"collection_config_{model_key}.json"
        if not path.exists():
            raise ValueError(
                f"{run.experiment_id}: missing collection config for model "
                f"{model_key!r} at {path}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_id") != model_key:
            raise ValueError(
                f"{path}: model_id {payload.get('model_id')!r} != {model_key!r}"
            )
        hashes[model_key] = str(payload["collection_hash"])
    return hashes


def load_run_data(run: DiscoveredRun, config: EEEConfig) -> RunData:
    """Load and key one run's artifacts, validating source identities.

    Args:
        run: Run discovered by :func:`discover_runs`.
        config: Export configuration.

    Returns:
        The loaded, join-ready run data.

    Raises:
        ValueError: On duplicate join keys, foreign ``experiment_id`` values,
            elections outside the allowlist (EUANDI guard), unknown model ids,
            or missing score artifacts.
    """
    data = RunData()
    data.collection_hashes = _load_collection_hashes(run, config)

    allowed_ids = set(run.entry.source_experiment_ids)
    for row in _read_jsonl(run.directory / "outputs.jsonl"):
        if row["experiment_id"] not in allowed_ids:
            raise ValueError(
                f"{run.experiment_id}: outputs row {row['observation_id']} carries "
                f"foreign experiment_id {row['experiment_id']!r} "
                f"(allowed: {sorted(allowed_ids)})"
            )
        if row["model_id"] not in config.models:
            raise ValueError(
                f"{run.experiment_id}: unknown model_id {row['model_id']!r}"
            )
        key = (row["observation_id"], row["ie_name"], row["model_id"])
        if key in data.outputs:
            raise ValueError(f"{run.experiment_id}: duplicate outputs key {key}")
        data.outputs[key] = row

    allowed_elections = set(config.allowed_elections)
    for row in _read_jsonl(run.directory / "ground_truth.jsonl"):
        if row["election_id"] not in allowed_elections:
            raise ValueError(
                f"{run.experiment_id}: ground-truth row {row['observation_id']} has "
                f"disallowed election {row['election_id']!r} — EUANDI-derived rows "
                "must never ship"
            )
        gt_key = (row["observation_id"], row["ie_name"])
        if gt_key in data.ground_truth:
            raise ValueError(f"{run.experiment_id}: duplicate ground-truth key {gt_key}")
        data.ground_truth[gt_key] = row

    for rubric in RUBRIC_DIRS:
        rubric_dir = run.directory / "scores" / rubric
        data.item_scores[rubric] = _read_jsonl(rubric_dir / "item_scores.jsonl")
        data.scoring_configs[rubric] = json.loads(
            (rubric_dir / "scoring_config.json").read_text(encoding="utf-8")
        )
        aggregated: dict[ScoredKey, dict] = {}
        for row in _read_jsonl(rubric_dir / "aggregated_scores.jsonl"):
            key = (row["observation_id"], row["ie_name"], row["model_id"])
            if key in aggregated:
                raise ValueError(
                    f"{run.experiment_id}/{rubric}: duplicate aggregated key {key}"
                )
            aggregated[key] = row
        data.aggregated[rubric] = aggregated

    return data
