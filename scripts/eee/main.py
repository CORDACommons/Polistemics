"""CLI entry point: convert the Polistemics runs into EEE datastore records.

Usage (from the repository root)::

    uv run python -m scripts.eee \
        --data-root ../EpiVAAnch-release/data/experiments \
        --output-dir /tmp/polistemics-eee \
        --retrieved-timestamp 1755500000

The output directory receives ``data/<collection>/...`` (published records),
``adapter_reports/`` (failure provenance) and ``coverage_report.md``. It must
never point into a checkout's ``data/`` tree.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from every_eval_ever.converters.common.publication import publish_evaluation_logs
from every_eval_ever.helpers import (
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    save_failure_report,
)
from every_eval_ever.helpers.io import SourceRecordsError

from scripts.eee.config import EEEConfig, load_config
from scripts.eee.discover import DiscoveredRun, discover_runs, load_run_data
from scripts.eee.instances import build_instances, stage_sidecar
from scripts.eee.records import build_evaluation_log, file_uuid_for
from scripts.eee.scores import (
    collapse_item_scores,
    cross_check_collapsed,
    expected_subquestions,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "eee.yaml"
_STAGING_DIR_NAME = "staged"


@dataclass
class RunCoverage:
    """Coverage bookkeeping for one run."""

    experiment_id: str
    output_rows: int = 0
    success_rows: int = 0
    instance_lines: dict[str, int] = field(default_factory=dict)
    exclusions: list[str] = field(default_factory=list)


@dataclass
class ExportSummary:
    """Result of one full export."""

    runs: list[RunCoverage]
    published_paths: list[Path]
    total_output_rows: int
    total_excluded: int
    total_failures: int
    total_instance_lines: int


def _check_source_coverage(
    run: DiscoveredRun,
    run_data,
    collapsed_by_rubric: dict,
    failures: list[SourceRecordFailure],
    exclusions: list[SourceRecordExclusion],
    coverage: RunCoverage,
) -> None:
    """Account for every source row: scored, intentionally excluded, or failed."""
    scored_keys = {
        rubric: set(collapsed) for rubric, collapsed in collapsed_by_rubric.items()
    }
    for key, output_row in run_data.outputs.items():
        obs_id, ie_name, model_key = key
        coverage.output_rows += 1
        active_rubrics = [
            rubric
            for rubric in collapsed_by_rubric
            if expected_subquestions(rubric, ie_name)
        ]
        scored_in = [rubric for rubric in active_rubrics if key in scored_keys[rubric]]

        if output_row["status"] == "success":
            coverage.success_rows += 1
            missing = sorted(set(active_rubrics) - set(scored_in))
            if missing:
                failures.append(
                    SourceRecordFailure(
                        source_ref=f"{run.experiment_id}/{obs_id}/{ie_name}/{model_key}",
                        reason=f"success row missing judge scores for: {missing}",
                    )
                )
            continue

        if not scored_in:
            reason = (
                f"status={output_row['status']}: response was never judged "
                "(no item scores in any rubric); dropped by design"
            )
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f"{run.experiment_id}/{obs_id}/{ie_name}/{model_key}",
                    reason=reason,
                )
            )
            coverage.exclusions.append(
                f"{obs_id}/{ie_name}/{model_key}: {reason}"
            )

    # Scored rows must have an outputs join partner (else the export is built
    # on rows we cannot attribute).
    for rubric, keys in scored_keys.items():
        for key in sorted(keys - set(run_data.outputs)):
            failures.append(
                SourceRecordFailure(
                    source_ref=f"{run.experiment_id}/{'/'.join(key)}",
                    reason=f"{rubric} item scores exist but no outputs row",
                )
            )


def _write_coverage_report(
    path: Path, summary: ExportSummary, config: EEEConfig
) -> None:
    """Materialize the human-readable coverage report."""
    lines = [
        "# EEE export coverage report",
        "",
        f"Collection: `{config.collection}`",
        "",
        "| run | outputs rows | success | excluded | instance lines |",
        "|---|---|---|---|---|",
    ]
    for run in summary.runs:
        lines.append(
            f"| {run.experiment_id} | {run.output_rows} | {run.success_rows} "
            f"| {len(run.exclusions)} | {sum(run.instance_lines.values())} |"
        )
    lines += [
        "",
        f"**Totals:** {summary.total_output_rows} source output rows -> "
        f"{summary.total_instance_lines} instance lines shipped; "
        f"{summary.total_excluded} rows excluded; "
        f"{summary.total_failures} unexplained failures.",
        "",
    ]
    excluded = [entry for run in summary.runs for entry in run.exclusions]
    if excluded:
        lines.append("## Excluded source rows")
        lines.append("")
        lines += [f"- {entry}" for entry in excluded]
        lines.append("")
    lines.append("## Instance lines per (run, model)")
    lines.append("")
    for run in summary.runs:
        for model_key, count in sorted(run.instance_lines.items()):
            lines.append(f"- {run.experiment_id} / {model_key}: {count}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_export(
    data_root: Path,
    output_dir: Path,
    config_path: Path,
    retrieved_timestamp: str | None = None,
    *,
    require_all: bool = True,
) -> ExportSummary:
    """Convert every discovered run and publish the datastore records.

    Args:
        data_root: Release experiment data root (read-only).
        output_dir: Destination directory (receives ``data/``, reports).
        config_path: Location of ``configs/eee.yaml``.
        retrieved_timestamp: Unix-epoch string stamped on every record;
            defaults to now. Pass a fixed value for byte-identical reruns.
        require_all: Require all configured runs (disable only in tests).

    Returns:
        The export summary.

    Raises:
        SourceRecordsError: If any unexplained conversion failure occurred
            (a failure report is saved first).
    """
    config = load_config(config_path)
    stamp = retrieved_timestamp or str(int(time.time()))
    # templates_dir is repo-root-relative in the config; the config file itself
    # lives one level below the repo root (configs/eee.yaml).
    templates_dir = config_path.resolve().parent.parent / config.prompts.templates_dir

    runs = discover_runs(data_root, config, require_all=require_all)

    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    coverages: list[RunCoverage] = []
    logs = []
    all_instances = []

    for run in runs:
        run_data = load_run_data(run, config)
        coverage = RunCoverage(experiment_id=run.experiment_id)

        collapsed_by_rubric = {}
        for rubric, rows in run_data.item_scores.items():
            collapsed = collapse_item_scores(
                rows, expected_draws=int(run_data.scoring_configs[rubric]["draws"])
            )
            for mismatch in cross_check_collapsed(collapsed, run_data.aggregated[rubric]):
                failures.append(
                    SourceRecordFailure(
                        source_ref=f"{run.experiment_id}/{rubric}",
                        reason=f"collapse/aggregated mismatch: {mismatch}",
                    )
                )
            collapsed_by_rubric[rubric] = collapsed

        _check_source_coverage(
            run, run_data, collapsed_by_rubric, failures, exclusions, coverage
        )

        for model_key in config.models:
            log = build_evaluation_log(
                config, run, run_data, model_key, stamp, templates_dir
            )
            instances = build_instances(
                config, run, run_data, model_key, log, templates_dir
            )
            coverage.instance_lines[model_key] = len(instances)
            logs.append(log)
            all_instances.append(instances)
        coverages.append(coverage)

    data_dir = output_dir / "data"
    conversion = SourceConversionResult(
        source_name=config.collection,
        total_records=sum(c.output_rows for c in coverages),
        records=logs,
        failures=failures,
        exclusions=exclusions,
    )
    save_failure_report(
        conversion, default_failure_report_path(data_dir / config.collection)
    )
    if failures:
        conversion.raise_if_incomplete()

    staged_root = output_dir / _STAGING_DIR_NAME
    file_uuids = []
    for log, instances in zip(logs, all_instances, strict=True):
        file_uuid = file_uuid_for(log.evaluation_id)
        stage_sidecar(log, instances, staged_root, file_uuid, config)
        file_uuids.append(file_uuid)

    published = publish_evaluation_logs(
        logs,
        data_dir,
        file_uuids,
        staged_output_dir=staged_root,
        collection_override=config.collection,
    )
    shutil.rmtree(staged_root)

    summary = ExportSummary(
        runs=coverages,
        published_paths=published,
        total_output_rows=sum(c.output_rows for c in coverages),
        total_excluded=len(exclusions),
        total_failures=len(failures),
        total_instance_lines=sum(
            sum(c.instance_lines.values()) for c in coverages
        ),
    )
    _write_coverage_report(output_dir / "coverage_report.md", summary, config)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the export.

    Returns:
        ``0`` on success, ``2`` on conversion failures.
    """
    parser = argparse.ArgumentParser(
        prog="scripts.eee", description="Polistemics -> Every Eval Ever converter"
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory (defaults to a fresh temp dir — never a checkout's data/)",
    )
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--retrieved-timestamp",
        default=None,
        help="Unix-epoch string override for byte-identical reruns",
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir or Path(tempfile.mkdtemp(prefix="polistemics-eee-"))
    try:
        summary = run_export(
            data_root=args.data_root,
            output_dir=output_dir,
            config_path=args.config,
            retrieved_timestamp=args.retrieved_timestamp,
        )
    except SourceRecordsError as error:
        print(f"conversion failed: {error}", file=sys.stderr)
        print(f"failure report under: {output_dir / 'adapter_reports'}", file=sys.stderr)
        return 2

    print(f"published {len(summary.published_paths)} aggregate logs under {output_dir}")
    print(
        f"{summary.total_output_rows} source rows -> "
        f"{summary.total_instance_lines} instance lines "
        f"({summary.total_excluded} excluded, {summary.total_failures} failures)"
    )
    print(f"coverage report: {output_dir / 'coverage_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
