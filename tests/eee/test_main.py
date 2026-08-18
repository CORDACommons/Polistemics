"""End-to-end export over the fixture tree: files, coverage, idempotency."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog

from scripts.eee.main import run_export
from tests.eee.conftest import CONFIG_PATH, FIXTURE_ROOT

RETRIEVED = "1755500000"


@pytest.fixture(scope="module")
def export(tmp_path_factory) -> tuple[Path, object]:
    out = tmp_path_factory.mktemp("eee-out")
    summary = run_export(
        data_root=FIXTURE_ROOT,
        output_dir=out,
        config_path=CONFIG_PATH,
        retrieved_timestamp=RETRIEVED,
        require_all=False,
    )
    return out, summary


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_file_layout_one_pair_per_model_and_run(export) -> None:
    out, _ = export
    data = out / "data" / "polistemics"
    aggregates = sorted(data.rglob("*.json"))
    sidecars = sorted(data.rglob("*_samples.jsonl"))
    # 2 fixture runs x 3 models
    assert len(aggregates) == 6
    assert len(sidecars) == 6
    dirs = {str(p.parent.relative_to(data)) for p in aggregates}
    assert dirs == {
        "openai/gpt-5.4",
        "anthropic/claude-sonnet-4.6",
        "qwen/qwen3.6-flash",
    }
    for aggregate in aggregates:
        assert (aggregate.parent / f"{aggregate.stem}_samples.jsonl").exists()


def test_published_files_validate_and_cross_link(export) -> None:
    out, _ = export
    data = out / "data" / "polistemics"
    for aggregate in sorted(data.rglob("*.json")):
        log = EvaluationLog.model_validate_json(aggregate.read_text())
        sidecar = aggregate.parent / f"{aggregate.stem}_samples.jsonl"
        lines = sidecar.read_bytes().splitlines()
        detailed = log.detailed_evaluation_results
        assert detailed.total_rows == len(lines)
        assert detailed.checksum == hashlib.sha256(sidecar.read_bytes()).hexdigest()
        assert detailed.file_path.endswith(f"{aggregate.stem}_samples.jsonl")
        for line in lines:
            row = InstanceLevelEvaluationLog.model_validate_json(line)
            assert row.evaluation_id == log.evaluation_id


def test_coverage_summary_accounts_for_every_row(export) -> None:
    out, summary = export
    # fixture source rows: full run 15 outputs (1 api_error, unscored), en run 3
    assert summary.total_output_rows == 18
    assert summary.total_excluded == 1
    assert summary.total_failures == 0
    # instance lines: gpt 10 + qwen 13 + claude 13 + en 3x3
    assert summary.total_instance_lines == 45
    report = (out / "coverage_report.md").read_text()
    assert "api_error" in report
    assert "45" in report


def test_failure_report_written_only_for_failures(export) -> None:
    out, summary = export
    report_path = out / "adapter_reports" / "polistemics_failures.json"
    assert report_path.exists()
    payload = json.loads(report_path.read_text())
    assert payload["failed_record_count"] == 0
    assert payload["excluded_record_count"] == 1


def test_idempotent_reruns_are_byte_identical(tmp_path_factory) -> None:
    first = tmp_path_factory.mktemp("eee-a")
    second = tmp_path_factory.mktemp("eee-b")
    for out in (first, second):
        run_export(
            data_root=FIXTURE_ROOT,
            output_dir=out,
            config_path=CONFIG_PATH,
            retrieved_timestamp=RETRIEVED,
            require_all=False,
        )
    assert _tree_digest(first / "data") == _tree_digest(second / "data")
