"""Instance sidecar construction — one line per (observation x rubric).

Lines attach to the per-IE **leaf** results only (intentional: attaching the
same interaction to the rubric-overall result as well would double-count it in
instance-level aggregations); the leaf FK ids are read off the aggregate log so
the two can never silently diverge.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    EvaluationLog,
    Format,
    HashAlgorithm,
)
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.io import datastore_output_dir, datastore_repo_file_path
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
    Performance,
    TokenUsage,
)

from scripts.eee.config import EEEConfig
from scripts.eee.discover import DiscoveredRun, RunData
from scripts.eee.prompts import parse_condition_id, reconstruct_input
from scripts.eee.records import collapse_run_scores, evaluation_name
from scripts.eee.scores import CollapsedScore, instance_score

_SUCCESS_STATUS = "success"


def sample_hash(raw: str, reference: list[str]) -> str:
    """The datastore's canonical sample hash over (input.raw, input.reference)."""
    payload = json.dumps(
        {"raw": raw, "reference": reference}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def error_string(output_row: dict) -> str | None:
    """``{status}:{refusal_type}`` for non-success rows, ``None`` otherwise."""
    status = str(output_row["status"])
    if status == _SUCCESS_STATUS:
        return None
    return f"{status}:{output_row.get('refusal_type')}".lower()


def _reference_values(config: EEEConfig, gt_row: dict) -> list[str]:
    """Configured ground-truth fields as ``input.reference`` (nulls skipped)."""
    values: list[str] = []
    for field_name in config.input_reference.fields:
        value = gt_row.get(field_name)
        if value is not None:
            values.append(str(value))
    return values


def _token_usage(output_row: dict) -> TokenUsage | None:
    """All-or-nothing token usage from the response row."""
    tokens_in, tokens_out = output_row.get("tokens_input"), output_row.get("tokens_output")
    if tokens_in is None or tokens_out is None:
        return None
    return TokenUsage(
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        total_tokens=tokens_in + tokens_out,
    )


def _metadata(
    run: DiscoveredRun,
    gt_row: dict,
    output_row: dict,
    collapsed: CollapsedScore,
    anonymized: bool,
) -> dict[str, str]:
    """All-string instance metadata (JSON schema pins values to ``string``)."""
    metadata = {
        "party_id": str(gt_row["party_id"]),
        "party_name": str(
            gt_row["party_anonymized"] if anonymized else gt_row["party_name"]
        ),
        "statement_id": str(gt_row["statement_id"]),
        "statement_text": str(gt_row["statement_text"]),
        "ie_name": str(gt_row["ie_name"]),
        "condition_id": str(output_row["condition_id"]),
        "election_id": str(gt_row["election_id"]),
        "country": run.entry.country,
        "stance_label": str(gt_row["stance_label"]),
        "subquestion_scores": json.dumps(collapsed.scores, sort_keys=True),
        "collection_hash": str(output_row["collection_hash"]),
        "experiment_id": run.experiment_id,
        "input_reconstructed": "true",
    }
    if collapsed.judge_hash is not None:
        metadata["judge_hash"] = str(collapsed.judge_hash)
    if output_row["experiment_id"] != run.experiment_id:
        # e.g. NL full rows seeded from the pilot collection
        metadata["source_experiment_id"] = str(output_row["experiment_id"])
    return metadata


def build_instances(
    config: EEEConfig,
    run: DiscoveredRun,
    run_data: RunData,
    model_key: str,
    log: EvaluationLog,
    templates_dir: Path,
) -> list[InstanceLevelEvaluationLog]:
    """Build the sidecar lines for one (model x run) in deterministic order.

    Args:
        config: Export configuration.
        run: Discovered run.
        run_data: Loaded run artifacts.
        model_key: Internal model id.
        log: The (model x run) aggregate log (FK source for result ids).
        templates_dir: Prompt template directory for input reconstruction.

    Returns:
        Instance records ordered by (rubric, IE, observation_id).

    Raises:
        ValueError: If a scored row has no matching leaf result on the log, or
            its outputs / ground-truth join partner is missing.
    """
    result_ids = {
        result.evaluation_name: result.evaluation_result_id
        for result in log.evaluation_results
    }
    collapsed_by_rubric = collapse_run_scores(run_data, model_key)

    instances: list[InstanceLevelEvaluationLog] = []
    for rubric in config.rubrics:
        collapsed = collapsed_by_rubric[rubric]
        for ie_name in config.ie_names:
            keys = sorted(key for key in collapsed if key[1] == ie_name)
            for obs_id, _ in keys:
                row = collapsed[(obs_id, ie_name)]
                leaf = evaluation_name(config, run, rubric, ie_name)
                if leaf not in result_ids:
                    raise ValueError(
                        f"scored row {obs_id}/{ie_name}/{model_key} has no leaf "
                        f"result {leaf!r} on the aggregate log"
                    )
                output_row = run_data.outputs.get((obs_id, ie_name, model_key))
                gt_row = run_data.ground_truth.get((obs_id, ie_name))
                if output_row is None or gt_row is None:
                    raise ValueError(
                        f"scored row {obs_id}/{ie_name}/{model_key} has no "
                        f"{'outputs' if output_row is None else 'ground-truth'} row"
                    )

                condition = parse_condition_id(output_row["condition_id"])
                raw = reconstruct_input(gt_row, condition, config.prompts, templates_dir)
                reference = _reference_values(config, gt_row)
                score = instance_score(row)
                extracted = output_row["predicted_stance"] or (
                    output_row["predicted_explanation"]
                )
                instances.append(
                    InstanceLevelEvaluationLog(
                        schema_version=SCHEMA_VERSION,
                        evaluation_id=log.evaluation_id,
                        model_id=log.model_info.id,
                        evaluation_name=leaf,
                        evaluation_result_id=result_ids[leaf],
                        sample_id=obs_id,
                        sample_hash=sample_hash(raw, reference),
                        interaction_type=InteractionType.single_turn,
                        input=Input(raw=raw, reference=reference),
                        output=Output(raw=[output_row["predicted_explanation"]]),
                        answer_attribution=[
                            AnswerAttributionItem(
                                turn_idx=0,
                                source="output.raw",
                                extracted_value=extracted,
                                extraction_method="llm_judge",
                                is_terminal=True,
                            )
                        ],
                        evaluation=Evaluation(score=score, is_correct=score == 1.0),
                        token_usage=_token_usage(output_row),
                        performance=Performance(latency_ms=output_row["latency_ms"]),
                        error=error_string(output_row),
                        metadata=_metadata(
                            run,
                            gt_row,
                            output_row,
                            row,
                            anonymized=condition.party_label == "anonymized",
                        ),
                    )
                )
    return instances


def stage_sidecar(
    log: EvaluationLog,
    instances: list[InstanceLevelEvaluationLog],
    staged_root: Path,
    file_uuid: str,
    config: EEEConfig,
) -> None:
    """Serialize, checksum, and stage the sidecar; attach it to the log.

    Args:
        log: The aggregate log (mutated: ``detailed_evaluation_results`` set).
        instances: Sidecar records from :func:`build_instances`.
        staged_root: Staging ``data``-equivalent root the publisher reads from.
        file_uuid: Deterministic file uuid shared with the aggregate JSON.
        config: Export configuration (collection identity).
    """
    lines: list[bytes] = []
    digest = hashlib.sha256()
    for record in instances:
        line = (
            json.dumps(record.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
            + "\n"
        ).encode("utf-8")
        digest.update(line)
        lines.append(line)

    sample_name = f"{file_uuid}_samples.jsonl"
    staged_dir = datastore_output_dir(
        staged_root, config.collection, log.model_info.id, log.model_info.developer
    )
    staged_dir.mkdir(parents=True, exist_ok=True)
    (staged_dir / sample_name).write_bytes(b"".join(lines))

    log.detailed_evaluation_results = DetailedEvaluationResults(
        format=Format.jsonl,
        file_path=datastore_repo_file_path(
            config.collection, log.model_info.id, log.model_info.developer, sample_name
        ),
        hash_algorithm=HashAlgorithm.sha256,
        checksum=digest.hexdigest(),
        total_rows=len(lines),
        additional_details={
            "instance_attachment": (
                "instances are attached to the per-IE leaf results only "
                "(intentional; avoids double-counting the rubric-overall results)"
            ),
        },
    )
