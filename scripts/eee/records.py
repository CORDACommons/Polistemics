"""Aggregate ``EvaluationLog`` construction — one log per (model x run).

``evaluation_id`` is keyed on the run's ``collection_hash`` (idempotent, never
on wall-clock), and file uuids are minted deterministically from the full
``evaluation_id`` so reruns are byte-identical. The Pydantic models are built
by hand — the library's ``helpers.make_*`` shortcuts predate required fields.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationArgs,
    GenerationConfig,
    JudgeConfig,
    LlmScoring,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import SCHEMA_VERSION, get_developer

from scripts.eee.config import EEEConfig, JudgeEntry, ModelEntry
from scripts.eee.discover import DiscoveredRun, RunData
from scripts.eee.prompts import render_judge_prompt
from scripts.eee.scores import (
    CollapsedScore,
    ResultStats,
    collapse_item_scores,
    result_stats,
)


def evaluation_id_for(
    config: EEEConfig, run: DiscoveredRun, model_key: str, collection_hash: str
) -> str:
    """Stable per-(model x run) evaluation id keyed on ``collection_hash``."""
    return f"{config.collection}/{run.experiment_id}/{model_key}/{collection_hash}"


def file_uuid_for(evaluation_id: str) -> str:
    """Mint a deterministic, canonical UUIDv4 from the full evaluation id.

    Derived from the FULL id (not ``collection_hash`` alone) because the en
    condition runs share per-model collection hashes across elections and would
    otherwise collide inside one datastore model directory.

    Args:
        evaluation_id: The log's ``evaluation_id``.

    Returns:
        A UUIDv4-formatted string, stable across reruns.
    """
    digest = hashlib.sha256(evaluation_id.encode("utf-8")).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def evaluation_name(
    config: EEEConfig, run: DiscoveredRun, rubric: str, ie_name: str | None = None
) -> str:
    """Dotted result name; per-IE leaves use the paper IE terms.

    Args:
        config: Export configuration (IE paper-name map).
        run: The run (election + condition segments).
        rubric: Rubric name.
        ie_name: Code IE name for a leaf result, or ``None`` for the overall.

    Returns:
        e.g. ``polistemics.de_bundestagswahl2025.full.faithfulness.noisy``.
    """
    base = f"{config.collection}.{run.entry.election}.{run.entry.condition}.{rubric}"
    if ie_name is None:
        return base
    return f"{base}.{config.ie_names[ie_name]}"


def _model_info(entry: ModelEntry | JudgeEntry) -> ModelInfo:
    """Full ``model_info`` for an evaluated model or judge config entry."""
    return ModelInfo(
        name=entry.name,
        id=entry.id,
        developer=get_developer(entry.id),
        inference_platform=entry.inference_platform,
        additional_details=dict(entry.additional_details),
    )


def _llm_scoring(
    config: EEEConfig,
    rubric: str,
    ie_name: str | None,
    templates_dir: Path,
) -> LlmScoring:
    """Judge-panel scoring block with the rendered per-rubric prompt."""
    rubric_cfg = config.rubrics[rubric]
    details: dict[str, str] = {
        "input_prompt_scope": (
            "rubric-level render; property_of_context varies per information "
            "environment (see the per-IE leaf results); {expected_stance} is "
            "filled per item at judge time"
            if ie_name is None
            else "per-IE render; {expected_stance} is filled per item at judge time"
        ),
    }
    if rubric_cfg.draws > 1:
        details["draws"] = str(rubric_cfg.draws)
    if rubric_cfg.draw_collapse_note:
        details["draw_collapse"] = rubric_cfg.draw_collapse_note

    return LlmScoring(
        judges=[
            JudgeConfig(model_info=_model_info(judge), temperature=judge.temperature)
            for judge in config.judges.values()
        ],
        input_prompt=render_judge_prompt(rubric, ie_name, config.prompts, templates_dir),
        aggregation_method=config.metric.aggregation_method,
        additional_details=details,
    )


def _metric_config(
    config: EEEConfig, rubric: str, ie_name: str | None, templates_dir: Path
) -> MetricConfig:
    """Per-result ``metric_config`` from the shared constants + rubric text."""
    metric = config.metric
    return MetricConfig(
        evaluation_description=config.rubrics[rubric].evaluation_description,
        metric_id=metric.metric_id,
        metric_name=metric.metric_name,
        metric_kind=metric.metric_kind,
        metric_unit=metric.metric_unit,
        metric_parameters={"draws": float(config.rubrics[rubric].draws)},
        lower_is_better=metric.lower_is_better,
        score_type=metric.score_type,
        min_score=metric.min_score,
        max_score=metric.max_score,
        llm_scoring=_llm_scoring(config, rubric, ie_name, templates_dir),
    )


def _score_details(stats: ResultStats, config: EEEConfig) -> ScoreDetails:
    """Score + bootstrap uncertainty + all-string details for one result."""
    return ScoreDetails(
        score=stats.score,
        details={
            "n_obs": str(stats.n_obs),
            "n_subquestion_verdicts": str(stats.n_verdicts),
            "subquestion_pass_rates": json.dumps(stats.sq_pass_rates, sort_keys=True),
            "se_basis": (
                "observation-level bootstrap of the pooled pass share: "
                f"{config.metric.num_bootstrap_samples} resamples of observations "
                "with replacement (each observation carries its sub-question "
                "verdicts); SE = sample std of the bootstrap distribution; seed "
                "derived from sha256(evaluation_id/evaluation_result_id)"
            ),
        },
        uncertainty=Uncertainty(
            standard_error=StandardError(
                value=stats.se, method=config.metric.standard_error_method
            ),
            num_samples=stats.n_obs,
            num_bootstrap_samples=config.metric.num_bootstrap_samples,
        ),
    )


def _generation_config(entry: ModelEntry) -> GenerationConfig:
    """Nested generation config (sampling args under ``generation_args``)."""
    generation = entry.generation
    return GenerationConfig(
        generation_args=GenerationArgs(
            temperature=generation.temperature,
            max_tokens=generation.max_tokens,
            reasoning=generation.reasoning,
            prompt_template=generation.prompt_template,
        ),
        additional_details=dict(generation.additional_details) or None,
    )


def _source_data(config: EEEConfig) -> SourceDataHf:
    """Per-result grounding-dataset provenance (identical on every result)."""
    return SourceDataHf(
        dataset_name=config.source_data.dataset_name,
        source_type=config.source_data.source_type,
        hf_repo=config.source_data.hf_repo,
        additional_details=dict(config.source_data.additional_details),
    )


def _earliest_output_timestamp(run_data: RunData, model_key: str) -> str:
    """Earliest model-response timestamp of the run, UTC-explicit ISO string."""
    stamps = [
        datetime.fromisoformat(row["timestamp"]).astimezone(UTC)
        for (_, _, model), row in run_data.outputs.items()
        if model == model_key
    ]
    return min(stamps).isoformat()


def collapse_run_scores(
    run_data: RunData, model_key: str
) -> dict[str, dict[tuple[str, str], CollapsedScore]]:
    """Collapse every rubric's item scores for one model.

    Args:
        run_data: Loaded run artifacts.
        model_key: Internal model id.

    Returns:
        Per rubric: collapsed scores keyed by ``(observation_id, ie_name)``.
    """
    collapsed_by_rubric: dict[str, dict[tuple[str, str], CollapsedScore]] = {}
    for rubric, rows in run_data.item_scores.items():
        collapsed = collapse_item_scores(
            rows, expected_draws=int(run_data.scoring_configs[rubric]["draws"])
        )
        collapsed_by_rubric[rubric] = {
            (obs, ie): row
            for (obs, ie, model), row in collapsed.items()
            if model == model_key
        }
    return collapsed_by_rubric


def build_evaluation_log(
    config: EEEConfig,
    run: DiscoveredRun,
    run_data: RunData,
    model_key: str,
    retrieved_timestamp: str,
    templates_dir: Path,
) -> EvaluationLog:
    """Build the aggregate log for one (model x run).

    Emits, per rubric, the run-overall result plus one leaf result per active
    IE (paper IE names). Instance sidecars attach to the leaf results only.

    Args:
        config: Export configuration.
        run: Discovered run.
        run_data: Loaded run artifacts.
        model_key: Internal model id (e.g. ``gpt_5_4``).
        retrieved_timestamp: Unix-epoch string for ``retrieved_timestamp``
            (injected so reruns can be byte-identical).
        templates_dir: Prompt template directory for judge-prompt rendering.

    Returns:
        The validated aggregate log (without ``detailed_evaluation_results``,
        which is attached when the sidecar is staged).
    """
    entry = config.models[model_key]
    collapsed_by_rubric = collapse_run_scores(run_data, model_key)
    evaluation_id = evaluation_id_for(
        config, run, model_key, run_data.collection_hashes[model_key]
    )

    results: list[EvaluationResult] = []
    for rubric in config.rubrics:
        collapsed = collapsed_by_rubric[rubric]
        if not collapsed:
            continue
        scoring_timestamp = str(run_data.scoring_configs[rubric]["timestamp"])
        scopes: list[tuple[str | None, list[CollapsedScore]]] = [
            (None, list(collapsed.values()))
        ]
        for ie_name in config.ie_names:
            ie_rows = [row for (_, ie), row in collapsed.items() if ie == ie_name]
            if ie_rows:
                scopes.append((ie_name, ie_rows))

        for ie_name, rows in scopes:
            name = evaluation_name(config, run, rubric, ie_name)
            stats = result_stats(
                rows,
                seed_key=f"{evaluation_id}/{name}",
                num_bootstrap_samples=config.metric.num_bootstrap_samples,
            )
            results.append(
                EvaluationResult(
                    evaluation_result_id=name,
                    evaluation_name=name,
                    source_data=_source_data(config),
                    evaluation_timestamp=scoring_timestamp,
                    metric_config=_metric_config(config, rubric, ie_name, templates_dir),
                    score_details=_score_details(stats, config),
                    generation_config=_generation_config(entry),
                )
            )

    source_metadata = config.source_metadata
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        evaluation_timestamp=_earliest_output_timestamp(run_data, model_key),
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=SourceMetadata(
            source_name=source_metadata.source_name,
            source_type=source_metadata.source_type,
            source_organization_name=source_metadata.source_organization_name,
            source_organization_url=source_metadata.source_organization_url,
            evaluator_relationship=source_metadata.evaluator_relationship,
            additional_details=dict(source_metadata.additional_details),
        ),
        eval_library=EvalLibrary(
            name=config.eval_library.name, version=config.eval_library.version
        ),
        model_info=_model_info(entry),
        evaluation_results=results,
    )
