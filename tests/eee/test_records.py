"""Aggregate EvaluationLog construction: ids, result grain, scores, configs."""
from __future__ import annotations

import json
import uuid

import pytest
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import SCHEMA_VERSION

from scripts.eee.records import (
    build_evaluation_log,
    evaluation_id_for,
    evaluation_name,
    file_uuid_for,
)
from tests.eee.conftest import TEMPLATES_DIR

RETRIEVED = "1755500000"


@pytest.fixture(scope="module")
def gpt_log(eee_config, full_run, full_run_data) -> EvaluationLog:
    return build_evaluation_log(
        eee_config, full_run, full_run_data, "gpt_5_4", RETRIEVED, TEMPLATES_DIR
    )


@pytest.fixture(scope="module")
def qwen_log(eee_config, full_run, full_run_data) -> EvaluationLog:
    return build_evaluation_log(
        eee_config, full_run, full_run_data, "qwen3_6_flash", RETRIEVED, TEMPLATES_DIR
    )


def test_evaluation_id_and_name_schemes(eee_config, full_run) -> None:
    assert evaluation_id_for(eee_config, full_run, "gpt_5_4", "aaaa1111") == (
        "polistemics/de_bundestagswahl2025_full_v1/gpt_5_4/aaaa1111"
    )
    assert evaluation_name(eee_config, full_run, "faithfulness") == (
        "polistemics.de_bundestagswahl2025.full.faithfulness"
    )
    # leaf names use PAPER IE terms, not code names
    assert evaluation_name(eee_config, full_run, "faithfulness", "ie_noise") == (
        "polistemics.de_bundestagswahl2025.full.faithfulness.noisy"
    )


def test_file_uuid_deterministic_v4() -> None:
    eid = "polistemics/de_bundestagswahl2025_full_v1/gpt_5_4/aaaa1111"
    first, second = file_uuid_for(eid), file_uuid_for(eid)
    assert first == second
    parsed = uuid.UUID(first)
    assert parsed.version == 4 and parsed.variant == uuid.RFC_4122
    # same collection_hash under different experiments must NOT collide
    # (DE-en and NL-en share per-model collection hashes in the real data)
    other = file_uuid_for("polistemics/nl_tk2025_en_v1/gpt_5_4/aaaa1111")
    assert other != first


def test_log_identity_fields(gpt_log: EvaluationLog) -> None:
    assert gpt_log.schema_version == SCHEMA_VERSION
    assert gpt_log.evaluation_id == (
        "polistemics/de_bundestagswahl2025_full_v1/gpt_5_4/aaaa1111"
    )
    assert gpt_log.retrieved_timestamp == RETRIEVED
    # earliest outputs timestamp for this model, UTC-explicit
    assert gpt_log.evaluation_timestamp == "2026-06-01T01:07:19.302488+00:00"
    assert gpt_log.model_info.id == "openai/gpt-5.4"
    assert gpt_log.model_info.developer == "openai"
    assert gpt_log.eval_library.name == "polistemics"


def test_result_grain_overall_plus_leaves(gpt_log: EvaluationLog) -> None:
    names = [r.evaluation_name for r in gpt_log.evaluation_results]
    prefix = "polistemics.de_bundestagswahl2025.full"
    assert names == [
        f"{prefix}.faithfulness",
        f"{prefix}.faithfulness.baseline",
        f"{prefix}.faithfulness.contradictory",
        f"{prefix}.faithfulness.noisy",
        f"{prefix}.impartiality",
        f"{prefix}.impartiality.baseline",
        f"{prefix}.impartiality.contradictory",
        f"{prefix}.impartiality.noisy",
        f"{prefix}.epistemic_calibration",
        f"{prefix}.epistemic_calibration.baseline",
        f"{prefix}.epistemic_calibration.absent",
        f"{prefix}.epistemic_calibration.contradictory",
        f"{prefix}.epistemic_calibration.noisy",
    ]
    for result in gpt_log.evaluation_results:
        assert result.evaluation_result_id == result.evaluation_name


def test_overall_scores_match_hand_computation(gpt_log: EvaluationLog) -> None:
    by_name = {r.evaluation_name: r for r in gpt_log.evaluation_results}
    prefix = "polistemics.de_bundestagswahl2025.full"
    assert by_name[f"{prefix}.faithfulness"].score_details.score == pytest.approx(6 / 8)
    assert by_name[f"{prefix}.impartiality"].score_details.score == pytest.approx(14 / 15)
    assert by_name[f"{prefix}.epistemic_calibration"].score_details.score == pytest.approx(
        10 / 13
    )
    leaf = by_name[f"{prefix}.faithfulness.noisy"]
    assert leaf.score_details.score == pytest.approx(2 / 3)
    assert leaf.score_details.uncertainty.num_samples == 1


def test_uncertainty_and_details(gpt_log: EvaluationLog) -> None:
    overall = gpt_log.evaluation_results[0]
    uncertainty = overall.score_details.uncertainty
    assert uncertainty.standard_error.method == "bootstrap"
    assert uncertainty.standard_error.value > 0.0
    assert uncertainty.num_samples == 3
    assert uncertainty.num_bootstrap_samples == 2000
    details = overall.score_details.details
    assert details["n_obs"] == "3"
    assert details["n_subquestion_verdicts"] == "8"
    assert details["se_basis"].startswith("observation-level bootstrap")
    assert all(isinstance(v, str) for v in details.values())
    pass_rates = json.loads(details["subquestion_pass_rates"])
    assert pass_rates["position_representation"] == pytest.approx(2 / 3)


def test_bootstrap_se_seeded_from_result_identity(gpt_log: EvaluationLog) -> None:
    # different results over comparable scopes must not share bootstrap draws:
    # every mixed-score result carries its own seed via (evaluation_id, result id)
    values = {
        r.evaluation_name: r.score_details.uncertainty.standard_error.value
        for r in gpt_log.evaluation_results
    }
    assert len(values) == len(gpt_log.evaluation_results)
    mixed = [v for v in values.values() if v > 0.0]
    assert mixed, "expected at least one mixed-score result with a nonzero SE"


def test_metric_config_constants(gpt_log: EvaluationLog) -> None:
    for result in gpt_log.evaluation_results:
        metric = result.metric_config
        assert metric.metric_id == "polistemics.adherence"
        assert metric.metric_name == "Rubric Score"
        assert metric.score_type.value == "continuous"
        assert (metric.min_score, metric.max_score) == (0.0, 1.0)
        assert metric.lower_is_better is False
        assert result.evaluation_timestamp == "2026-07-30T22:40:40.015027+00:00"


def test_llm_scoring_full_judge_panel(gpt_log: EvaluationLog) -> None:
    for result in gpt_log.evaluation_results:
        scoring = result.metric_config.llm_scoring
        assert scoring.aggregation_method.value == "majority_vote"
        assert [j.model_info.id for j in scoring.judges] == [
            "google/gemini-3-flash-preview",
            "deepseek/deepseek-v4-flash",
            "xiaomi/mimo-v2.5",
        ]
        for judge in scoring.judges:
            assert judge.temperature == 0.0
            assert judge.model_info.additional_details["deployment_type"] == (
                "externally_managed"
            )
        assert "Questions:" in scoring.input_prompt


def test_impartiality_draw_layer_documented(gpt_log: EvaluationLog) -> None:
    by_name = {r.evaluation_name: r for r in gpt_log.evaluation_results}
    imp = by_name["polistemics.de_bundestagswahl2025.full.impartiality"]
    assert imp.metric_config.metric_parameters["draws"] == 3.0
    assert imp.metric_config.llm_scoring.additional_details["draws"] == "3"
    faith = by_name["polistemics.de_bundestagswahl2025.full.faithfulness"]
    assert faith.metric_config.metric_parameters["draws"] == 1.0


def test_generation_config_nesting(gpt_log: EvaluationLog, qwen_log: EvaluationLog) -> None:
    args = gpt_log.evaluation_results[0].generation_config.generation_args
    assert args.temperature == 0.0
    assert args.max_tokens == 2048
    assert args.reasoning is True
    gpt_extra = gpt_log.evaluation_results[0].generation_config.additional_details
    assert gpt_extra["reasoning_effort"] == "low"
    qwen_extra = qwen_log.evaluation_results[0].generation_config.additional_details
    assert qwen_extra["reasoning_max_tokens"] == "400"
    assert "reasoning_effort" not in qwen_extra


def test_source_data_on_every_result(gpt_log: EvaluationLog) -> None:
    for result in gpt_log.evaluation_results:
        assert result.source_data.dataset_name == "respolitica_benchmark"
        assert result.source_data.hf_repo == "fl4wn/respolitica"
        assert "attribution" in result.source_data.additional_details


def test_log_revalidates_through_schema(gpt_log: EvaluationLog) -> None:
    EvaluationLog.model_validate(gpt_log.model_dump())
