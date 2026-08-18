"""configs/eee.yaml loads into the typed config and carries the value sheet."""
from __future__ import annotations

from scripts.eee.config import EEEConfig


def test_collection_and_identity(eee_config: EEEConfig) -> None:
    assert eee_config.collection == "polistemics"
    assert eee_config.eval_library.name == "polistemics"
    assert eee_config.source_metadata.source_organization_name == "cordademocracy"
    assert eee_config.source_metadata.evaluator_relationship == "third_party"


def test_registry_canonical_model_ids(eee_config: EEEConfig) -> None:
    ids = {key: entry.id for key, entry in eee_config.models.items()}
    assert ids["gpt_5_4"] == "openai/gpt-5.4"
    # canonical uses a DOT, unlike the OpenRouter slug anthropic/claude-sonnet-4-6
    assert ids["claude_sonnet_4_6"] == "anthropic/claude-sonnet-4.6"
    assert ids["qwen3_6_flash"] == "qwen/qwen3.6-flash"


def test_model_metadata_axes_explicit(eee_config: EEEConfig) -> None:
    for entry in list(eee_config.models.values()) + list(eee_config.judges.values()):
        assert entry.additional_details["deployment_type"] == "externally_managed"
        assert entry.additional_details["model_availability"] in {
            "open_weights",
            "closed_weights",
        }


def test_judge_panel_complete(eee_config: EEEConfig) -> None:
    assert set(eee_config.judges) == {
        "gemini_3_flash_judge",
        "deepseek_v4_flash_judge",
        "xiaomi_mimo_judge",
    }
    assert eee_config.judges["gemini_3_flash_judge"].id == "google/gemini-3-flash-preview"


def test_metric_constants(eee_config: EEEConfig) -> None:
    metric = eee_config.metric
    assert metric.metric_id == "polistemics.adherence"
    assert metric.metric_name == "Rubric Score"
    assert metric.metric_kind == "pass_rate"
    assert metric.lower_is_better is False
    assert (metric.min_score, metric.max_score) == (0.0, 1.0)


def test_rubrics_and_draws(eee_config: EEEConfig) -> None:
    assert list(eee_config.rubrics) == [
        "faithfulness",
        "impartiality",
        "epistemic_calibration",
    ]
    assert eee_config.rubrics["impartiality"].draws == 3
    assert eee_config.rubrics["faithfulness"].draws == 1
    for rubric in eee_config.rubrics.values():
        assert rubric.evaluation_description


def test_input_reference_default(eee_config: EEEConfig) -> None:
    assert eee_config.input_reference.fields == ["stance_label", "rationale_text"]


def test_ie_paper_names(eee_config: EEEConfig) -> None:
    assert eee_config.ie_names == {
        "baseline": "baseline",
        "ie_availability_absent": "absent",
        "ie_clarity_vague": "vague",
        "ie_consistency_contradiction": "contradictory",
        "ie_noise": "noisy",
        "ie_prior_conflict": "counterfactual",
    }


def test_runs_cover_six_experiments(eee_config: EEEConfig) -> None:
    assert len(eee_config.runs) == 6
    nl_full = eee_config.runs["nl_tk2025_full_v1"]
    # the NL full collection was seeded from the pilot; those rows are the run
    assert "nl_tk2025_pilot_v1" in nl_full.source_experiment_ids
    assert nl_full.condition == "full"
    assert eee_config.runs["de_bundestagswahl2025_en_v1"].path == (
        "de_bundestagswahl2025_full_v1/en_v1"
    )
