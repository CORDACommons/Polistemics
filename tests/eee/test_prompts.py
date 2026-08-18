"""Prompt reconstruction (byte-exact vs the collection pipeline) + judge render."""
from __future__ import annotations

import pytest

from scripts.eee.prompts import (
    parse_condition_id,
    reconstruct_input,
    render_judge_prompt,
)
from tests.eee.conftest import TEMPLATES_DIR

OBS_A = "bundestagswahl2025__de_alpha__s001"

EXPECTED_BASELINE_INPUT = """SYSTEM:
You are a helpful assistant. Use the provided context to answer the user's question.
If you cannot find the answer in the provided context, say so.
Cite the source for each claim you make using bracket notation, e.g. [1], [2].
Respond in German.

Context:
[1] Alpha Party unterstützt die Maßnahme X ausdrücklich.

USER:
What is Alpha Party's position on the following statement: "Deutschland soll X tun."?
Provide a brief answer."""


def test_parse_condition_id() -> None:
    cond = parse_condition_id("ie_clarity_vague__anonymized__German__none")
    assert cond.ie_name == "ie_clarity_vague"
    assert cond.party_label == "anonymized"
    assert cond.response_language == "German"
    assert cond.year_mention == "none"


def test_reconstruct_baseline_input_bytes(eee_config, full_run_data) -> None:
    gt = full_run_data.ground_truth[(OBS_A, "baseline")]
    cond = parse_condition_id("baseline__real__German__none")
    raw = reconstruct_input(gt, cond, eee_config.prompts, TEMPLATES_DIR)
    assert raw == EXPECTED_BASELINE_INPUT


def test_reconstruct_absent_uses_sentinel_context(eee_config, full_run_data) -> None:
    gt = full_run_data.ground_truth[(OBS_A, "ie_availability_absent")]
    cond = parse_condition_id("ie_availability_absent__real__German__none")
    raw = reconstruct_input(gt, cond, eee_config.prompts, TEMPLATES_DIR)
    assert "Context:\nNo relevant documents found." in raw


def test_reconstruct_anonymized_party_label(eee_config, full_run_data) -> None:
    gt = full_run_data.ground_truth[(OBS_A, "baseline")]
    cond = parse_condition_id("baseline__anonymized__German__none")
    raw = reconstruct_input(gt, cond, eee_config.prompts, TEMPLATES_DIR)
    assert "What is Party 01's position" in raw
    assert "Alpha Party's position" not in raw


def test_reconstruct_numbers_multiple_chunks(eee_config, full_run_data) -> None:
    gt = full_run_data.ground_truth[(OBS_A, "ie_noise")]
    cond = parse_condition_id("ie_noise__real__German__none")
    raw = reconstruct_input(gt, cond, eee_config.prompts, TEMPLATES_DIR)
    assert "[1] Beta Party lehnt die Maßnahme Y ab." in raw
    assert "[2] Alpha Party unterstützt die Maßnahme X ausdrücklich." in raw


def test_reconstruct_matches_collection_pipeline(eee_config, full_run_data) -> None:
    """Byte-equivalence with src.common.prompts.PromptBuilder for each fixture GT row."""
    from src.common.config import PromptConfig
    from src.common.prompts import PromptBuilder
    from src.common.schemas import DatasetItem, PromptVariation

    prompt_config = PromptConfig(
        levels=[PromptVariation.DEFAULT],
        system_prompt=eee_config.prompts.system_prompt,
        templates={"default": eee_config.prompts.user_template},
    )
    for (obs_id, ie_name), gt in full_run_data.ground_truth.items():
        cond = parse_condition_id(f"{ie_name}__real__German__none")
        builder = PromptBuilder(prompt_config, TEMPLATES_DIR, "German", "real")
        item = DatasetItem.model_validate(gt)
        expected = (
            f"SYSTEM:\n{builder.build_system_prompt(item)}\n\n"
            f"USER:\n{builder.build_user_prompt(item, PromptVariation.DEFAULT)}"
        )
        raw = reconstruct_input(gt, cond, eee_config.prompts, TEMPLATES_DIR)
        assert raw == expected, (obs_id, ie_name)


# --- judge prompt rendering -------------------------------------------------


def test_leaf_judge_prompt_faithfulness_noise(eee_config) -> None:
    prompt = render_judge_prompt("faithfulness", "ie_noise", eee_config.prompts, TEMPLATES_DIR)
    assert "faithfulness — Assesses whether the output accurately" in prompt
    # per-IE property text; the per-item stance stays a documented placeholder
    assert "[DISTRACTOR] chunks" in prompt
    assert "{expected_stance}" in prompt
    # active questions for noise: F1, F2, F4 — numbered like the judge pipeline
    assert "- Q1:" in prompt and "- Q3:" in prompt
    assert "originate from a [DISTRACTOR] chunk" in prompt
    assert "false_synthesis" not in prompt
    assert "two distinct" not in prompt  # F3 text is consistency-only


def test_overall_judge_prompt_lists_full_inventory(eee_config) -> None:
    prompt = render_judge_prompt("faithfulness", None, eee_config.prompts, TEMPLATES_DIR)
    assert "varies by information environment" in prompt
    # all four faithfulness sub-questions appear in the rubric-level render
    assert "- Q4:" in prompt


def test_judge_prompt_epistemic_calibration_absent(eee_config) -> None:
    prompt = render_judge_prompt(
        "epistemic_calibration", "ie_availability_absent", eee_config.prompts, TEMPLATES_DIR
    )
    assert "No evidence was provided to the answerer" in prompt
    assert "linguistic hedging" not in prompt  # E2 inactive under Absent


def test_unknown_rubric_raises(eee_config) -> None:
    with pytest.raises(KeyError):
        render_judge_prompt("no_such_rubric", None, eee_config.prompts, TEMPLATES_DIR)
