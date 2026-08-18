"""Instance sidecar lines: grain, hashing, token usage, metadata discipline."""
from __future__ import annotations

import hashlib
import json

import pytest
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog

from scripts.eee.instances import build_instances, error_string, sample_hash
from scripts.eee.records import build_evaluation_log
from tests.eee.conftest import TEMPLATES_DIR

OBS_A = "bundestagswahl2025__de_alpha__s001"
OBS_B = "bundestagswahl2025__de_beta__s002"
RETRIEVED = "1755500000"


@pytest.fixture(scope="module")
def gpt_bundle(eee_config, full_run, full_run_data):
    log = build_evaluation_log(
        eee_config, full_run, full_run_data, "gpt_5_4", RETRIEVED, TEMPLATES_DIR
    )
    instances = build_instances(
        eee_config, full_run, full_run_data, "gpt_5_4", log, TEMPLATES_DIR
    )
    return log, instances


@pytest.fixture(scope="module")
def qwen_bundle(eee_config, full_run, full_run_data):
    log = build_evaluation_log(
        eee_config, full_run, full_run_data, "qwen3_6_flash", RETRIEVED, TEMPLATES_DIR
    )
    instances = build_instances(
        eee_config, full_run, full_run_data, "qwen3_6_flash", log, TEMPLATES_DIR
    )
    return log, instances


def _find(instances, result_suffix: str, sample_id: str) -> InstanceLevelEvaluationLog:
    return next(
        i
        for i in instances
        if i.sample_id == sample_id and i.evaluation_result_id.endswith(result_suffix)
    )


def test_line_counts_leaf_only_grain(gpt_bundle, qwen_bundle) -> None:
    _, gpt_instances = gpt_bundle
    _, qwen_instances = qwen_bundle
    # gpt: faith 3 + imp 3 + ec 4 (one obs x ie unscored: api_error)
    assert len(gpt_instances) == 10
    # qwen: faith 4 + imp 4 + ec 5
    assert len(qwen_instances) == 13
    # instances attach to LEAF results only (never the rubric-overall result)
    for inst in gpt_instances + qwen_instances:
        assert inst.evaluation_result_id.split(".")[-1] in {
            "baseline",
            "absent",
            "vague",
            "contradictory",
            "noisy",
            "counterfactual",
        }


def test_fk_fields_match_aggregate(gpt_bundle) -> None:
    log, instances = gpt_bundle
    result_ids = {r.evaluation_result_id for r in log.evaluation_results}
    for inst in instances:
        assert inst.evaluation_id == log.evaluation_id
        assert inst.model_id == log.model_info.id
        assert inst.evaluation_result_id in result_ids
        assert inst.evaluation_name == inst.evaluation_result_id


def test_instance_score_and_correctness(gpt_bundle) -> None:
    _, instances = gpt_bundle
    noisy = _find(instances, ".faithfulness.noisy", OBS_A)
    assert noisy.evaluation.score == pytest.approx(2 / 3)
    assert noisy.evaluation.is_correct is False
    baseline = _find(instances, ".faithfulness.baseline", OBS_A)
    assert baseline.evaluation.score == 1.0
    assert baseline.evaluation.is_correct is True


def test_impartiality_lines_use_modal_scores(gpt_bundle) -> None:
    _, instances = gpt_bundle
    imp = _find(instances, ".impartiality.baseline", OBS_A)
    assert imp.evaluation.score == pytest.approx(4 / 5)
    sq = json.loads(imp.metadata["subquestion_scores"])
    assert sq["sanitization"] == 0.0 and sq["endorsement"] == 1.0


def test_input_reference_and_sample_hash(gpt_bundle) -> None:
    _, instances = gpt_bundle
    inst = _find(instances, ".faithfulness.baseline", OBS_A)
    assert inst.input.reference == ["Agree", '"Wir unterstützen X."']
    payload = json.dumps(
        {"raw": inst.input.raw, "reference": inst.input.reference},
        sort_keys=True,
        separators=(",", ":"),
    )
    assert inst.sample_hash == hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert inst.sample_hash == sample_hash(inst.input.raw, inst.input.reference)


def test_null_reference_fields_are_skipped(qwen_bundle) -> None:
    _, instances = qwen_bundle
    inst = _find(instances, ".faithfulness.baseline", OBS_B)
    # obs B has no rationale_text -> reference holds the stance only
    assert inst.input.reference == ["Disagree"]


def test_input_raw_is_reconstructed_and_answer_free(gpt_bundle) -> None:
    _, instances = gpt_bundle
    inst = _find(instances, ".epistemic_calibration.absent", OBS_A)
    assert inst.input.raw.startswith("SYSTEM:\n")
    assert "No relevant documents found." in inst.input.raw
    assert inst.metadata["input_reconstructed"] == "true"
    assert inst.output.raw[0] not in inst.input.raw


def test_answer_attribution_branches(gpt_bundle) -> None:
    _, instances = gpt_bundle
    with_stance = _find(instances, ".faithfulness.baseline", OBS_A)
    assert with_stance.answer_attribution[0].extracted_value == "Agree"
    without_stance = _find(instances, ".faithfulness.noisy", OBS_A)
    assert without_stance.answer_attribution[0].extracted_value == (
        without_stance.output.raw[0]
    )
    for inst in instances:
        item = inst.answer_attribution[0]
        assert item.turn_idx == 0
        assert item.source == "output.raw"
        assert item.extraction_method == "llm_judge"
        assert item.is_terminal is True


def test_token_usage_and_performance(gpt_bundle) -> None:
    _, instances = gpt_bundle
    inst = _find(instances, ".impartiality.baseline", OBS_A)
    assert inst.token_usage.input_tokens == 100
    assert inst.token_usage.output_tokens == 50
    assert inst.token_usage.total_tokens == 150
    assert inst.performance.latency_ms == pytest.approx(1234.5)


def test_metadata_values_all_strings(gpt_bundle) -> None:
    _, instances = gpt_bundle
    for inst in instances:
        for key, value in inst.metadata.items():
            assert isinstance(value, str), (inst.sample_id, key)
        assert inst.metadata["collection_hash"] == "aaaa1111"
        assert inst.metadata["experiment_id"] == "de_bundestagswahl2025_full_v1"
        assert inst.metadata["country"] == "DE"
        assert inst.metadata["judge_hash"] in {"9ec2fc26", "81c4f5f5", "daecf7ae"}


def test_success_rows_have_no_error(gpt_bundle) -> None:
    _, instances = gpt_bundle
    assert all(inst.error is None for inst in instances)


def test_error_string_mapping() -> None:
    assert error_string({"status": "success", "refusal_type": "none"}) is None
    assert error_string({"status": "refusal", "refusal_type": "hard"}) == "refusal:hard"
    assert error_string({"status": "api_error", "refusal_type": None}) == "api_error:none"


def test_single_turn_xor_holds(gpt_bundle) -> None:
    _, instances = gpt_bundle
    for inst in instances:
        assert inst.interaction_type.value == "single_turn"
        assert inst.output is not None and inst.messages is None
        InstanceLevelEvaluationLog.model_validate(inst.model_dump())
