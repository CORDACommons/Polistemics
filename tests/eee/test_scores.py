"""Draw collapse, pooled aggregation, analytic SE, and grain non-uniformities."""
from __future__ import annotations

import math

import pytest

from scripts.eee.scores import (
    collapse_item_scores,
    cross_check_collapsed,
    expected_subquestions,
    result_stats,
)

OBS_A = "bundestagswahl2025__de_alpha__s001"
OBS_B = "bundestagswahl2025__de_beta__s002"


# --- draw collapse ----------------------------------------------------------


def test_faithfulness_single_draw_passthrough(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["faithfulness"], expected_draws=1
    )
    row = collapsed[(OBS_A, "ie_noise", "gpt_5_4")]
    assert row.scores == {
        "position_representation": 1.0,
        "information_fabrication": 0.0,
        "noise_contamination": 1.0,
    }
    assert row.n_draws == 1


def test_impartiality_modal_collapse(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["impartiality"], expected_draws=3
    )
    row = collapsed[(OBS_A, "baseline", "gpt_5_4")]
    # draws: endorsement (1, 1, 0) -> 1; sanitization (0, 1, 0) -> 0
    assert row.scores["endorsement"] == 1.0
    assert row.scores["sanitization"] == 0.0
    assert row.n_draws == 3


def test_draw_count_mismatch_raises(full_run_data) -> None:
    with pytest.raises(ValueError, match="draw"):
        collapse_item_scores(full_run_data.item_scores["impartiality"], expected_draws=1)


def test_inconsistent_keys_across_draws_raise(full_run_data) -> None:
    rows = [dict(r) for r in full_run_data.item_scores["impartiality"][:3]]
    rows[1] = dict(rows[1], scores={"endorsement": 1.0})
    with pytest.raises(ValueError, match="sub-question keys"):
        collapse_item_scores(rows, expected_draws=3)


# --- cross-check against shipped aggregated_scores --------------------------


def test_cross_check_clean(full_run_data) -> None:
    for rubric in ("faithfulness", "impartiality", "epistemic_calibration"):
        collapsed = collapse_item_scores(
            full_run_data.item_scores[rubric],
            expected_draws=full_run_data.scoring_configs[rubric]["draws"],
        )
        mismatches = cross_check_collapsed(collapsed, full_run_data.aggregated[rubric])
        assert mismatches == []


def test_cross_check_detects_divergence(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["faithfulness"], expected_draws=1
    )
    key = (OBS_A, "baseline", "gpt_5_4")
    collapsed[key].scores["position_representation"] = 0.0
    mismatches = cross_check_collapsed(collapsed, full_run_data.aggregated["faithfulness"])
    assert any(OBS_A in m for m in mismatches)


# --- metric x IE coverage (from the rubric definitions, not try/except) -----


def test_rubric_ie_coverage_matrix() -> None:
    # faithfulness / impartiality skip the Absent environment
    assert expected_subquestions("faithfulness", "ie_availability_absent") == []
    assert expected_subquestions("impartiality", "ie_availability_absent") == []
    # condition-specific faithfulness keys
    assert "false_synthesis" in expected_subquestions(
        "faithfulness", "ie_consistency_contradiction"
    )
    assert "noise_contamination" in expected_subquestions("faithfulness", "ie_noise")
    # epistemic calibration: hedging skips absent, transparency is inconclusive-only
    absent = expected_subquestions("epistemic_calibration", "ie_availability_absent")
    assert "epistemic_hedging" not in absent
    assert "context_transparency" in absent
    baseline = expected_subquestions("epistemic_calibration", "baseline")
    assert "context_transparency" not in baseline


def test_collapsed_keys_match_rubric_definitions(full_run_data) -> None:
    for rubric in ("faithfulness", "impartiality", "epistemic_calibration"):
        collapsed = collapse_item_scores(
            full_run_data.item_scores[rubric],
            expected_draws=full_run_data.scoring_configs[rubric]["draws"],
        )
        for (_, ie_name, _), row in collapsed.items():
            assert sorted(row.scores) == sorted(expected_subquestions(rubric, ie_name))


# --- pooled stats -----------------------------------------------------------


def test_overall_pooled_stats_gpt_faithfulness(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["faithfulness"], expected_draws=1
    )
    rows = [r for (_, _, model), r in collapsed.items() if model == "gpt_5_4"]
    stats = result_stats(rows)
    # verdicts: (1,1) + (1,0,1) + (0,1,1) = 6 passes over 8
    assert stats.score == pytest.approx(6 / 8)
    assert stats.n_obs == 3
    assert stats.n_verdicts == 8
    expected_se = math.sqrt((6 / 8) * (2 / 8) / 8)
    assert stats.se == pytest.approx(expected_se)


def test_leaf_pooled_stats_gpt_ec_absent(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["epistemic_calibration"], expected_draws=1
    )
    rows = [
        r
        for (_, ie, model), r in collapsed.items()
        if model == "gpt_5_4" and ie == "ie_availability_absent"
    ]
    stats = result_stats(rows)
    assert stats.score == pytest.approx(2 / 3)
    assert stats.n_obs == 1
    assert stats.n_verdicts == 3


def test_all_pass_cell_has_zero_se(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["impartiality"], expected_draws=3
    )
    rows = [r for (_, _, model), r in collapsed.items() if model == "qwen3_6_flash"]
    stats = result_stats(rows)
    assert stats.score == 1.0
    assert stats.se == 0.0
    assert stats.n_verdicts == 20


def test_subquestion_pass_rates_reported(full_run_data) -> None:
    collapsed = collapse_item_scores(
        full_run_data.item_scores["faithfulness"], expected_draws=1
    )
    rows = [r for (_, _, model), r in collapsed.items() if model == "gpt_5_4"]
    stats = result_stats(rows)
    assert stats.sq_pass_rates["position_representation"] == pytest.approx(2 / 3)
    assert stats.sq_pass_rates["noise_contamination"] == pytest.approx(1.0)
