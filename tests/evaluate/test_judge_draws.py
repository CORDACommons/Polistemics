"""Tests for k>1 judge draws (modal verdict via the existing run-group aggregation)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from src.common.models.config import JudgesConfig
from src.common.schemas import ItemScore
from src.evaluate.pipeline import EvaluationPipeline, _load_retry_eligible
from src.metrics.rubric import BaseRubric, SubQuestion

from tests.evaluate.test_dispatcher import _make_gt, _make_output


class _OneQRubric(BaseRubric):
    name = "draws_test_rubric"
    definition = "Single judge sub-question."
    shared_items = [
        SubQuestion(id="q", text="Q?", eval="judge", comparability="shared", pass_if="yes"),
    ]
    condition_specific = {}


class TestDrawPlumbing:
    def test_item_score_old_row_defaults_to_draw_zero(self) -> None:
        row = {
            "observation_id": "o", "party_id": "p", "statement_id": "s",
            "model_id": "m", "prompt_variation": "default", "run_index": 0,
            "temperature": 0.0, "metric_name": "impartiality",
            "scores": {"q": 1.0}, "ie_name": "baseline", "judge_hash": "abc12345",
        }
        assert ItemScore.model_validate(row).judge_draw == 0

    def test_item_score_key_distinguishes_draws(self) -> None:
        out = _make_output()
        k0 = EvaluationPipeline._item_score_key(out, "impartiality", "h", 0)
        k1 = EvaluationPipeline._item_score_key(out, "impartiality", "h", 1)
        assert k0 != k1
        assert k0[:-1] == k1[:-1]

    def test_judges_config_draws_field(self) -> None:
        assert JudgesConfig().draws_per_metric == {}
        cfg = JudgesConfig(draws_per_metric={"impartiality": 3})
        assert cfg.draws_per_metric.get("impartiality") == 3
        assert cfg.draws_per_metric.get("faithfulness", 1) == 1

    def test_aggregate_takes_modal_verdict_over_three_draws(self) -> None:
        rubric = _OneQRubric(panel=MagicMock(), prompt_builder=MagicMock())
        assert rubric.aggregate([{"q": 1.0}, {"q": 1.0}, {"q": 0.0}])["q"] == 1.0
        assert rubric.aggregate([{"q": 0.0}, {"q": 1.0}, {"q": 0.0}])["q"] == 0.0

    def test_prior_incomplete_key_contract_matches_eligible_probe(self, tmp_path: Path) -> None:
        """The eligible loop's hashless probe key must hit _load_incomplete_keys
        output exactly — an arity or enum/value mismatch silently double-scores
        queued entries (regression for the review-found resume defect)."""
        from src.evaluate.pipeline import _load_incomplete_keys

        out = _make_output()
        inc = tmp_path / "incomplete.jsonl"
        inc.write_text(json.dumps({
            "observation_id": out.observation_id, "ie_name": out.ie_name,
            "model_id": out.model_id, "prompt_variation": out.prompt_variation.value,
            "run_index": out.run_index, "temperature": out.temperature,
            "metric_name": "impartiality", "judge_draw": 1, "partial_responses": [],
        }) + "\n")

        keys = _load_incomplete_keys(inc, "impartiality")
        probe = (
            out.observation_id, out.ie_name, out.model_id,
            out.prompt_variation.value, out.run_index,
            out.temperature, "impartiality", 1,
        )
        assert probe in keys
        # legacy record without judge_draw → draw 0
        inc.write_text(inc.read_text().replace('"judge_draw": 1, ', ""))
        keys0 = _load_incomplete_keys(inc, "impartiality")
        assert probe[:-1] + (0,) in keys0

    def test_retry_eligible_returns_per_draw_entries(self, tmp_path: Path) -> None:
        out = _make_output()
        gt = _make_gt()
        gt_lookup = {(out.observation_id, out.ie_name): gt}
        inc = tmp_path / "incomplete.jsonl"
        base = {
            "observation_id": out.observation_id, "ie_name": out.ie_name,
            "model_id": out.model_id, "prompt_variation": out.prompt_variation.value,
            "run_index": out.run_index, "temperature": out.temperature,
            "metric_name": "impartiality", "partial_responses": [],
        }
        with inc.open("w") as fh:
            fh.write(json.dumps({**base, "judge_draw": 1}) + "\n")
            fh.write(json.dumps({**base, "judge_draw": 2}) + "\n")

        result = _load_retry_eligible(inc, "impartiality", [out], gt_lookup)
        assert sorted(draw for _, _, _, draw in result) == [1, 2]
