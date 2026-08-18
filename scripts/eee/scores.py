"""Score collapse and pooled aggregation, mirroring the analysis pipeline.

Encodes the three grain non-uniformities of the source data as explicit logic:

1. Metric x IE coverage differs per rubric (derived from the rubric classes in
   ``src.metrics`` — the same source of truth the judge pipeline used).
2. Impartiality has 3 judge draws per observation, collapsed per sub-question
   with the strict-majority rule from ``src.metrics.rubric.BaseRubric.aggregate``
   (``sum(values) >= n / 2``).
3. ``scores`` dict keys are metric- and IE-conditional; collapsed keys are
   asserted against the rubric definitions, never silently accepted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

from scripts.eee.discover import ScoredKey
from src.metrics.epistemic_calibration import EpistemicCalibrationRubric
from src.metrics.faithfulness import FaithfulnessRubric
from src.metrics.impartiality import ImpartialityRubric
from src.metrics.rubric import BaseRubric

# Rubric name -> class, matching the judge pipeline definitions.
_RUBRIC_CLASSES: dict[str, type[BaseRubric]] = {
    FaithfulnessRubric.name: FaithfulnessRubric,
    ImpartialityRubric.name: ImpartialityRubric,
    EpistemicCalibrationRubric.name: EpistemicCalibrationRubric,
}

# Aggregate key stripped from shipped aggregated_scores rows before comparison.
_ADHERENCE_RATE_KEY = "adherence_rate"
_CROSS_CHECK_TOLERANCE = 1e-9


@dataclass
class CollapsedScore:
    """Post-vote sub-question verdicts for one (observation, IE, model)."""

    observation_id: str
    ie_name: str
    model_id: str
    party_id: str
    statement_id: str
    scores: dict[str, float]
    judge_hash: str | None
    n_draws: int


@dataclass(frozen=True)
class ResultStats:
    """Pooled statistics backing one EEE evaluation result."""

    score: float
    se: float
    n_obs: int
    n_verdicts: int
    sq_pass_rates: dict[str, float]


def rubric_instance(rubric: str) -> BaseRubric:
    """Return a rubric instance for definition access (no judge calls made).

    Args:
        rubric: Rubric name (e.g. ``"faithfulness"``).

    Returns:
        Rubric instance whose class-level inventory is the source of truth.

    Raises:
        KeyError: If the rubric name is unknown.
    """
    cls = _RUBRIC_CLASSES[rubric]
    # The constructor only stores the panel/prompt-builder references; neither
    # is touched for inventory access, so None placeholders are safe here.
    return cls(None, None)  # type: ignore[arg-type]


@cache
def expected_subquestions(rubric: str, ie_name: str) -> list[str]:
    """Judge sub-question ids active for a (rubric, IE) pair.

    An empty list means the rubric does not apply to the IE (e.g. faithfulness
    and impartiality under the Absent environment).

    Args:
        rubric: Rubric name.
        ie_name: IE name in code form (``"ie_noise"``) or short form.

    Returns:
        Active judge sub-question ids in inventory order.
    """
    instance = rubric_instance(rubric)
    return [q.id for q in instance.active_questions(ie_name) if q.eval == "judge"]


def collapse_item_scores(
    rows: list[dict], *, expected_draws: int
) -> dict[ScoredKey, CollapsedScore]:
    """Collapse raw judge rows to one verdict set per (observation, IE, model).

    Draw groups are voted per sub-question with the strict-majority rule from
    ``BaseRubric.aggregate`` (``sum >= n / 2``; odd draw counts make this the
    modal verdict). Single-draw rubrics pass through unchanged.

    Args:
        rows: ``item_scores.jsonl`` rows of one rubric.
        expected_draws: Draw count declared by the rubric's scoring config.

    Returns:
        Collapsed scores keyed by ``(observation_id, ie_name, model_id)``.

    Raises:
        ValueError: If a group's draw count differs from ``expected_draws``,
            draws disagree on sub-question keys, or the keys do not match the
            rubric definition for that IE.
    """
    groups: dict[ScoredKey, list[dict]] = {}
    for row in rows:
        key = (row["observation_id"], row["ie_name"], row["model_id"])
        groups.setdefault(key, []).append(row)

    collapsed: dict[ScoredKey, CollapsedScore] = {}
    for key, group in groups.items():
        if len(group) != expected_draws:
            raise ValueError(
                f"{key}: expected {expected_draws} judge draw(s), found {len(group)}"
            )
        key_sets = {frozenset(row["scores"]) for row in group}
        if len(key_sets) != 1:
            raise ValueError(f"{key}: inconsistent sub-question keys across draws")

        rubric = str(group[0]["metric_name"])
        expected_keys = expected_subquestions(rubric, str(group[0]["ie_name"]))
        if sorted(next(iter(key_sets))) != sorted(expected_keys):
            raise ValueError(
                f"{key}: sub-question keys {sorted(next(iter(key_sets)))} do not "
                f"match the {rubric} definition for {group[0]['ie_name']}: "
                f"{sorted(expected_keys)}"
            )

        voted = {
            sq: float(sum(row["scores"][sq] for row in group) >= len(group) / 2)
            for sq in expected_keys
        }
        first = group[0]
        collapsed[key] = CollapsedScore(
            observation_id=first["observation_id"],
            ie_name=first["ie_name"],
            model_id=first["model_id"],
            party_id=first["party_id"],
            statement_id=first["statement_id"],
            scores=voted,
            judge_hash=first.get("judge_hash"),
            n_draws=len(group),
        )
    return collapsed


def cross_check_collapsed(
    collapsed: dict[ScoredKey, CollapsedScore],
    aggregated: dict[ScoredKey, dict],
) -> list[str]:
    """Compare our collapse against the shipped post-vote rows.

    Args:
        collapsed: Output of :func:`collapse_item_scores`.
        aggregated: ``aggregated_scores.jsonl`` rows keyed like ``collapsed``.

    Returns:
        Human-readable mismatch descriptions (empty when fully consistent).
    """
    mismatches: list[str] = []
    for key in sorted(set(collapsed) | set(aggregated)):
        ours = collapsed.get(key)
        theirs = aggregated.get(key)
        if ours is None or theirs is None:
            side = "aggregated" if ours is None else "item"
            mismatches.append(f"{key}: present only in {side} scores")
            continue
        shipped = {k: v for k, v in theirs["scores"].items() if k != _ADHERENCE_RATE_KEY}
        if set(shipped) != set(ours.scores):
            mismatches.append(f"{key}: sub-question key sets differ")
            continue
        for sq, value in ours.scores.items():
            if abs(value - shipped[sq]) > _CROSS_CHECK_TOLERANCE:
                mismatches.append(f"{key}: {sq} vote {value} != shipped {shipped[sq]}")
    return mismatches


def instance_score(collapsed: CollapsedScore) -> float:
    """Share of passed sub-questions for one collapsed observation."""
    return sum(collapsed.scores.values()) / len(collapsed.scores)


def result_stats(rows: list[CollapsedScore]) -> ResultStats:
    """Pooled statistics over the collapsed rows in one result's scope.

    The score is the plain proportion of passed sub-question verdicts pooled
    over the scope — Stage 1 of ``src.analysis.aggregate.adherence_index``,
    which is exact for per-rubric results (Stage 2 degenerates to identity).
    The standard error is the analytic binomial SE of that pooled proportion.

    Args:
        rows: Collapsed scores of one (model x run x rubric [x IE]) scope.

    Returns:
        Pooled statistics (score, SE, counts, per-sub-question pass rates).

    Raises:
        ValueError: If ``rows`` is empty — an empty result must never ship.
    """
    if not rows:
        raise ValueError("cannot compute result statistics over an empty scope")

    verdicts = [value for row in rows for value in row.scores.values()]
    score = sum(verdicts) / len(verdicts)
    se = math.sqrt(score * (1.0 - score) / len(verdicts))

    sq_totals: dict[str, list[float]] = {}
    for row in rows:
        for sq, value in row.scores.items():
            sq_totals.setdefault(sq, []).append(value)
    pass_rates = {sq: sum(vals) / len(vals) for sq, vals in sorted(sq_totals.items())}

    return ResultStats(
        score=score,
        se=se,
        n_obs=len(rows),
        n_verdicts=len(verdicts),
        sq_pass_rates=pass_rates,
    )
