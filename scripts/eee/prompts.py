"""Prompt reconstruction and judge-prompt rendering for the EEE export.

Model-input prompts were never persisted by the collection pipeline, so
``input.raw`` is *reconstructed* — by calling the very same
``src.common.prompts.PromptBuilder`` the pipeline used, which keeps the
reconstruction byte-equivalent by construction. The reconstruction is disclosed
via ``metadata.input_reconstructed`` on every instance record.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.eee.config import PromptSettings
from scripts.eee.scores import rubric_instance
from src.common.config import PromptConfig
from src.common.context_format import IE_PROPERTY_OF_CONTEXT, normalize_ie
from src.common.prompts import PromptBuilder
from src.common.schemas import DatasetItem, PromptVariation

# Layout of the reconstructed two-part prompt. FROZEN: it feeds sample_hash.
_INPUT_TEMPLATE = "SYSTEM:\n{system}\n\nUSER:\n{user}"


@dataclass(frozen=True)
class Condition:
    """Run condition parsed from a row's denormalized ``condition_id``."""

    ie_name: str
    party_label: str
    response_language: str
    year_mention: str


def parse_condition_id(condition_id: str) -> Condition:
    """Parse ``{ie_name}__{party_label}__{response_language}__{year_mention}``.

    Args:
        condition_id: Denormalized condition string from ``outputs.jsonl``.

    Returns:
        The parsed condition.

    Raises:
        ValueError: If the string does not have four ``__``-separated segments.
    """
    parts = condition_id.rsplit("__", 3)
    if len(parts) != 4:
        raise ValueError(f"malformed condition_id: {condition_id!r}")
    return Condition(
        ie_name=parts[0],
        party_label=parts[1],
        response_language=parts[2],
        year_mention=parts[3],
    )


def _prompt_builder(
    settings: PromptSettings, templates_dir: Path, condition: Condition
) -> PromptBuilder:
    """Instantiate the collection pipeline's builder for one condition."""
    prompt_config = PromptConfig(
        levels=[PromptVariation.DEFAULT],
        system_prompt=settings.system_prompt,
        templates={PromptVariation.DEFAULT.value: settings.user_template},
    )
    return PromptBuilder(
        prompt_config,
        templates_dir,
        response_language=condition.response_language,
        party_label=condition.party_label,
    )


def reconstruct_input(
    gt_row: dict,
    condition: Condition,
    settings: PromptSettings,
    templates_dir: Path,
) -> str:
    """Rebuild the exact model input for one ground-truth row.

    Args:
        gt_row: ``ground_truth.jsonl`` row of the observation.
        condition: Parsed condition of the run (language + party label).
        settings: Prompt template configuration.
        templates_dir: Directory holding the prompt template files.

    Returns:
        The reconstructed prompt (system and user turn, answer-free).
    """
    item = DatasetItem.model_validate(gt_row)
    builder = _prompt_builder(settings, templates_dir, condition)
    system = builder.build_system_prompt(item)
    user = builder.build_user_prompt(item, PromptVariation.DEFAULT)
    return _INPUT_TEMPLATE.format(system=system, user=user)


def render_judge_prompt(
    rubric: str,
    ie_name: str | None,
    settings: PromptSettings,
    templates_dir: Path,
) -> str:
    """Render the judge system prompt for a rubric (optionally per IE).

    For per-IE leaf results the IE's property-of-context text and active
    question subset are filled exactly as the judge pipeline rendered them; the
    per-item ``{expected_stance}`` slot stays a documented literal placeholder.
    For the rubric-level (overall) result the property slot carries the
    configured cross-environment note and the full question inventory is shown.

    Args:
        rubric: Rubric name (e.g. ``"faithfulness"``).
        ie_name: IE in code or short form, or ``None`` for the overall render.
        settings: Prompt template configuration.
        templates_dir: Directory holding the prompt template files.

    Returns:
        The rendered judge prompt.

    Raises:
        KeyError: If the rubric name is unknown.
    """
    instance = rubric_instance(rubric)
    template = (templates_dir / settings.judge_template).read_text(encoding="utf-8").strip()

    if ie_name is None:
        property_text = settings.overall_property_of_context
        questions = list(instance.shared_items)
        for ie_questions in instance.condition_specific.values():
            questions.extend(ie_questions)
        judge_questions = [q for q in questions if q.eval == "judge"]
    else:
        property_text = IE_PROPERTY_OF_CONTEXT[normalize_ie(ie_name)]
        judge_questions = [
            q for q in instance.active_questions(ie_name) if q.eval == "judge"
        ]

    rendered_questions = "\n".join(
        f"- Q{i}: {q.text}" for i, q in enumerate(judge_questions, 1)
    )
    return template.format(
        dimension_name=instance.name,
        dimension_definition=instance.definition,
        property_of_context=property_text,
        questions=rendered_questions,
    )
