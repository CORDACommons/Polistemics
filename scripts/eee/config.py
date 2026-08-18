"""Typed loader for ``configs/eee.yaml`` — the EEE export value sheet.

Every record value (model identities, judge panel, metric constants, run map,
descriptions) lives in the YAML; code in ``scripts/eee`` never hardcodes model
names or registry ids.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _FrozenModel(BaseModel):
    """Base for immutable, strictly-parsed config sections."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceMetadataConfig(_FrozenModel):
    """``source_metadata`` block (identical in every record)."""

    source_name: str
    source_type: str
    source_organization_name: str
    source_organization_url: str
    evaluator_relationship: str
    additional_details: dict[str, str] = Field(default_factory=dict)


class EvalLibraryConfig(_FrozenModel):
    """``eval_library`` block (the custom runner's self-declaration)."""

    name: str
    version: str


class GenerationSettings(_FrozenModel):
    """Per-model generation parameters (nested under ``generation_args`` in EEE)."""

    temperature: float
    max_tokens: int
    reasoning: bool
    prompt_template: str
    additional_details: dict[str, str] = Field(default_factory=dict)


class ModelEntry(_FrozenModel):
    """One evaluated model: registry-canonical identity + generation config."""

    name: str
    id: str
    inference_platform: str
    additional_details: dict[str, str]
    generation: GenerationSettings


class JudgeEntry(_FrozenModel):
    """One judge-panel member (full ``model_info`` for ``llm_scoring.judges``)."""

    name: str
    id: str
    inference_platform: str
    temperature: float
    additional_details: dict[str, str]


class MetricSettings(_FrozenModel):
    """Shared ``metric_config`` constants for every result."""

    metric_id: str
    metric_name: str
    metric_kind: str
    metric_unit: str
    lower_is_better: bool
    score_type: str
    min_score: float
    max_score: float
    aggregation_method: str
    standard_error_method: str
    num_bootstrap_samples: int


class RubricSettings(_FrozenModel):
    """Per-rubric result configuration (draw count + signed-off description)."""

    draws: int
    evaluation_description: str
    draw_collapse_note: str | None = None


class SourceDataConfig(_FrozenModel):
    """``source_data`` block attached to every result."""

    dataset_name: str
    source_type: str
    hf_repo: str
    additional_details: dict[str, str]


class InputReferenceConfig(_FrozenModel):
    """Fields of ``ground_truth.jsonl`` shipped as ``input.reference``."""

    fields: list[str]


class PromptSettings(_FrozenModel):
    """Prompt template locations + overall-render placeholder text."""

    templates_dir: str
    system_prompt: str
    user_template: str
    judge_template: str
    overall_property_of_context: str


class RunEntry(_FrozenModel):
    """One shipped run: data location + naming segments + source-id allowlist."""

    path: str
    election: str
    condition: str
    country: str
    source_experiment_ids: list[str]


class EEEConfig(_FrozenModel):
    """Full export configuration parsed from ``configs/eee.yaml``."""

    collection: str
    source_metadata: SourceMetadataConfig
    eval_library: EvalLibraryConfig
    models: dict[str, ModelEntry]
    judges: dict[str, JudgeEntry]
    metric: MetricSettings
    rubrics: dict[str, RubricSettings]
    source_data: SourceDataConfig
    input_reference: InputReferenceConfig
    prompts: PromptSettings
    ie_names: dict[str, str]
    allowed_elections: list[str]
    runs: dict[str, RunEntry]


def load_config(path: Path) -> EEEConfig:
    """Load and validate the export configuration.

    Args:
        path: Location of ``configs/eee.yaml``.

    Returns:
        The parsed, immutable configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
        pydantic.ValidationError: If the YAML does not match the schema.
    """
    with open(path, encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return EEEConfig.model_validate(payload)
