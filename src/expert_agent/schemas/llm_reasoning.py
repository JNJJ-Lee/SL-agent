"""Cited interpretation schema, separate from immutable measured structures."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CitedMeasurement(StrictModel):
    observation_ref: str = Field(min_length=2, max_length=400)
    observed_value: Any = None


class CitedEvidence(StrictModel):
    statement: str = Field(min_length=1, max_length=1500)
    measurements: list[CitedMeasurement] = Field(min_length=1, max_length=8)


class PhysicalHypothesis(StrictModel):
    id: str = Field(min_length=1, max_length=60)
    family: Literal["lens", "non_lens"]
    configuration: str = Field(min_length=1, max_length=200)
    member_structure_ids: list[str] = Field(max_length=12)
    source_configuration_ids: list[str] = Field(default_factory=list, max_length=12,
        description="Each listed program configuration must have EXACTLY the same complete member set as member_structure_ids. Do not list configurations of constituent subsets. Use [] for a new combination or a non-lens explanation with no exact program candidate.")
    status: Literal["supported", "possible", "disfavored", "unresolved"]
    supporting_evidence: list[CitedEvidence] = Field(max_length=12)
    counter_evidence: list[CitedEvidence] = Field(max_length=12)
    expected_but_unmeasured: list[str] = Field(max_length=12)


class StructureReview(StrictModel):
    structure_id: str
    interpretation: Literal["lens_compatible", "foreground_compatible", "ambiguous", "artifact", "unresolved"]
    evidence: list[CitedEvidence] = Field(min_length=1, max_length=4)


class SupplementRequest(StrictModel):
    tool: Literal["structure_relation", "configuration_detail", "colour_relation", "union_measurement"]
    structure_ids: list[str] = Field(default_factory=list, max_length=8)
    configuration_id: str | None = None
    question: str = Field(min_length=1, max_length=400)


class HypothesisDossier(StrictModel):
    structure_reviews: list[StructureReview] = Field(max_length=150)
    hypotheses: list[PhysicalHypothesis] = Field(min_length=2, max_length=6)
    missing_information: list[str] = Field(max_length=12)
    requested_checks: list[SupplementRequest] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def families(self):
        if {h.family for h in self.hypotheses} != {"lens", "non_lens"} or len({h.id for h in self.hypotheses}) != len(self.hypotheses):
            raise ValueError("Unique hypotheses from both families required")
        return self


class LLMVote(StrictModel):
    vote_category: Literal["A", "B", "C", "X", "insufficient_data"]
    rationale: str = Field(min_length=1, max_length=5000)
    supporting_evidence: list[CitedEvidence] = Field(max_length=16)
    limitations: list[str] = Field(min_length=1, max_length=12)
    competing_explanations: list[str] = Field(min_length=1, max_length=12)
    preferred_hypothesis_ids: list[str] = Field(max_length=6)
    policy_rule_ids: list[str] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def cited_vote(self):
        if self.vote_category != "insufficient_data" and (not self.supporting_evidence or not self.preferred_hypothesis_ids):
            raise ValueError("Categorical vote requires evidence and a hypothesis")
        return self


class DialogueAnswer(StrictModel):
    answer: str = Field(min_length=1, max_length=6000)
    evidence: list[CitedEvidence] = Field(max_length=12)
    highlight_structure_ids: list[str] = Field(default_factory=list, max_length=8)
    requested_checks: list[SupplementRequest] = Field(default_factory=list, max_length=4)


def output_schema(kind, references):
    schema = kind.model_json_schema()
    cited = schema["$defs"]["CitedMeasurement"]["properties"]
    cited.pop("observed_value", None)
    # The observation already contains all keys/values. Repeating thousands of
    # leaf paths as a JSON-schema enum dominated the real request token count.
    # Keep exactly the same server-side pointer/value verification, without
    # sending a redundant path catalogue on every stage.
    cited["observation_ref"]["description"] = (
        "Exact JSON Pointer rooted in observation, e.g. /structures/<real-id>/integrated_snr. "
        "Only a present non-null measurement is permitted; every pointer is verified by the program. "
        "Do not output observed_value; the program materializes it from the immutable observation."
    )
    return schema
