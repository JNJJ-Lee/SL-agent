"""Offline, label-blind evidence contract. No model client or network calls.

The deliberately narrow v1 projection is NOT a full replacement for the
observation. Unexported diagnostics are recorded as gaps, never as negatives.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

from pydantic import BaseModel, ConfigDict, Field

from ..schemas.observation import ObservationDocument


EXPLANATIONS = (
    "strong_gravitational_lens", "intrinsic_galaxy_morphology",
    "merger_or_interaction", "foreground_subtraction_or_psf_artifact",
    "noise_bad_pixel_or_projected_source",
)
COLOUR_STATUSES = {
    "unknown", "unavailable", "consistent", "strongly_inconsistent", "inconclusive",
    "consistent_with_achromatic_scaling", "suggestive_consistent_with_achromatic_scaling",
    "suggestive_consistent", "suggestive_inconclusive", "suggestive_colour_conflict",
    "foreground_ambiguous", "supports_common_source",
}


def content_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _numeric(value):
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (float, int)):
        return math.isfinite(value)
    return isinstance(value, (list, tuple)) and all(_numeric(x) for x in value)


def build_offline_evidence(document: ObservationDocument, *, human_audit=None) -> dict:
    """Export measurements, not labels, old decisions, paths or human prose.

    Call on the *canonical reasoning observation*, after evidence preparation.
    A human audit must be freshly hash-validated by the caller. Only accepted,
    shadow-only audits can be included. Group/source names are anonymized.
    """
    facts = []
    links = []
    aliases = {}

    def emit(field, value, origin="automatic", correlation="shared_image_pixels"):
        fact_id = f"E{len(facts) + 1:05d}"
        facts.append({"id": fact_id, "field": field, "value": value,
                      "availability": "missing" if value is None or (
                          isinstance(value, str) and value in {"unknown", "unavailable"}
                      ) else "measured",
                      "origin": origin, "correlation_group": correlation})
        return fact_id

    def entity(section, index, model):
        alias = f"{section}.{index}"
        if getattr(model, "id", None):
            aliases[model.id] = alias
        # Only typed model fields; never recurse into unconstrained dictionaries.
        for key, value in model.model_dump(mode="json").items():
            if _numeric(value) and key not in {"id", "structure_id"}:
                emit(f"{alias}.{key}", value)
        return alias

    for name in ("data_quality", "foreground_galaxy", "scene_geometry",
                 "alternative_indicators", "foreground_model_comparison"):
        model = getattr(document, name)
        if model is not None:
            entity(name, 0, model)
        else:
            emit(name, None)
    for name in ("structures", "model_candidates", "ring_candidates", "geometric_paths"):
        collection = getattr(document, name)
        emit(f"{name}.count", len(collection))
        for index, model in enumerate(collection):
            entity(name, index, model)
    candidate_ids = {c for s in document.structures for c in s.source_candidate_ids}
    handoff = document.candidate_handoff_review
    if handoff is not None:
        candidate_ids.update(e.candidate_id for e in handoff.entries)
    for candidate_id in sorted(candidate_ids):
        if candidate_id not in aliases:
            aliases[candidate_id] = f"candidate_reference.{len(aliases)}"
    if handoff is not None:
        for index, entry in enumerate(handoff.entries):
            prefix = f"handoff.{index}"
            links.append({"handoff": prefix, "candidate": aliases[entry.candidate_id]})
            emit(f"{prefix}.measurement_available", entry.measurement is not None)
            emit(f"{prefix}.aperture_noise_diagonal", entry.aperture_noise_diagonal)
            emit(f"{prefix}.comparison_aperture_flux", entry.comparison_aperture_flux)
            emit(f"{prefix}.comparison_detection", entry.comparison_detection)
    for index, structure in enumerate(document.structures):
        links.append({"structure": f"structures.{index}", "candidates": [
            aliases[c] for c in structure.source_candidate_ids if c in aliases
        ]})
    for index, path in enumerate(document.geometric_paths):
        links.append({"proposal": f"geometric_paths.{index}", "linked_structures": [
            aliases[s] for s in path.linked_structure_ids if s in aliases
        ], "is_observed_ring": False})

    colour = document.supplementary_diagnostics.get("multiband", {})
    for index, pair in enumerate(colour.get("relationship_audit", {}).get("component_pairs", [])):
        prefix = f"colour_pairs.{index}"
        links.append({"colour_pair": prefix, "components": [
            aliases.get(pair.get(k)) for k in ("first", "second")
        ]})
        emit(f"{prefix}.status", pair.get("status") if pair.get("status") in COLOUR_STATUSES else None,
             correlation="shared_multiband_apertures")
        for key in ("reliable_common_band_count", "gray_offset_mag", "maximum_color_departure_mag",
                    "maximum_departure_sigma", "chi2", "degrees_of_freedom", "reduced_chi2",
                    "systematic_floor_mag", "overlap_fraction"):
            value = pair.get(key)
            if _numeric(value):
                emit(f"{prefix}.{key}", value, correlation="shared_multiband_apertures")

    human_links = []
    if human_audit is not None:
        provenance = human_audit.get("human_identity_review", {})
        if (provenance.get("status") != "accepted_and_applied_to_shadow_audit"
                or provenance.get("used_for_grading") is not False):
            raise ValueError("Only validated accepted shadow reviews may enter an offline packet")
        families = {}
        for index, group in enumerate(human_audit.get("validated_physical_groups", [])):
            family = group.get("source_family_id")
            if family:
                families.setdefault(family, f"source_family.{len(families)}")
            human_links.append({"group": f"human_group.{index}", "source_family": families.get(family),
                                "candidates": [aliases.get(c) for c in group["candidate_ids"]]})
            for key in ("radius_px", "position_angle_deg", "tangential_misalignment_deg", "pixel_count"):
                emit(f"human_group.{index}.{key}", group.get(key), origin="human_grouped_pixel_measurement")
        interpretation = human_audit.get("human_reviewed_configuration_interpretation", {})
        for key in ("physical_image_count", "confirmed_multi_image_source_family_count",
                    "best_confirmed_multi_image_weight_coverage"):
            emit(f"human_configuration.{key}", interpretation.get(key), origin="human_grouped_pixel_measurement")

    packet = {
        "schema": "lensagent_offline_evidence_v1",
        "mode": "human_assisted_shadow" if human_audit is not None else "automatic",
        "llm_enabled": False,
        "facts": facts, "relationships": links, "human_relationships": human_links,
        "required_alternatives": list(EXPLANATIONS),
        "constraints": [
            "missing_is_unknown_not_negative", "same_pixels_are_not_independent_votes",
            "proposal_geometry_is_not_observed_lensing", "human_grouping_is_not_lens_truth",
            "unexplained_count_or_signal_coverage_alone_cannot_decide_grade",
            "global_pca_axis_is_unreliable_for_curved_or_disconnected_arcs",
            "single_clear_arc_or_ring_is_not_excluded_by_no_multi_image_family",
        ],
        "export_gaps": [
            "image_views_not_attached", "full_colour_quality_controls_not_exported",
            "full_origin_diagnosis_not_exported", "lens_equation_not_fitted_by_this_exporter",
            "diagonal_aperture_noise_omits_pixel_covariance_and_foreground_fit_uncertainty",
            "free_text_and_previous_decisions_intentionally_omitted",
        ],
    }
    packet["content_sha256"] = content_hash(packet)
    return packet


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanation: str
    role: str
    evidence_ids: list[str] = Field(min_length=1)


class OfflineReviewResponse(BaseModel):
    """Future shadow output only; no automatic grading hook is installed."""
    model_config = ConfigDict(extra="forbid")
    packet_sha256: str
    claims: list[EvidenceClaim]
    unresolved_evidence_ids: list[str]
    abstain: bool


def validate_offline_response(packet: dict, payload: dict) -> OfflineReviewResponse:
    unhashed = deepcopy(packet)
    digest = unhashed.pop("content_sha256")
    if content_hash(unhashed) != digest:
        raise ValueError("Evidence packet hash mismatch")
    response = OfflineReviewResponse.model_validate(payload)
    if response.packet_sha256 != digest:
        raise ValueError("Response refers to a different packet")
    facts = {item["id"]: item for item in packet["facts"]}
    covered = set()
    for claim in response.claims:
        if claim.explanation not in EXPLANATIONS or claim.role not in {"supports", "contradicts", "unknown"}:
            raise ValueError("Unsupported explanation or evidence role")
        covered.add(claim.explanation)
        for ref in claim.evidence_ids:
            if ref not in facts:
                raise ValueError("Unknown evidence reference")
            if facts[ref]["availability"] == "missing" and claim.role != "unknown":
                raise ValueError("Missing measurement cannot support or contradict an explanation")
    if set(EXPLANATIONS) != covered:
        raise ValueError("Every competing explanation must be considered")
    if not set(response.unresolved_evidence_ids).issubset(facts):
        raise ValueError("Unknown unresolved evidence reference")
    return response
