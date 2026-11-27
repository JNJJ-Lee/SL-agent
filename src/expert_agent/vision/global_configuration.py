"""Measurement-only audit of scene-wide configuration hypotheses.

This module deliberately stops before classification.  It preserves the
distinction between detector islands, possible fragments of one image,
candidate physical images, and unvalidated scene hypotheses.  Coverage is
measured from exact candidate pixels; no route is filled and no lens model is
fit.
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from math import isfinite

import numpy as np
from scipy.ndimage import label


SIGNIFICANT_SNR = 2.0
TANGENTIAL_AUDIT_DEG = 35.0
RADIUS_SPREAD_AUDIT_CV = 0.35
MODEL_SURVIVAL_CAUTION = 0.5


def _angle_distance(first: float, second: float) -> float:
    return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)


def _safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _candidate_mask(document, arrays, candidate_id: str):
    key = f"model_candidate_mask_{candidate_id}"
    review = document.candidate_handoff_review
    if review is not None:
        entry = next(
            (item for item in review.entries if item.candidate_id == candidate_id),
            None,
        )
        if entry is not None:
            key = entry.mask_key
    if key not in arrays:
        return None, key
    mask = np.asarray(arrays[key], dtype=bool)
    if mask.shape != tuple(document.image_shape):
        return None, key
    return mask, key


def _mask_measurement(mask, residual, rms) -> dict:
    valid = mask & np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    snr = np.zeros(mask.shape, dtype=float)
    snr[valid] = residual[valid] / rms[valid]
    significant = valid & (snr >= SIGNIFICANT_SNR)
    labels, count = label(valid)
    component_sizes = np.bincount(labels.ravel())[1:] if count else np.asarray([])
    return {
        "valid_mask": valid,
        "significant_mask": significant,
        "pixel_count": int(valid.sum()),
        "significant_pixel_count": int(significant.sum()),
        "positive_snr_weight": float(np.sum(snr[significant])),
        "connected_component_count": int(count),
        "largest_component_fraction": (
            float(component_sizes.max() / valid.sum())
            if component_sizes.size and valid.any()
            else None
        ),
        "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
    }


def _union(masks, shape):
    result = np.zeros(shape, dtype=bool)
    for mask in masks:
        result |= mask
    return result


def _coverage(mask, total_mask, snr) -> dict:
    selected = mask & total_mask
    denominator_pixels = int(total_mask.sum())
    denominator_weight = float(np.sum(snr[total_mask]))
    numerator_pixels = int(selected.sum())
    numerator_weight = float(np.sum(snr[selected]))
    return {
        "significant_pixel_fraction": (
            numerator_pixels / denominator_pixels if denominator_pixels else None
        ),
        "positive_snr_weight_fraction": (
            numerator_weight / denominator_weight if denominator_weight > 0 else None
        ),
        "significant_pixel_count": numerator_pixels,
        "positive_snr_weight": numerator_weight,
    }


def _geometry(units: list[dict]) -> dict:
    angles = [item["position_angle_deg"] for item in units]
    radii = np.asarray([item["radius_px"] for item in units], dtype=float)
    misalignments = [
        item["tangential_misalignment_deg"]
        for item in units
        if item["tangential_misalignment_deg"] is not None
    ]
    gaps = []
    if len(angles) >= 2:
        ordered = sorted(float(value) % 360.0 for value in angles)
        gaps = [b - a for a, b in zip(ordered, ordered[1:])]
        gaps.append(ordered[0] + 360.0 - ordered[-1])
    return {
        "image_count": len(units),
        "polar_angles_deg": angles,
        "cyclic_polar_gaps_deg": gaps,
        "pairwise_polar_separations_deg": [
            _angle_distance(a, b) for a, b in combinations(angles, 2)
        ],
        "radius_min_px": float(radii.min()) if radii.size else None,
        "radius_max_px": float(radii.max()) if radii.size else None,
        "radius_mean_px": float(radii.mean()) if radii.size else None,
        "radius_cv": (
            float(radii.std() / radii.mean())
            if radii.size >= 2 and radii.mean() > 0
            else None
        ),
        "tangential_misalignment_deg": misalignments,
        "mean_tangential_misalignment_deg": (
            float(np.mean(misalignments)) if misalignments else None
        ),
        "tangential_fraction_within_audit_angle": (
            float(np.mean(np.asarray(misalignments) <= TANGENTIAL_AUDIT_DEG))
            if misalignments
            else None
        ),
        "curvature_center_consistency": "not_measured",
    }


def measure_global_configuration(document, arrays, identity_review=None) -> dict:
    """Build traceable global hypotheses without changing any grade."""
    shape = tuple(document.image_shape)
    if "residual" not in arrays or "rms" not in arrays:
        return {
            "schema_version": "global_configuration_audit_v1",
            "status": "unavailable",
            "reason": "residual_or_rms_missing",
            "used_for_grading": False,
        }
    residual = np.asarray(arrays["residual"], dtype=float)
    rms = np.asarray(arrays["rms"], dtype=float)
    if residual.shape != shape or rms.shape != shape:
        return {
            "schema_version": "global_configuration_audit_v1",
            "status": "unavailable",
            "reason": "residual_or_rms_shape_mismatch",
            "used_for_grading": False,
        }
    snr = np.zeros(shape, dtype=float)
    valid = np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    snr[valid] = np.maximum(residual[valid] / rms[valid], 0.0)

    structures = {item.id: item for item in document.structures}
    audits = {item.candidate_id: item for item in document.candidate_structure_audits}
    model_candidates = {item.id: item for item in document.model_candidates}
    review_entries = {
        item.candidate_id: item
        for item in (
            document.candidate_handoff_review.entries
            if document.candidate_handoff_review is not None
            else []
        )
    }
    candidate_ids = set(model_candidates) | set(review_entries) | set(audits)
    for structure in structures.values():
        candidate_ids.update(structure.source_candidate_ids)

    mask_stats = {}
    significant_masks = {}
    candidate_records = []
    structure_by_candidate = {}
    for structure in structures.values():
        for candidate_id in structure.source_candidate_ids:
            structure_by_candidate[candidate_id] = structure

    chain_by_candidate = {}
    for chain in document.arc_chains:
        for candidate_id in chain.source_candidate_ids:
            chain_by_candidate[candidate_id] = chain.id

    for candidate_id in sorted(candidate_ids):
        mask, mask_key = _candidate_mask(document, arrays, candidate_id)
        stats = None if mask is None else _mask_measurement(mask, residual, rms)
        if stats is not None:
            mask_stats[candidate_id] = stats
            significant_masks[candidate_id] = stats["significant_mask"]
        audit = audits.get(candidate_id)
        candidate = model_candidates.get(candidate_id)
        structure = structure_by_candidate.get(candidate_id)
        entry = review_entries.get(candidate_id)
        roles = ["detected_structure"]
        if candidate_id in chain_by_candidate:
            roles.append("possible_same_arc_fragment")
        if structure is not None:
            roles.append("measured_structure")
        else:
            roles.append("non_promoted_candidate_signal")
        route_supported = bool(
            candidate is not None
            and (
                candidate.structural_support_level in {"sep_plus_geometry", "route_recovered"}
                or candidate.geometry_consistent_path_ids
            )
        )
        candidate_records.append({
            "candidate_id": candidate_id,
            "structure_id": None if structure is None else structure.id,
            "mask_key": mask_key,
            "mask_available": stats is not None,
            "mask_sha256": None if stats is None else stats["mask_sha256"],
            "roles": roles,
            "discovery_origin": None if candidate is None else candidate.origin,
            "structural_support_level": (
                None if candidate is None else candidate.structural_support_level
            ),
            "geometric_route_supported": route_supported,
            "path_ids": [] if candidate is None else sorted(candidate.path_ids),
            "handoff_class": None if audit is None else audit.handoff_class,
            "signal_reality_verdict": None if audit is None else audit.verdict,
            "candidate_audit_id": None if audit is None else audit.id,
            "candidate_caution_flags": [] if audit is None else list(audit.caution_flags),
            "cross_foreground_model_survival_fraction": (
                None if structure is None
                else structure.foreground_comparison_survival_fraction
            ),
            "near_core": None if structure is None else structure.near_core,
            "subtraction_core_overlap_fraction": (
                None if structure is None
                else structure.subtraction_core_overlap_fraction
            ),
            "input_radial_contrast_snr": (
                None if structure is None else structure.input_radial_contrast_snr
            ),
            "input_radial_positive_fraction": (
                None if structure is None else structure.input_radial_positive_fraction
            ),
            "input_observability_status": (
                "not_measured"
                if structure is None or structure.input_radial_contrast_snr is None
                else "positive_radial_contrast_measured"
                if structure.input_radial_contrast_snr > 0
                else "non_positive_radial_contrast_measured"
            ),
            "fragment_group_id": chain_by_candidate.get(candidate_id),
            "grading_anchor_status": "not_evaluated_measurement_only",
            "review_measurement_status": None if entry is None else entry.status,
            "signal_measurement": (
                None
                if stats is None
                else {key: value for key, value in stats.items() if not key.endswith("mask")}
            ),
        })

    # Collapse only explicitly measured arc-chain unions.  These remain
    # candidate physical images, never validated images.
    claimed_structures = set()
    physical_units = []
    for chain in sorted(document.arc_chains, key=lambda item: item.id):
        members = [
            structure_by_candidate[candidate_id]
            for candidate_id in chain.source_candidate_ids
            if candidate_id in structure_by_candidate
        ]
        if not members:
            continue
        claimed_structures.update(item.id for item in members)
        physical_units.append({
            "id": f"PHYS_{chain.id}",
            "status": "candidate_physical_group_unvalidated",
            "grouping_basis": "observed_arc_chain_pixel_union",
            "structure_ids": sorted(item.id for item in members),
            "candidate_ids": sorted(set(chain.source_candidate_ids)),
            "radius_px": float(chain.median_radius_px),
            "position_angle_deg": float(chain.position_angle_deg),
            "tangential_misalignment_deg": _safe_float(chain.tangential_misalignment_deg),
            "fragment_count": len(members),
        })
    for structure in sorted(structures.values(), key=lambda item: item.id):
        if structure.id in claimed_structures:
            continue
        physical_units.append({
            "id": f"PHYS_{structure.id}",
            "status": "candidate_independent_image_unvalidated",
            "grouping_basis": "single_measured_structure",
            "structure_ids": [structure.id],
            "candidate_ids": sorted(structure.source_candidate_ids),
            "radius_px": float(structure.median_radius_px),
            "position_angle_deg": float(structure.position_angle_deg),
            "tangential_misalignment_deg": _safe_float(
                structure.tangential_misalignment_deg
            ),
            "fragment_count": 1,
        })
    physical_units.sort(key=lambda item: item["id"])

    total_significant = _union(significant_masks.values(), shape)
    contaminated_ids = {
        item["candidate_id"] for item in candidate_records
        if item["handoff_class"] == "foreground_contaminated"
    }
    low_quality_ids = {
        item["candidate_id"] for item in candidate_records
        if not item["mask_available"]
        or item["review_measurement_status"] == "unmeasurable"
    }

    facts = []
    paths = {item.id: item for item in document.geometric_paths}

    def add_fact(kind, subject_ids, value, unit=None, method=None):
        fact_id = f"GCF{len(facts) + 1:04d}"
        facts.append({
            "id": fact_id,
            "kind": kind,
            "subject_ids": list(subject_ids),
            "value": value,
            "unit": unit,
            "method": method or "deterministic_global_configuration_audit_v1",
        })
        return fact_id

    hypotheses = []

    def add_hypothesis(kind: str, subtype: str, units: list[dict]):
        member_candidate_ids = sorted({
            candidate_id for unit in units for candidate_id in unit["candidate_ids"]
        })
        member_masks = [
            significant_masks[candidate_id]
            for candidate_id in member_candidate_ids
            if candidate_id in significant_masks
        ]
        covered = _union(member_masks, shape)
        coverage = _coverage(covered, total_significant, snr)
        geometry = _geometry(units)
        member_path_ids = sorted({
            path_id
            for candidate_id in member_candidate_ids
            for path_id in (
                model_candidates[candidate_id].path_ids
                if candidate_id in model_candidates
                else []
            )
            if path_id in paths
        })
        route_centers = [paths[path_id].center_xy for path_id in member_path_ids]
        center_offsets = [
            float(np.hypot(
                center[0] - document.nucleus_xy[0],
                center[1] - document.nucleus_xy[1],
            ))
            for center in route_centers
        ]
        geometry["foreground_center_xy"] = list(document.nucleus_xy)
        geometry["supporting_route_ids"] = member_path_ids
        geometry["supporting_route_centers_xy"] = [list(item) for item in route_centers]
        geometry["maximum_route_center_offset_px"] = (
            max(center_offsets) if center_offsets else None
        )
        geometry["center_perturbation_stability"] = "not_measured"
        support = [
            add_fact(
                "hypothesis_signal_coverage",
                member_candidate_ids,
                coverage["positive_snr_weight_fraction"],
                "fraction",
                "union_of_exact_candidate_pixels_at_snr_ge_2",
            )
        ]
        limitations = []
        if len(units) == 2:
            limitations.append("double_system_underconstrained_by_positions")
        if any(
            not next(
                (row["geometric_route_supported"] for row in candidate_records
                 if row["candidate_id"] == candidate_id),
                False,
            )
            for candidate_id in member_candidate_ids
        ):
            limitations.append("one_or_more_members_lack_geometric_route_support")
        radius_cv = geometry["radius_cv"]
        if radius_cv is not None:
            fact = add_fact(
                "group_radius_cv", member_candidate_ids, radius_cv, "fraction"
            )
            (limitations if radius_cv > RADIUS_SPREAD_AUDIT_CV else support).append(fact)
            if radius_cv > RADIUS_SPREAD_AUDIT_CV:
                limitations.append("large_radius_spread_observed")
        tangent_fraction = geometry["tangential_fraction_within_audit_angle"]
        if tangent_fraction is None:
            limitations.append("tangential_alignment_not_fully_measured")
        else:
            fact = add_fact(
                "group_tangential_fraction_within_35deg",
                member_candidate_ids,
                tangent_fraction,
                "fraction",
            )
            (support if tangent_fraction == 1.0 else limitations).append(fact)
            if tangent_fraction < 1.0:
                limitations.append("one_or_more_members_not_tangential_within_audit_angle")
        survival = [
            row["cross_foreground_model_survival_fraction"]
            for row in candidate_records
            if row["candidate_id"] in member_candidate_ids
            and row["cross_foreground_model_survival_fraction"] is not None
        ]
        if survival:
            minimum = float(min(survival))
            fact = add_fact(
                "minimum_cross_foreground_model_survival",
                member_candidate_ids,
                minimum,
                "fraction",
            )
            (limitations if minimum < MODEL_SURVIVAL_CAUTION else support).append(fact)
            if minimum < MODEL_SURVIVAL_CAUTION:
                limitations.append("foreground_model_sensitive_member")
        else:
            limitations.append("foreground_model_stability_not_measured")
        unexplained_ids = sorted(
            set(significant_masks) - set(member_candidate_ids) - contaminated_ids
        )
        if unexplained_ids:
            limitations.append("significant_candidate_signal_remains_unexplained")
        status = (
            "insufficient_measurements"
            if not member_masks
            else "mixed_measurements"
            if limitations
            else "descriptively_supported_measurements"
        )
        hypotheses.append({
            "id": f"H{len(hypotheses) + 1:03d}",
            "hypothesis_family": kind,
            "configuration_subtype": subtype,
            "physical_unit_ids": [item["id"] for item in units],
            "structure_ids": sorted({
                structure_id for item in units for structure_id in item["structure_ids"]
            }),
            "candidate_ids": member_candidate_ids,
            "status": status,
            "used_for_grading": False,
            "double_system_underconstrained": len(units) == 2,
            "geometry": geometry,
            "signal_coverage": coverage,
            "unexplained_significant_candidate_ids": unexplained_ids,
            "supporting_fact_ids": [item for item in support if item.startswith("GCF")],
            "limiting_fact_ids": [item for item in limitations if item.startswith("GCF")],
            "failure_or_limitation_reasons": [
                item for item in limitations if not item.startswith("GCF")
            ],
        })

    for first, second in combinations(physical_units, 2):
        separation = _angle_distance(
            first["position_angle_deg"], second["position_angle_deg"]
        )
        subtype = (
            "fold_like_pair" if separation <= 75.0
            else "opposed_pair" if separation >= 120.0
            else "generic_double_pair"
        )
        add_hypothesis("lens_configuration", subtype, [first, second])
    if len(physical_units) >= 3:
        add_hypothesis("lens_configuration", "multi_image_or_partial_ring", physical_units)
    if len(physical_units) == 1:
        add_hypothesis("lens_configuration", "single_arc_or_partial_ring", physical_units)

    alternatives = []
    connected_ids = sorted({
        candidate_id
        for candidate_id, structure in structure_by_candidate.items()
        if structure.connects_to_inner_region
        or (structure.inner_connection_fraction or 0.0) > 0.25
    })
    sensitive_ids = sorted({
        candidate_id
        for candidate_id, structure in structure_by_candidate.items()
        if (
            structure.foreground_comparison_survival_fraction is not None
            and structure.foreground_comparison_survival_fraction
            < MODEL_SURVIVAL_CAUTION
        )
        or (structure.subtraction_core_overlap_fraction or 0.0) > 0.5
    } | contaminated_ids)
    off_route_ids = sorted({
        row["candidate_id"] for row in candidate_records
        if not row["geometric_route_supported"] and row["mask_available"]
    })
    for index, (kind, ids, reason) in enumerate((
        ("intrinsic_or_tidal_connection_proxy", connected_ids,
         "residual_signal_connects_toward_inner_foreground_region"),
        ("foreground_subtraction_or_psf_proxy", sensitive_ids,
         "signal_is_core_overlapping_or_foreground_model_sensitive"),
        ("unassociated_projection_proxy", off_route_ids,
         "signal_lacks_independent_geometric_route_support"),
    ), 1):
        masks = [significant_masks[item] for item in ids if item in significant_masks]
        coverage = _coverage(_union(masks, shape), total_significant, snr)
        alternatives.append({
            "id": f"N{index:03d}",
            "hypothesis_family": "non_lens_proxy",
            "configuration_subtype": kind,
            "candidate_ids": ids,
            "trigger_reason": reason,
            "status": "proxy_present" if ids else "proxy_not_measured_as_present",
            "signal_coverage": coverage,
            "used_for_grading": False,
            "limitations": [
                "proxy_is_not_a_physical_diagnosis",
                "absence_of_proxy_does_not_exclude_this_explanation",
            ],
        })

    ranked_lens = sorted(
        hypotheses,
        key=lambda item: (
            -1.0 if item["signal_coverage"]["positive_snr_weight_fraction"] is None
            else item["signal_coverage"]["positive_snr_weight_fraction"],
            -len(item["failure_or_limitation_reasons"]),
            item["id"],
        ),
        reverse=True,
    )
    ranked_non_lens = sorted(
        alternatives,
        key=lambda item: (
            -1.0 if item["signal_coverage"]["positive_snr_weight_fraction"] is None
            else item["signal_coverage"]["positive_snr_weight_fraction"],
            item["id"],
        ),
        reverse=True,
    )
    input_payload = {
        "object_id": document.object_id,
        "nucleus_xy": document.nucleus_xy,
        "residual_sha256": hashlib.sha256(
            np.ascontiguousarray(residual, dtype=np.float64).tobytes()
        ).hexdigest(),
        "rms_sha256": hashlib.sha256(
            np.ascontiguousarray(rms, dtype=np.float64).tobytes()
        ).hexdigest(),
        "structures": [item.model_dump(mode="json") for item in structures.values()],
        "arc_chains": [item.model_dump(mode="json") for item in document.arc_chains],
        "candidate_records": candidate_records,
    }
    audit_hash = hashlib.sha256(
        json.dumps(input_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    unexplained_ids = sorted(set(significant_masks) - contaminated_ids)
    if ranked_lens:
        unexplained_ids = ranked_lens[0]["unexplained_significant_candidate_ids"]
    unexplained_masks = [
        significant_masks[item] for item in unexplained_ids
        if item in significant_masks
    ]
    low_quality_masks = [
        significant_masks[item] for item in low_quality_ids
        if item in significant_masks
    ]
    contaminated_masks = [
        significant_masks[item] for item in contaminated_ids
        if item in significant_masks
    ]
    result = {
        "schema_version": "global_configuration_audit_v1",
        "status": "measured" if candidate_records else "no_candidate_structures",
        "used_for_grading": False,
        "grading_effect": "none",
        "policy": "measurement_only_hypothesis_enumeration_v1",
        "input_sha256": audit_hash,
        "pixel_array_hashes": {
            "residual_sha256": input_payload["residual_sha256"],
            "rms_sha256": input_payload["rms_sha256"],
        },
        "definitions": {
            "significant_pixel": f"residual_over_rms >= {SIGNIFICANT_SNR:g}",
            "signal_weight": "sum_of_positive_residual_over_rms_on_significant_exact_candidate_pixels",
            "coverage_overlap_policy": "pixel_union_prevents_fragment_double_counting",
            "candidate_physical_group": "hypothesis_only_not_validated_image_identity",
        },
        "thresholds_for_descriptive_flags_only": {
            "significant_snr": SIGNIFICANT_SNR,
            "tangential_audit_deg": TANGENTIAL_AUDIT_DEG,
            "radius_spread_audit_cv": RADIUS_SPREAD_AUDIT_CV,
            "foreground_model_survival_caution": MODEL_SURVIVAL_CAUTION,
        },
        "candidate_structures": candidate_records,
        "possible_same_arc_fragment_groups": [
            {
                "id": chain.id,
                "candidate_ids": sorted(chain.source_candidate_ids),
                "structure_ids": sorted({
                    structure_by_candidate[item].id
                    for item in chain.source_candidate_ids
                    if item in structure_by_candidate
                }),
                "status": "possible_fragment_group_not_physical_image_validation",
            }
            for chain in sorted(document.arc_chains, key=lambda item: item.id)
        ],
        "candidate_physical_groups": physical_units,
        "validated_physical_groups": [],
        "physical_group_validation_status": "not_performed_measurement_only",
        "lens_hypotheses": hypotheses,
        "non_lens_proxy_hypotheses": alternatives,
        "hypothesis_comparison": {
            "highest_coverage_lens_hypothesis_id": (
                ranked_lens[0]["id"] if ranked_lens else None
            ),
            "highest_coverage_non_lens_proxy_id": (
                ranked_non_lens[0]["id"] if ranked_non_lens else None
            ),
            "comparison_is_not_model_selection": True,
            "decisive_evidence_missing": sorted({
                reason
                for item in hypotheses
                for reason in item["failure_or_limitation_reasons"]
            }),
        },
        "signal_accounting": {
            "all_candidate_significant_signal": _coverage(
                total_significant, total_significant, snr
            ),
            "unexplained_significant_candidate_ids_under_highest_coverage_lens_hypothesis": unexplained_ids,
            "unexplained_significant_signal": _coverage(
                _union(unexplained_masks, shape), total_significant, snr
            ),
            "low_quality_or_unmeasurable_candidate_ids": sorted(low_quality_ids),
            "low_quality_or_unmeasurable_signal": _coverage(
                _union(low_quality_masks, shape), total_significant, snr
            ),
            "foreground_contaminated_candidate_ids": sorted(contaminated_ids),
            "foreground_contaminated_signal": _coverage(
                _union(contaminated_masks, shape), total_significant, snr
            ),
        },
        "facts": facts,
        "limitations": [
            "No source-plane or image-plane lens equation was fitted.",
            "No candidate physical group is validated by this audit.",
            "Non-lens entries are residual-image proxies, not diagnoses.",
            "Coverage describes detected candidate pixels and cannot prove completeness.",
            "The audit is excluded from grading in this version.",
        ],
    }
    if identity_review is not None:
        from .human_identity import augment_global_configuration

        result = augment_global_configuration(
            document, arrays, result, identity_review
        )
    return result
