"""Traceable human candidate-identity review and shadow configuration audit.

Human review may validate fragment/image bookkeeping.  It never edits pixels,
supplies a lens label, or changes the active A/B/C decision.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np


SCHEMA = "human_candidate_identity_review_v1"
IDENTITIES = {
    "same_arc_fragment",
    "independent_image",
    "unrelated_or_contaminant",
    "uncertain",
}
REVIEW_STATUSES = {"draft", "accepted"}


def _array_hash(array, dtype) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=dtype).tobytes()
    ).hexdigest()


def _observation_hash(document) -> str:
    payload = document.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _candidate_inventory(document, arrays) -> list[dict]:
    from .global_configuration import _candidate_mask

    ids = {item.id for item in document.model_candidates}
    ids.update(item.candidate_id for item in document.candidate_structure_audits)
    if document.candidate_handoff_review is not None:
        ids.update(item.candidate_id for item in document.candidate_handoff_review.entries)
    for structure in document.structures:
        ids.update(structure.source_candidate_ids)
    structures = {
        candidate_id: structure.id
        for structure in document.structures
        for candidate_id in structure.source_candidate_ids
    }
    detector = document.supplementary_diagnostics.get("detector_crosscheck", {})
    detector_by_id = {
        item.get("candidate_id"): item
        for item in detector.get("candidate_records", [])
    }
    result = []
    for candidate_id in sorted(ids):
        mask, key = _candidate_mask(document, arrays, candidate_id)
        if mask is None:
            continue
        crosscheck = detector_by_id.get(candidate_id, {})
        result.append({
            "candidate_id": candidate_id,
            "structure_id": structures.get(candidate_id),
            "mask_key": key,
            "mask_sha256": _array_hash(mask, np.uint8),
            "pixel_count": int(mask.sum()),
            "photutils_overlap_count": crosscheck.get(
                "overlapping_photutils_segment_count"
            ),
            "photutils_shared_best_count": crosscheck.get(
                "candidate_count_sharing_best_photutils_segment"
            ),
        })
    return result


def build_identity_review(
    document,
    arrays,
    assignments: dict[str, dict],
    *,
    status: str,
    sample_note: str = "",
    reviewer: str = "human",
) -> dict:
    """Build and validate a complete, hash-bound identity review payload."""
    if status not in REVIEW_STATUSES:
        raise ValueError(f"Unsupported identity review status: {status}")
    inventory = _candidate_inventory(document, arrays)
    rows = []
    for item in inventory:
        assigned = assignments.get(item["candidate_id"], {})
        identity = str(assigned.get("identity", "uncertain"))
        group_id = str(assigned.get("physical_group_id") or "").strip()
        source_family_id = str(assigned.get("source_family_id") or "").strip()
        note = str(assigned.get("note") or "").strip()
        if identity not in IDENTITIES:
            raise ValueError(
                f"Unsupported identity for {item['candidate_id']}: {identity}"
            )
        if identity == "independent_image" and not group_id:
            group_id = f"IMG_{item['candidate_id']}"
        if identity in {"unrelated_or_contaminant", "uncertain"}:
            group_id = ""
            source_family_id = ""
        rows.append({
            **item,
            "identity": identity,
            "physical_group_id": group_id,
            "source_family_id": source_family_id,
            "note": note,
        })
    if status == "accepted":
        fragment_groups: dict[str, list[str]] = {}
        independent_groups: dict[str, list[str]] = {}
        for row in rows:
            if row["identity"] == "same_arc_fragment":
                if not row["physical_group_id"]:
                    raise ValueError(
                        f"Fragment {row['candidate_id']} requires a physical group ID"
                    )
                fragment_groups.setdefault(row["physical_group_id"], []).append(
                    row["candidate_id"]
                )
            elif row["identity"] == "independent_image":
                independent_groups.setdefault(row["physical_group_id"], []).append(
                    row["candidate_id"]
                )
        singletons = {
            key: value for key, value in fragment_groups.items() if len(value) < 2
        }
        if singletons:
            raise ValueError(
                "A same-arc fragment group must contain at least two candidates: "
                + ", ".join(sorted(singletons))
            )
        duplicates = {
            key: value for key, value in independent_groups.items() if len(value) != 1
        }
        if duplicates:
            raise ValueError(
                "Independent images must have distinct physical group IDs: "
                + ", ".join(sorted(duplicates))
            )
        mixed = set(fragment_groups).intersection(independent_groups)
        if mixed:
            raise ValueError(
                "A physical group cannot mix fragment and independent-image roles: "
                + ", ".join(sorted(mixed))
            )
        group_source_families: dict[str, set[str]] = {}
        for row in rows:
            if not row["physical_group_id"]:
                continue
            group_source_families.setdefault(
                row["physical_group_id"], set()
            ).add(row["source_family_id"])
        inconsistent = {
            key: values
            for key, values in group_source_families.items()
            if len(values) > 1
        }
        if inconsistent:
            raise ValueError(
                "Candidates in one physical image must share one source family ID: "
                + ", ".join(sorted(inconsistent))
            )
    residual = np.asarray(arrays["residual"], dtype=float)
    rms = np.asarray(arrays["rms"], dtype=float)
    return {
        "schema": SCHEMA,
        "status": status,
        "purpose": "physical_identity_shadow_audit_only",
        "object_id": document.object_id,
        "observation_sha256": _observation_hash(document),
        "residual_sha256": _array_hash(residual, np.float64),
        "rms_sha256": _array_hash(rms, np.float64),
        "reviewer": reviewer,
        "sample_note": sample_note.strip(),
        "candidate_records": rows,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "used_for_grading": False,
        "grading_effect": "none",
    }


def validate_identity_review(document, arrays, review: dict) -> dict:
    """Reject stale or incomplete reviews before they enter the shadow audit."""
    if review.get("schema") != SCHEMA:
        raise ValueError("Unsupported human identity review schema")
    if review.get("object_id") != document.object_id:
        raise ValueError("Human identity review object mismatch")
    if review.get("observation_sha256") != _observation_hash(document):
        raise ValueError("Human identity review observation hash mismatch")
    if review.get("residual_sha256") != _array_hash(arrays["residual"], np.float64):
        raise ValueError("Human identity review residual hash mismatch")
    if review.get("rms_sha256") != _array_hash(arrays["rms"], np.float64):
        raise ValueError("Human identity review RMS hash mismatch")
    rebuilt = build_identity_review(
        document,
        arrays,
        {
            item["candidate_id"]: {
                "identity": item.get("identity"),
                "physical_group_id": item.get("physical_group_id"),
                "source_family_id": item.get("source_family_id"),
                "note": item.get("note"),
            }
            for item in review.get("candidate_records", [])
        },
        status=str(review.get("status")),
        sample_note=str(review.get("sample_note", "")),
        reviewer=str(review.get("reviewer", "human")),
    )
    original = {item["candidate_id"]: item for item in review.get("candidate_records", [])}
    if len(original) != len(review.get("candidate_records", [])):
        raise ValueError("Human identity review contains duplicate candidate IDs")
    if set(original) != {item["candidate_id"] for item in rebuilt["candidate_records"]}:
        raise ValueError("Human identity review candidate inventory mismatch")
    for item in rebuilt["candidate_records"]:
        prior = original[item["candidate_id"]]
        if prior.get("mask_sha256") != item["mask_sha256"]:
            raise ValueError(
                f"Human identity review mask hash mismatch: {item['candidate_id']}"
            )
    # Return normalized optional identity fields, preserving original provenance.
    # Missing/null source IDs must remain unknown, never a literal "None" family.
    return {**review, "candidate_records": rebuilt["candidate_records"]}


def save_identity_review(path: str | Path, review: dict) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=target.parent, suffix=".json"
    ) as stream:
        json.dump(review, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(target)
    return target


def load_identity_review(path: str | Path, document, arrays) -> dict:
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_identity_review(document, arrays, review)


def _angle_distance(first: float, second: float) -> float:
    return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)


def _measure_review_group(
    document,
    arrays: dict,
    candidate_ids: list[str],
) -> dict | None:
    """Measure a reviewed image directly from its exact candidate-mask union."""
    from .global_configuration import _candidate_mask, _union

    masks = []
    for candidate_id in candidate_ids:
        mask, _ = _candidate_mask(document, arrays, candidate_id)
        if mask is not None and mask.any():
            masks.append(mask)
    if not masks:
        return None
    mask = _union(masks, tuple(document.image_shape))
    yy, xx = np.where(mask)
    center_x, center_y = map(float, document.nucleus_xy)
    centroid_x, centroid_y = float(xx.mean()), float(yy.mean())
    dx, dy = xx - center_x, yy - center_y
    radius_px = float(np.median(np.hypot(dx, dy)))
    position_angle_deg = float(
        np.degrees(np.arctan2(-(centroid_x - center_x), -(centroid_y - center_y)))
        % 360.0
    )
    misalignment = None
    if len(xx) >= 2:
        covariance = np.cov(
            np.column_stack((xx, yy)), rowvar=False, bias=True
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        radial = np.array([centroid_x - center_x, centroid_y - center_y])
        if eigenvalues[-1] > 0 and np.linalg.norm(radial) > 0:
            tangent = np.array([-radial[1], radial[0]]) / np.linalg.norm(radial)
            misalignment = float(np.degrees(np.arccos(np.clip(
                abs(eigenvectors[:, -1] @ tangent), 0.0, 1.0
            ))))
    return {
        "radius_px": radius_px,
        "position_angle_deg": position_angle_deg,
        "tangential_misalignment_deg": misalignment,
        "pixel_count": int(mask.sum()),
        "measurement_basis": "exact_human_reviewed_candidate_mask_union",
        "measurement_limitations": [
            "global_pca_axis_can_be_misleading_for_curved_or_disconnected_arcs",
            "global_pca_misalignment_is_not_a_local_tangential_test",
        ],
    }


def augment_global_configuration(document, arrays, audit: dict, review: dict) -> dict:
    """Attach reviewed physical groups and hypotheses without changing grading."""
    review = validate_identity_review(document, arrays, review)
    result = json.loads(json.dumps(audit))
    if review["status"] != "accepted":
        result["human_identity_review"] = {
            "status": "draft_not_applied",
            "used_for_grading": False,
            "grading_effect": "none",
        }
        return result

    shape = tuple(document.image_shape)
    residual = np.asarray(arrays["residual"], dtype=float)
    rms = np.asarray(arrays["rms"], dtype=float)
    valid = np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    snr = np.zeros(shape, dtype=float)
    snr[valid] = np.maximum(residual[valid] / rms[valid], 0.0)
    structures = {
        candidate_id: structure
        for structure in document.structures
        for candidate_id in structure.source_candidate_ids
    }
    from .global_configuration import _candidate_mask, _coverage, _union

    significant_masks = {}
    for row in review["candidate_records"]:
        mask, _ = _candidate_mask(document, arrays, row["candidate_id"])
        if mask is not None:
            significant_masks[row["candidate_id"]] = mask & valid & (snr >= 2.0)

    grouped: dict[str, list[dict]] = {}
    unrelated_ids = []
    uncertain_ids = []
    for row in review["candidate_records"]:
        identity = row["identity"]
        if identity in {"same_arc_fragment", "independent_image"}:
            grouped.setdefault(row["physical_group_id"], []).append(row)
        elif identity == "unrelated_or_contaminant":
            unrelated_ids.append(row["candidate_id"])
        else:
            uncertain_ids.append(row["candidate_id"])

    validated_groups = []
    invalid_group_ids = []
    for group_id, rows in sorted(grouped.items()):
        candidate_ids = sorted(row["candidate_id"] for row in rows)
        measurement = _measure_review_group(document, arrays, candidate_ids)
        if measurement is None:
            invalid_group_ids.append(group_id)
            continue
        members = {
            item.id: item
            for row in rows
            for item in [structures.get(row["candidate_id"])]
            if item is not None
        }
        source_family_ids = {
            str(row.get("source_family_id") or "").strip()
            for row in rows
        }
        source_family_id = next(iter(source_family_ids)) if source_family_ids else ""
        validated_groups.append({
            "id": group_id,
            "status": "human_identity_validated_for_shadow_audit",
            "grouping_basis": (
                "human_confirmed_same_arc_fragments"
                if rows[0]["identity"] == "same_arc_fragment"
                else "human_confirmed_independent_image"
            ),
            "candidate_ids": candidate_ids,
            "structure_ids": sorted(members),
            "fragment_count": len(rows),
            "source_family_id": source_family_id or None,
            **measurement,
            "used_for_grading": False,
        })

    relevant_ids = sorted(
        {key for key, mask in significant_masks.items() if mask.any()} - set(unrelated_ids)
    )
    relevant_total = _union(
        [significant_masks[item] for item in relevant_ids], shape
    )
    hypotheses = []

    def add_hypothesis(subtype: str, groups: list[dict]) -> None:
        candidate_ids = sorted({
            candidate_id
            for group in groups
            for candidate_id in group["candidate_ids"]
        })
        covered = _union(
            [significant_masks[item] for item in candidate_ids if item in significant_masks],
            shape,
        )
        unexplained = sorted(set(relevant_ids) - set(candidate_ids))
        hypotheses.append({
            "id": f"HRH{len(hypotheses) + 1:03d}",
            "hypothesis_family": "human_reviewed_lens_configuration_shadow",
            "configuration_subtype": subtype,
            "physical_group_ids": [item["id"] for item in groups],
            "source_family_ids": sorted({
                item["source_family_id"]
                for item in groups
                if item.get("source_family_id")
            }),
            "source_family_status": (
                "human_confirmed_possible_common_source"
                if all(item.get("source_family_id") for item in groups)
                else "unknown"
            ),
            "candidate_ids": candidate_ids,
            "image_count": len(groups),
            "signal_coverage": _coverage(covered, relevant_total, snr),
            "unexplained_relevant_candidate_ids": unexplained,
            "pairwise_polar_separations_deg": [
                _angle_distance(first["position_angle_deg"], second["position_angle_deg"])
                for first, second in combinations(groups, 2)
            ],
            "used_for_grading": False,
            "limitations": [
                "human_identity_is_not_a_lens_label",
                "no_lens_equation_fitted",
                *(["double_system_underconstrained_by_positions"] if len(groups) == 2 else []),
            ],
        })

    source_families: dict[str, list[dict]] = {}
    unknown_source_groups = []
    for group in validated_groups:
        family_id = group.get("source_family_id")
        if family_id:
            source_families.setdefault(family_id, []).append(group)
        else:
            unknown_source_groups.append(group)

    def add_family_hypotheses(groups: list[dict]) -> None:
        for first, second in combinations(groups, 2):
            separation = _angle_distance(
                first["position_angle_deg"], second["position_angle_deg"]
            )
            subtype = (
                "fold_like_pair" if separation <= 75.0
                else "opposed_pair" if separation >= 120.0
                else "generic_double_pair"
            )
            add_hypothesis(subtype, [first, second])
        if len(groups) >= 3:
            add_hypothesis("multi_image_or_partial_ring", groups)
        elif len(groups) == 1:
            add_hypothesis("single_arc_or_partial_ring", groups)

    for family_groups in source_families.values():
        add_family_hypotheses(family_groups)
    for group in unknown_source_groups:
        add_family_hypotheses([group])

    ranked = sorted(
        hypotheses,
        key=lambda item: (
            -1.0 if item["signal_coverage"]["positive_snr_weight_fraction"] is None
            else item["signal_coverage"]["positive_snr_weight_fraction"],
            -len(item["unexplained_relevant_candidate_ids"]),
            item["id"],
        ),
        reverse=True,
    )
    confirmed_multi_image_hypotheses = [
        item
        for item in ranked
        if item["source_family_status"]
        == "human_confirmed_possible_common_source"
        and item["image_count"] >= 2
    ]
    best_confirmed_multi = (
        confirmed_multi_image_hypotheses[0]
        if confirmed_multi_image_hypotheses
        else None
    )
    if not validated_groups:
        evidence_state = "no_validated_physical_image"
        evidence_reasons = ["no_human_validated_physical_image"]
    elif best_confirmed_multi is None:
        evidence_state = (
            "single_observed_image_only"
            if len(validated_groups) == 1
            else "multiple_images_source_relation_unknown"
        )
        evidence_reasons = [
            "no_confirmed_multi_image_source_family",
            *(
                ["single_image_requires_ring_or_lens_model_evidence"]
                if len(validated_groups) == 1
                else ["source_family_relationship_not_confirmed"]
            ),
        ]
    elif best_confirmed_multi["unexplained_relevant_candidate_ids"]:
        evidence_state = "common_source_subset_with_unexplained_images"
        evidence_reasons = [
            "confirmed_common_source_subset_present",
            "relevant_observed_images_remain_outside_source_family",
        ]
    else:
        evidence_state = "complete_common_source_multi_image_candidate"
        evidence_reasons = [
            "confirmed_common_source_multi_image_family",
            "no_relevant_observed_image_left_unexplained",
        ]
    review_sha256 = hashlib.sha256(
        json.dumps(review, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    result["human_identity_review"] = {
        "schema": review["schema"],
        "status": "accepted_and_applied_to_shadow_audit",
        "review_updated_utc": review["updated_utc"],
        "review_observation_sha256": review["observation_sha256"],
        "review_sha256": review_sha256,
        "used_for_grading": False,
        "grading_effect": "none",
    }
    result["human_reviewed_input_sha256"] = hashlib.sha256(
        f"{result.get('input_sha256', '')}:{review_sha256}".encode()
    ).hexdigest()
    result["validated_physical_groups"] = validated_groups
    result["validated_source_families"] = [
        {
            "id": family_id,
            "physical_group_ids": [group["id"] for group in family_groups],
            "candidate_ids": sorted({
                candidate_id
                for group in family_groups
                for candidate_id in group["candidate_ids"]
            }),
            "image_count": len(family_groups),
            "status": "human_confirmed_possible_common_source",
            "used_for_grading": False,
        }
        for family_id, family_groups in sorted(source_families.items())
    ]
    result["physical_group_validation_status"] = (
        "human_identity_review_applied_shadow_only"
    )
    result["human_reviewed_lens_hypotheses"] = hypotheses
    result["human_reviewed_hypothesis_comparison"] = {
        "highest_coverage_hypothesis_id": ranked[0]["id"] if ranked else None,
        "unrelated_candidate_ids": sorted(unrelated_ids),
        "uncertain_candidate_ids": sorted(uncertain_ids),
        "groups_missing_formal_structure_measurements": [],
        "groups_missing_pixel_measurements": sorted(invalid_group_ids),
        "physical_groups_with_unknown_source_family": sorted(
            group["id"] for group in unknown_source_groups
        ),
        "comparison_is_not_model_selection": True,
        "used_for_grading": False,
    }
    result["human_reviewed_configuration_interpretation"] = {
        "purpose": "llm_ready_shadow_evidence",
        "configuration_evidence_state": evidence_state,
        "physical_image_count": len(validated_groups),
        "confirmed_source_family_count": len(source_families),
        "confirmed_multi_image_source_family_count": sum(
            len(groups) >= 2 for groups in source_families.values()
        ),
        "best_confirmed_multi_image_hypothesis_id": (
            best_confirmed_multi["id"] if best_confirmed_multi else None
        ),
        "best_confirmed_multi_image_weight_coverage": (
            best_confirmed_multi["signal_coverage"][
                "positive_snr_weight_fraction"
            ]
            if best_confirmed_multi
            else None
        ),
        "unexplained_relevant_candidate_ids": (
            best_confirmed_multi["unexplained_relevant_candidate_ids"]
            if best_confirmed_multi
            else sorted(relevant_ids)
        ),
        "evidence_reasons": evidence_reasons,
        # Compatibility key: identity bookkeeping cannot establish or reject A.
        "a_level_support_not_established": None,
        "grade_eligibility_assessed": False,
        "coverage_denominator": "union_of_non_unrelated_candidate_pixels_with_snr_ge_2",
        "unexplained_count_is_not_a_grade_veto": True,
        "limitations": [
            "identity_and_source_family_review_is_not_a_lens_label",
            "single_complete_ring_is_not_established_by_this_interface",
            "no_lens_equation_fitted",
            "single_clear_arc_or_ring_can_still_support_A_via_other_evidence",
            "unexplained_candidates_may_be_other_sources_or_contamination",
        ],
        "used_for_grading": False,
        "grading_effect": "none",
    }
    result["limitations"] = [
        *result.get("limitations", []),
        "Human identity review validates bookkeeping only, not lensing.",
        "Human-reviewed hypotheses remain excluded from grading.",
    ]
    return result
