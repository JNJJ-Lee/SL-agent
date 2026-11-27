"""Measurement-only polar ridge continuity for residual structures.

The exact saved candidate masks are sampled in polar angle around the selected
foreground centre.  No missing pixels are filled and no physical arc identity
is asserted.  The output is intended to test whether a visually arc-like mask
has a continuous, smoothly varying ridge that remains stable under the saved
comparison foreground model.
"""
from __future__ import annotations

import hashlib

import numpy as np


BIN_WIDTH_DEG = 5.0
MIN_RIDGE_BINS = 4


def _mask_for_candidate(document, arrays, candidate_id: str):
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
        return None
    mask = np.asarray(arrays[key], dtype=bool)
    return mask if mask.shape == tuple(document.image_shape) else None


def _circular_order(indices: list[int], total_bins: int) -> tuple[list[int], int]:
    ordered = sorted(set(indices))
    if len(ordered) <= 1:
        return ordered, len(ordered)
    gaps = [
        (ordered[(index + 1) % len(ordered)] - ordered[index]) % total_bins
        for index in range(len(ordered))
    ]
    largest_index = int(np.argmax(gaps))
    start = (largest_index + 1) % len(ordered)
    rotated = ordered[start:] + [item + total_bins for item in ordered[:start]]
    span_bins = rotated[-1] - rotated[0] + 1
    return rotated, span_bins


def _ridge_points(mask, residual, rms, center_xy, bin_width_deg=BIN_WIDTH_DEG):
    valid = mask & np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    yy, xx = np.where(valid)
    if yy.size == 0:
        return [], 0
    cx, cy = center_xy
    angles = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360.0
    radii = np.hypot(xx - cx, yy - cy)
    snr = residual[yy, xx] / rms[yy, xx]
    weights = np.maximum(snr, 0.0)
    total_bins = int(round(360.0 / bin_width_deg))
    indices = np.floor(angles / bin_width_deg).astype(int) % total_bins
    points = []
    for index in sorted(set(indices)):
        selected = indices == index
        positive = selected & (weights > 0)
        if int(positive.sum()) < 2 or float(weights[positive].sum()) <= 0:
            continue
        weight = weights[positive]
        points.append({
            "bin_index": int(index),
            "angle_deg": float(np.average(angles[positive], weights=weight)),
            "radius_px": float(np.average(radii[positive], weights=weight)),
            "x": float(np.average(xx[positive], weights=weight)),
            "y": float(np.average(yy[positive], weights=weight)),
            "positive_pixel_count": int(positive.sum()),
            "positive_snr_weight": float(weight.sum()),
        })
    return points, total_bins


def _tangent_misalignments(points, center_xy, total_bins):
    if len(points) < 3:
        return []
    by_bin = {item["bin_index"]: item for item in points}
    values = []
    for item in points:
        index = item["bin_index"]
        previous = next(
            (by_bin[(index - delta) % total_bins] for delta in (1, 2) if (index - delta) % total_bins in by_bin),
            None,
        )
        following = next(
            (by_bin[(index + delta) % total_bins] for delta in (1, 2) if (index + delta) % total_bins in by_bin),
            None,
        )
        if previous is None or following is None:
            continue
        tangent = np.asarray([
            following["x"] - previous["x"], following["y"] - previous["y"]
        ])
        radial = np.asarray([
            item["x"] - center_xy[0], item["y"] - center_xy[1]
        ])
        if np.linalg.norm(tangent) <= 0 or np.linalg.norm(radial) <= 0:
            continue
        cosine = float(np.clip(
            abs(np.dot(tangent, radial))
            / (np.linalg.norm(tangent) * np.linalg.norm(radial)),
            0.0,
            1.0,
        ))
        values.append(float(np.degrees(np.arcsin(cosine))))
    return values


def _comparison_drift(primary_points, comparison_points):
    primary = {item["bin_index"]: item for item in primary_points}
    comparison = {item["bin_index"]: item for item in comparison_points}
    shared = sorted(set(primary) & set(comparison))
    if not shared:
        return {
            "shared_bin_count": 0,
            "median_absolute_radial_drift_px": None,
            "maximum_absolute_radial_drift_px": None,
        }
    drift = np.asarray([
        abs(primary[index]["radius_px"] - comparison[index]["radius_px"])
        for index in shared
    ])
    return {
        "shared_bin_count": len(shared),
        "median_absolute_radial_drift_px": float(np.median(drift)),
        "maximum_absolute_radial_drift_px": float(np.max(drift)),
    }


def _measure(mask, residual, rms, center_xy, comparison_residual=None):
    points, total_bins = _ridge_points(mask, residual, rms, center_xy)
    if len(points) < MIN_RIDGE_BINS:
        return {
            "status": "unavailable",
            "reason": "fewer_than_four_positive_polar_ridge_bins",
            "measured_bin_count": len(points),
        }
    ordered_indices, span_bins = _circular_order(
        [item["bin_index"] for item in points], total_bins
    )
    radii = np.asarray([item["radius_px"] for item in points])
    radius_median = float(np.median(radii))
    radial_mad = float(np.median(np.abs(radii - radius_median)))
    tangent = _tangent_misalignments(points, center_xy, total_bins)
    unwrapped = []
    by_bin = {item["bin_index"]: item for item in points}
    for index in ordered_indices:
        unwrapped.append(by_bin[index % total_bins])
    radial_steps = np.asarray([
        abs(second["radius_px"] - first["radius_px"])
        for first, second in zip(unwrapped, unwrapped[1:])
        if (second["bin_index"] - first["bin_index"]) % total_bins == 1
    ])
    result = {
        "status": "measured",
        "bin_width_deg": BIN_WIDTH_DEG,
        "measured_bin_count": len(points),
        "occupied_angular_extent_deg": len(points) * BIN_WIDTH_DEG,
        "minimal_enclosing_span_deg": span_bins * BIN_WIDTH_DEG,
        "ridge_bin_continuity_fraction": len(points) / span_bins,
        "ridge_radius_median_px": radius_median,
        "ridge_radius_mad_px": radial_mad,
        "ridge_radius_fractional_mad": (
            radial_mad / radius_median if radius_median > 0 else None
        ),
        "adjacent_radial_step_median_px": (
            float(np.median(radial_steps)) if radial_steps.size else None
        ),
        "adjacent_radial_step_max_px": (
            float(np.max(radial_steps)) if radial_steps.size else None
        ),
        "local_tangent_sample_count": len(tangent),
        "median_foreground_center_tangential_misalignment_deg": (
            float(np.median(tangent)) if tangent else None
        ),
        "maximum_foreground_center_tangential_misalignment_deg": (
            float(np.max(tangent)) if tangent else None
        ),
        "ridge_points": points,
    }
    if comparison_residual is None:
        result["comparison_foreground_model"] = {
            "status": "unavailable",
            "reason": "comparison_residual_missing",
        }
    else:
        comparison_points, _ = _ridge_points(
            mask, comparison_residual, rms, center_xy
        )
        result["comparison_foreground_model"] = {
            "status": "measured" if comparison_points else "unavailable",
            **_comparison_drift(points, comparison_points),
        }
    return result


def measure_arc_ridge_consistency(document, arrays) -> dict:
    if "residual" not in arrays or "rms" not in arrays:
        return {
            "schema_version": "arc_ridge_consistency_v1",
            "status": "unavailable",
            "reason": "residual_or_rms_missing",
            "used_for_grading": False,
        }
    residual = np.asarray(arrays["residual"], dtype=float)
    rms = np.asarray(arrays["rms"], dtype=float)
    comparison = arrays.get("comparison_psf_mge_residual")
    if comparison is not None:
        comparison = np.asarray(comparison, dtype=float)
        if comparison.shape != residual.shape:
            comparison = None
    records = []

    def append_record(record_id, scope, structure_ids, candidate_ids):
        masks = [
            mask for candidate_id in candidate_ids
            if (mask := _mask_for_candidate(document, arrays, candidate_id)) is not None
        ]
        if not masks:
            records.append({
                "id": record_id,
                "measurement_scope": scope,
                "structure_ids": structure_ids,
                "candidate_ids": candidate_ids,
                "status": "unavailable",
                "reason": "candidate_masks_missing",
            })
            return
        mask = np.logical_or.reduce(masks)
        measurement = _measure(
            mask, residual, rms, document.nucleus_xy, comparison
        )
        records.append({
            "id": record_id,
            "measurement_scope": scope,
            "structure_ids": structure_ids,
            "candidate_ids": candidate_ids,
            "mask_pixel_count": int(mask.sum()),
            "mask_sha256": hashlib.sha256(
                mask.astype(np.uint8).tobytes()
            ).hexdigest(),
            **measurement,
        })

    claimed = set()
    structure_by_candidate = {
        candidate_id: structure
        for structure in document.structures
        for candidate_id in structure.source_candidate_ids
    }
    for chain in sorted(document.arc_chains, key=lambda item: item.id):
        structure_ids = sorted({
            structure_by_candidate[item].id
            for item in chain.source_candidate_ids
            if item in structure_by_candidate
        })
        claimed.update(structure_ids)
        append_record(
            f"RIDGE_{chain.id}", "possible_same_arc_fragment_union",
            structure_ids, sorted(chain.source_candidate_ids),
        )
    for structure in sorted(document.structures, key=lambda item: item.id):
        if structure.id in claimed:
            continue
        append_record(
            f"RIDGE_{structure.id}", "single_measured_structure",
            [structure.id], sorted(structure.source_candidate_ids),
        )
    measured = [item for item in records if item["status"] == "measured"]
    array_hashes = {
        "residual_sha256": hashlib.sha256(
            np.ascontiguousarray(residual, dtype=np.float64).tobytes()
        ).hexdigest(),
        "rms_sha256": hashlib.sha256(
            np.ascontiguousarray(rms, dtype=np.float64).tobytes()
        ).hexdigest(),
        "comparison_residual_sha256": (
            hashlib.sha256(
                np.ascontiguousarray(comparison, dtype=np.float64).tobytes()
            ).hexdigest()
            if comparison is not None
            else None
        ),
    }
    return {
        "schema_version": "arc_ridge_consistency_v1",
        "status": "measured" if measured else "unavailable",
        "used_for_grading": False,
        "grading_effect": "none",
        "policy": "exact_mask_polar_ridge_measurement_only_v1",
        "foreground_center_xy": list(document.nucleus_xy),
        "pixel_array_hashes": array_hashes,
        "measurement_constants": {
            "polar_bin_width_deg": BIN_WIDTH_DEG,
            "minimum_measured_ridge_bins": MIN_RIDGE_BINS,
            "positive_weight_definition": "maximum(residual_over_rms, 0)",
        },
        "records": records,
        "measured_record_count": len(measured),
        "limitations": [
            "The selected foreground-light centre is treated as fixed.",
            "Exact masks are measured without filling gaps or validating arc identity.",
            "Residual and comparison residual come from the same exposure.",
            "No lens equation or source-plane mapping is fitted.",
            "All measurements are excluded from grading in this version.",
        ],
    }
