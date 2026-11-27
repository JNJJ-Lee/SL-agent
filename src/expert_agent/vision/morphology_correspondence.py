"""Traceable image-profile comparisons for proposed multiple images.

This module measures, but does not classify, whether two detected structures
carry similar one-dimensional surface-brightness patterns.  Profiles are
sampled on the exact recorded masks.  Both forward and reversed order are
tested because lens images can have opposite parity.  No result from this
module is currently allowed to change an A/B/C vote.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np


PROFILE_BINS = 24
MAX_SHIFT_BINS = 2


def _mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, np.uint8).tobytes()).hexdigest()


def _structure_mask(document, structure, arrays) -> tuple[np.ndarray | None, list[str]]:
    """Rebuild one formal structure from its unchanged candidate masks."""
    candidate_ids = list(dict.fromkeys(structure.source_candidate_ids))
    if not candidate_ids and document.candidate_handoff_review is not None:
        candidate_ids = [
            item.candidate_id
            for item in document.candidate_handoff_review.entries
            if item.formal_structure_id == structure.id
        ]
    masks = []
    used = []
    entries = {
        item.candidate_id: item
        for item in (document.candidate_handoff_review.entries
                     if document.candidate_handoff_review is not None else [])
    }
    for candidate_id in candidate_ids:
        entry = entries.get(candidate_id)
        keys = [
            entry.mask_key if entry is not None else None,
            f"model_candidate_mask_{candidate_id}",
        ]
        key = next((value for value in keys if value and value in arrays), None)
        if key is None:
            continue
        mask = np.asarray(arrays[key], bool)
        if mask.shape != tuple(document.image_shape) or not mask.any():
            continue
        masks.append(mask)
        used.append(key)
    if not masks:
        return None, []
    return np.logical_or.reduce(masks), used


def _profile_coordinate(mask: np.ndarray, center_xy: tuple[float, float]):
    """Use foreground-centric angle for arcs and PCA for compact structures."""
    ys, xs = np.where(mask)
    cx, cy = center_xy
    angles = np.arctan2(ys - cy, xs - cx)
    mean_angle = np.angle(np.mean(np.exp(1j * angles)))
    unwrapped = np.angle(np.exp(1j * (angles - mean_angle)))
    angular_span = float(np.degrees(np.percentile(unwrapped, 95) - np.percentile(unwrapped, 5)))
    radii = np.hypot(xs - cx, ys - cy)
    if angular_span >= 12.0 and float(np.median(radii)) >= 2.0:
        coordinate = unwrapped
        method = "increasing_foreground_centric_polar_angle"
    else:
        points = np.column_stack([xs - xs.mean(), ys - ys.mean()])
        covariance = points.T @ points / max(len(points), 1)
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, int(np.argmax(values))]
        if axis[0] < 0 or (abs(axis[0]) < 1e-12 and axis[1] < 0):
            axis = -axis
        coordinate = points @ axis
        method = "deterministic_principal_axis"
    low, high = np.percentile(coordinate, [2, 98])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None, method, angular_span
    normalized = 2.0 * (coordinate - low) / (high - low) - 1.0
    return normalized, method, angular_span


def _sample_profile(
    data: np.ndarray,
    rms: np.ndarray,
    mask: np.ndarray,
    center_xy: tuple[float, float],
) -> dict:
    coordinate, method, angular_span = _profile_coordinate(mask, center_xy)
    if coordinate is None:
        return {"status": "unavailable", "reason": "degenerate_profile_coordinate"}
    values = np.asarray(data, float)[mask]
    errors = np.asarray(rms, float)[mask]
    finite = np.isfinite(values) & np.isfinite(errors) & (errors > 0)
    if finite.sum() < 8:
        return {"status": "unavailable", "reason": "fewer_than_8_finite_mask_pixels"}
    coordinate, values, errors = coordinate[finite], values[finite], errors[finite]
    edges = np.linspace(-1.0, 1.0, PROFILE_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    profile = np.full(PROFILE_BINS, np.nan)
    uncertainty = np.full(PROFILE_BINS, np.nan)
    counts = np.zeros(PROFILE_BINS, int)
    indices = np.clip(np.digitize(coordinate, edges) - 1, 0, PROFILE_BINS - 1)
    for index in range(PROFILE_BINS):
        use = indices == index
        counts[index] = int(use.sum())
        if not use.any():
            continue
        inverse_variance = 1.0 / errors[use] ** 2
        profile[index] = float(np.sum(values[use] * inverse_variance) / np.sum(inverse_variance))
        uncertainty[index] = float(np.sqrt(1.0 / np.sum(inverse_variance)))
    populated = np.isfinite(profile)
    if populated.sum() < 5:
        return {"status": "unavailable", "reason": "fewer_than_5_populated_profile_bins"}
    # Interpolation only standardizes sampling for comparison.  It never
    # modifies a structure mask or creates signal in an output image.
    sampled = np.interp(centers, centers[populated], profile[populated])
    sampled_error = np.interp(centers, centers[populated], uncertainty[populated])
    scatter = float(np.std(sampled))
    typical_error = float(np.median(sampled_error))
    contrast_snr = scatter / typical_error if typical_error > 0 else None
    return {
        "status": "measured_not_calibrated_for_grading",
        "coordinate_method": method,
        "angular_span_deg_from_mask": angular_span,
        "profile_bin_count": PROFILE_BINS,
        "populated_bin_count": int(populated.sum()),
        "mask_pixel_count": int(mask.sum()),
        "surface_brightness_profile": sampled.tolist(),
        "profile_uncertainty": sampled_error.tolist(),
        "native_bin_pixel_counts": counts.tolist(),
        "profile_contrast_snr": float(contrast_snr) if contrast_snr is not None else None,
    }


def _shifted_correlation(first: np.ndarray, second: np.ndarray) -> tuple[float | None, int | None]:
    best = None
    best_shift = None
    for shift in range(-MAX_SHIFT_BINS, MAX_SHIFT_BINS + 1):
        if shift < 0:
            left, right = first[-shift:], second[:shift]
        elif shift > 0:
            left, right = first[:-shift], second[shift:]
        else:
            left, right = first, second
        if left.size < 12 or np.std(left) <= 0 or np.std(right) <= 0:
            continue
        value = float(np.corrcoef(left, right)[0, 1])
        if np.isfinite(value) and (best is None or value > best):
            best, best_shift = value, shift
    return best, best_shift


def _compare_profiles(first: dict, second: dict) -> dict:
    if first.get("status") != "measured_not_calibrated_for_grading" or second.get("status") != "measured_not_calibrated_for_grading":
        return {"status": "unavailable", "reason": "one_or_both_profiles_unavailable"}
    a = np.asarray(first["surface_brightness_profile"], float)
    b = np.asarray(second["surface_brightness_profile"], float)
    forward, forward_shift = _shifted_correlation(a, b)
    reversed_value, reversed_shift = _shifted_correlation(a, b[::-1])
    if forward is None or reversed_value is None:
        return {"status": "unavailable", "reason": "profile_correlation_failed"}
    difference = float(reversed_value - forward)
    preference = "reversed_order" if difference > 0 else "same_order"
    if abs(difference) < 0.10:
        preference = "unresolved"
    return {
        "status": "measured_not_calibrated_for_grading",
        "same_order_max_correlation": forward,
        "same_order_best_shift_bins": forward_shift,
        "reversed_order_max_correlation": reversed_value,
        "reversed_order_best_shift_bins": reversed_shift,
        "reversed_minus_same_correlation": difference,
        "higher_correlation_orientation": preference,
        "shift_search_bins": [-MAX_SHIFT_BINS, MAX_SHIFT_BINS],
    }


def measure_morphology_correspondence(document, arrays) -> dict:
    """Measure all formal-structure pairs without assuming common-source identity."""
    result = {
        "policy": "native_mask_profile_correspondence_v1",
        "status": "unavailable",
        "used_for_grading": False,
        "profile_definition": (
            "Inverse-variance surface-brightness profile on each exact structure mask; "
            "sampled along increasing polar angle for arcs or a deterministic principal axis for compact structures."
        ),
        "limitations": [
            "Pairing does not establish that two structures are images of one source.",
            "Foreground subtraction, PSF convolution, source morphology and differential magnification remain coupled.",
            "A reversed-order preference is only a parity hint; it is not a lens confirmation.",
            "No threshold in this diagnostic is calibrated to Euclid Q1 grades.",
        ],
        "structures": {},
        "pairs": [],
    }
    if "residual" not in arrays or "rms" not in arrays or len(document.structures) < 2:
        result["reason"] = "requires_at_least_two_structures_with_residual_and_rms"
        return result
    residual = np.asarray(arrays["residual"], float)
    rms = np.asarray(arrays["rms"], float)
    if residual.shape != tuple(document.image_shape) or rms.shape != residual.shape:
        result["reason"] = "array_shape_mismatch"
        return result
    masks = {}
    for structure in sorted(document.structures, key=lambda item: item.id):
        mask, keys = _structure_mask(document, structure, arrays)
        if mask is None:
            result["structures"][structure.id] = {
                "status": "unavailable", "reason": "structure_mask_not_found"
            }
            continue
        profile = _sample_profile(residual, rms, mask, document.nucleus_xy)
        profile.update({"mask_sha256": _mask_sha(mask), "mask_keys": keys})
        result["structures"][structure.id] = profile
        masks[structure.id] = mask
    comparison = np.asarray(arrays["comparison_psf_mge_residual"], float) if "comparison_psf_mge_residual" in arrays else None
    structures = {item.id: item for item in document.structures}
    for first_id, second_id in combinations(sorted(masks), 2):
        first_structure, second_structure = structures[first_id], structures[second_id]
        angular_separation = abs((first_structure.position_angle_deg - second_structure.position_angle_deg + 180) % 360 - 180)
        radius_ratio = max(first_structure.median_radius_px, second_structure.median_radius_px) / max(min(first_structure.median_radius_px, second_structure.median_radius_px), 1e-6)
        primary = _compare_profiles(result["structures"][first_id], result["structures"][second_id])
        record = {
            "id": f"MORPH_{first_id}_{second_id}",
            "first": first_id,
            "second": second_id,
            "angular_separation_deg": float(angular_separation),
            "radius_ratio": float(radius_ratio),
            "mask_overlap_pixel_count": int(np.logical_and(masks[first_id], masks[second_id]).sum()),
            "primary_residual": primary,
            "pair_role": "spatially_separated_candidate_structures" if angular_separation >= 15.0 else "possible_same_arc_fragment_or_close_pair",
            "used_for_grading": False,
        }
        if comparison is not None and comparison.shape == residual.shape:
            first_comparison = _sample_profile(comparison, rms, masks[first_id], document.nucleus_xy)
            second_comparison = _sample_profile(comparison, rms, masks[second_id], document.nucleus_xy)
            record["comparison_foreground_model"] = _compare_profiles(first_comparison, second_comparison)
        else:
            record["comparison_foreground_model"] = {
                "status": "unavailable", "reason": "comparison_residual_unavailable"
            }
        result["pairs"].append(record)
    measured_pair_count = sum(
        item["primary_residual"].get("status")
        == "measured_not_calibrated_for_grading"
        for item in result["pairs"]
    )
    result["measured_pair_count"] = measured_pair_count
    result["status"] = "measured" if measured_pair_count else "unavailable"
    if not measured_pair_count:
        result["reason"] = (
            "pair_profiles_unavailable"
            if result["pairs"]
            else "fewer_than_two_reconstructable_structure_masks"
        )
    return result


def write_morphology_correspondence_diagnostic(document, arrays, result, output_dir: Path | None):
    """Write a compact visual audit; failure never changes scientific output."""
    if output_dir is None or not result.get("pairs"):
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    displayable = [
        item for item in result["pairs"]
        if item["primary_residual"].get("status") == "measured_not_calibrated_for_grading"
        and result["structures"].get(item["first"], {}).get("status") == "measured_not_calibrated_for_grading"
        and result["structures"].get(item["second"], {}).get("status") == "measured_not_calibrated_for_grading"
    ]
    if not displayable:
        return None
    pairs = sorted(
        displayable,
        key=lambda item: max(
            item["primary_residual"].get("same_order_max_correlation", -2),
            item["primary_residual"].get("reversed_order_max_correlation", -2),
        ),
        reverse=True,
    )[:4]
    figure, axes = plt.subplots(2, max(2, len(pairs)), figsize=(4 * max(2, len(pairs)), 7))
    axes = np.asarray(axes).reshape(2, -1)
    residual = np.asarray(arrays["residual"], float)
    finite = residual[np.isfinite(residual)]
    low, high = np.percentile(finite, [2, 99]) if finite.size else (-1, 1)
    axes[0, 0].imshow(residual, origin="lower", cmap="gray", vmin=low, vmax=high)
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(result["structures"]))))
    for color, structure in zip(colors, sorted(document.structures, key=lambda item: item.id)):
        mask, _ = _structure_mask(document, structure, arrays)
        if mask is None:
            continue
        axes[0, 0].contour(mask, levels=[0.5], colors=[color], linewidths=1)
        axes[0, 0].text(structure.centroid_xy[0], structure.centroid_xy[1], structure.id, color=color, fontsize=8)
    axes[0, 0].set_title("Recorded structure masks on primary residual")
    axes[0, 0].set_axis_off()
    for column in range(1, axes.shape[1]):
        axes[0, column].set_axis_off()
    for column, pair in enumerate(pairs):
        first = np.asarray(result["structures"][pair["first"]]["surface_brightness_profile"])
        second = np.asarray(result["structures"][pair["second"]]["surface_brightness_profile"])
        coordinate = np.linspace(-1, 1, first.size)
        axes[1, column].plot(coordinate, (first-first.mean())/(first.std() or 1), label=pair["first"])
        axes[1, column].plot(coordinate, (second-second.mean())/(second.std() or 1), label=pair["second"])
        axes[1, column].plot(coordinate, (second[::-1]-second.mean())/(second.std() or 1), "--", label=f"{pair['second']} reversed")
        audit = pair["primary_residual"]
        axes[1, column].set_title(
            f"{pair['first']} vs {pair['second']}\n"
            f"same={audit.get('same_order_max_correlation', float('nan')):.2f}, "
            f"reversed={audit.get('reversed_order_max_correlation', float('nan')):.2f}"
        )
        axes[1, column].legend(fontsize=7)
        axes[1, column].set_xlabel("normalized along-structure coordinate")
        axes[1, column].set_ylabel("standardized residual brightness")
    for column in range(len(pairs), axes.shape[1]):
        axes[1, column].set_axis_off()
    figure.suptitle("Morphology correspondence audit - diagnostic only, not used for grading")
    figure.tight_layout()
    path = output_dir / "vision_morphology_correspondence.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path
