"""Photutils segmentation shadow channel for auditing SEP candidate masks."""
from __future__ import annotations

import hashlib

import numpy as np

from ..core.config import VisionConfig


def _candidate_masks(document, arrays):
    review = document.candidate_handoff_review
    keys = {}
    if review is not None:
        keys.update({item.candidate_id: item.mask_key for item in review.entries})
    for candidate in document.model_candidates:
        keys.setdefault(candidate.id, f"model_candidate_mask_{candidate.id}")
    for structure in document.structures:
        for candidate_id in structure.source_candidate_ids:
            keys.setdefault(candidate_id, f"model_candidate_mask_{candidate_id}")
    result = {}
    for candidate_id, key in sorted(keys.items()):
        if key not in arrays:
            continue
        mask = np.asarray(arrays[key], dtype=bool)
        if mask.shape == tuple(document.image_shape):
            result[candidate_id] = (key, mask)
    return result


def measure_detector_crosscheck(document, arrays, config=None) -> dict:
    """Compare saved SEP-derived masks with a Photutils segmentation.

    Both channels use the same residual pixels and are therefore correlated.
    The result measures mask stability and split/merge topology only; it is not
    an independent astrophysical vote.
    """
    config = config or VisionConfig()
    required = {"residual", "rms"}
    if not required.issubset(arrays):
        return {
            "schema_version": "detector_crosscheck_v1",
            "status": "unavailable",
            "reason": "residual_or_rms_missing",
            "used_for_grading": False,
        }
    residual = np.asarray(arrays["residual"], dtype=float)
    rms = np.asarray(arrays["rms"], dtype=float)
    shape = tuple(document.image_shape)
    if residual.shape != shape or rms.shape != shape:
        return {
            "schema_version": "detector_crosscheck_v1",
            "status": "unavailable",
            "reason": "residual_or_rms_shape_mismatch",
            "used_for_grading": False,
        }
    try:
        from photutils.segmentation import deblend_sources, detect_sources
    except ImportError:
        return {
            "schema_version": "detector_crosscheck_v1",
            "status": "unavailable",
            "reason": "photutils_segmentation_unavailable",
            "used_for_grading": False,
        }
    valid = np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
    snr = np.zeros(shape, dtype=float)
    snr[valid] = residual[valid] / rms[valid]
    yy, xx = np.indices(shape)
    cx, cy = document.nucleus_xy
    radius = np.hypot(xx - cx, yy - cy)
    search = (
        valid
        & (radius >= config.ring_inner_px)
        & (radius <= config.ring_outer_px)
    )
    if "source_mask" in arrays:
        source_mask = np.asarray(arrays["source_mask"], dtype=bool)
        if source_mask.shape == shape:
            search &= ~source_mask
    segmentation = detect_sources(
        snr,
        threshold=float(config.sep_detect_sigma),
        n_pixels=int(config.sep_min_area),
        connectivity=8,
        mask=~search,
    )
    deblend_status = "not_attempted_no_detection"
    if segmentation is not None and segmentation.n_labels:
        try:
            segmentation = deblend_sources(
                snr,
                segmentation,
                n_pixels=int(config.sep_min_area),
                n_levels=32,
                contrast=0.005,
                mode="exponential",
                connectivity=8,
                progress_bar=False,
            )
            deblend_status = "completed"
        except (TypeError, ValueError) as exc:
            deblend_status = f"failed_{type(exc).__name__}"
    labels = (
        np.zeros(shape, dtype=np.int32)
        if segmentation is None
        else np.asarray(segmentation.data, dtype=np.int32)
    )
    candidate_masks = _candidate_masks(document, arrays)
    candidates = []
    for candidate_id, (mask_key, mask) in candidate_masks.items():
        candidate_pixels = int(mask.sum())
        overlaps = []
        for label_id in sorted(int(item) for item in np.unique(labels[mask]) if item > 0):
            segment = labels == label_id
            overlap = int(np.count_nonzero(mask & segment))
            if overlap <= 0:
                continue
            union = int(np.count_nonzero(mask | segment))
            overlaps.append({
                "photutils_label": label_id,
                "overlap_pixel_count": overlap,
                "candidate_pixel_recall": overlap / candidate_pixels if candidate_pixels else None,
                "photutils_segment_purity": overlap / int(segment.sum()),
                "intersection_over_union": overlap / union if union else None,
            })
        overlaps.sort(
            key=lambda item: (item["intersection_over_union"], item["overlap_pixel_count"]),
            reverse=True,
        )
        candidates.append({
            "candidate_id": candidate_id,
            "mask_key": mask_key,
            "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
            "candidate_pixel_count": candidate_pixels,
            "overlapping_photutils_segment_count": len(overlaps),
            "overlaps": overlaps,
            "best_photutils_label": overlaps[0]["photutils_label"] if overlaps else None,
            "best_intersection_over_union": overlaps[0]["intersection_over_union"] if overlaps else None,
            "best_candidate_pixel_recall": overlaps[0]["candidate_pixel_recall"] if overlaps else 0.0,
            "best_photutils_segment_purity": overlaps[0]["photutils_segment_purity"] if overlaps else None,
        })
    best_label_to_candidates: dict[int, set[str]] = {}
    for record in candidates:
        label_id = record["best_photutils_label"]
        if label_id is not None:
            best_label_to_candidates.setdefault(label_id, set()).add(
                record["candidate_id"]
            )
    for record in candidates:
        label_id = record["best_photutils_label"]
        record["candidate_count_sharing_best_photutils_segment"] = (
            len(best_label_to_candidates.get(label_id, set()))
            if label_id is not None else 0
        )
    candidate_union = (
        np.logical_or.reduce([item[1] for item in candidate_masks.values()])
        if candidate_masks
        else np.zeros(shape, dtype=bool)
    )
    photutils_union = labels > 0
    intersection = int(np.count_nonzero(candidate_union & photutils_union))
    union = int(np.count_nonzero(candidate_union | photutils_union))
    return {
        "schema_version": "detector_crosscheck_v1",
        "status": "measured",
        "used_for_grading": False,
        "grading_effect": "none",
        "policy": "same_residual_correlated_detector_shadow_v1",
        "photutils_method": "detect_sources_plus_multithreshold_watershed_deblend",
        "detection_threshold_sigma": float(config.sep_detect_sigma),
        "minimum_connected_pixels": int(config.sep_min_area),
        "search_radius_px": [float(config.ring_inner_px), float(config.ring_outer_px)],
        "deblend_status": deblend_status,
        "photutils_segment_count": int(labels.max()),
        "candidate_count": len(candidates),
        "candidate_union_intersection_over_union": intersection / union if union else None,
        "candidate_union_recall": (
            intersection / int(candidate_union.sum()) if candidate_union.any() else None
        ),
        "candidate_records": candidates,
        "photutils_segmentation_sha256": hashlib.sha256(
            labels.astype(np.int32).tobytes()
        ).hexdigest(),
        "pixel_array_hashes": {
            "residual_sha256": hashlib.sha256(
                np.ascontiguousarray(residual, dtype=np.float64).tobytes()
            ).hexdigest(),
            "rms_sha256": hashlib.sha256(
                np.ascontiguousarray(rms, dtype=np.float64).tobytes()
            ).hexdigest(),
        },
        "limitations": [
            "SEP and Photutils use the same residual and are correlated measurements.",
            "Detector agreement supports mask stability, not a lens interpretation.",
            "Detector disagreement may reflect filtering or deblending choices rather than false signal.",
            "This shadow channel is excluded from grading.",
        ],
    }
