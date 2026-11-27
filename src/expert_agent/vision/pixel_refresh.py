"""Explicit, mask-preserving refresh of old cached input-image measurements.

No detection, foreground fitting, colour change, label lookup or grade override.
The caller opts in and supplies saved arrays. Inference never silently opens
external pixel artifacts to manufacture measurements for a legacy observation.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .structure_measurement import INPUT_FIELDS, input_contexts_from_document, measure_input_fields

FIELDS = INPUT_FIELDS


def refresh_pixel_measurements(source, arrays):
    required = {"data", "rms", "nucleus_yx"}
    if not required.issubset(arrays):
        raise ValueError("Pixel refresh requires saved data, RMS and nucleus_yx")
    shape = tuple(source.image_shape)
    data, rms = np.asarray(arrays["data"], float), np.asarray(arrays["rms"], float)
    if data.shape != shape or rms.shape != shape:
        raise ValueError("Saved data / RMS shape disagrees with observation")
    cx, cy = source.nucleus_xy
    if np.asarray(arrays["nucleus_yx"]).shape != (2,) or not np.allclose(
        arrays["nucleus_yx"], [cy, cx], rtol=0, atol=1e-6,
    ):
        raise ValueError("Saved pixel center disagrees with observation")
    candidates = source.model_candidates
    if len({c.id for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs in pixel refresh")
    masks, hashes = {}, {}
    from .structure_support import validate_measurement_mask,validate_input_binding
    validate_input_binding(source,arrays)
    for candidate in candidates:
        key,expected_count=validate_measurement_mask(source,candidate,arrays)
        if key not in arrays:
            raise ValueError(f"Missing saved candidate mask: {candidate.id}")
        raw = np.asarray(arrays[key])
        if raw.shape != shape or not np.isin(raw, [0, 1]).all():
            raise ValueError("Candidate mask must be binary and match observation shape")
        mask = raw.astype(bool)
        if int(mask.sum()) != expected_count or not mask.any():
            raise ValueError("Saved candidate mask pixel count disagrees with observation")
        masks[candidate.id] = mask
        hashes[candidate.id] = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    review = source.candidate_handoff_review
    if review is not None:
        if len({e.candidate_id for e in review.entries}) != len(review.entries):
            raise ValueError("Duplicate handoff IDs in pixel refresh")
        for entry in review.entries:
            if entry.candidate_id not in masks:
                raise ValueError("Handoff references a missing candidate mask")
            if entry.mask_sha256 and entry.mask_sha256 != hashes[entry.candidate_id]:
                raise ValueError("Saved mask hash disagrees with handoff")
    exclude = np.logical_or.reduce(list(masks.values())) if masks else np.zeros(shape, bool)
    image_context, measurement_context = input_contexts_from_document(source, arrays, exclusion=exclude)
    records = []
    result = source.model_copy(deep=True)

    def refresh(item, candidate_ids, location):
        if not candidate_ids or not set(candidate_ids).issubset(masks):
            raise ValueError(f"Cannot resolve exact saved mask for {location}")
        mask = np.logical_or.reduce([masks[c] for c in candidate_ids])
        if int(mask.sum()) != item.pixel_count:
            raise ValueError(f"Saved union pixel count disagrees with {location}")
        if not np.isfinite(data[mask]).all() or not np.isfinite(rms[mask]).all() or not (rms[mask] > 0).all():
            raise ValueError("Invalid input pixels or RMS on saved candidate mask")
        values = measure_input_fields(mask, image_context, measurement_context)
        records.append({"location": location, "candidate_ids": sorted(set(candidate_ids)),
                        "before": {k: getattr(item, k) for k in FIELDS}, "after": values,
                        "union_mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()})
        return item.model_copy(update=values)

    # Missing or unmeasurable entries are not silently upgraded to measured.
    if result.candidate_handoff_review is not None:
        for entry in result.candidate_handoff_review.entries:
            if entry.measurement is not None:
                entry.measurement = refresh(entry.measurement, [entry.candidate_id], f"handoff.{entry.candidate_id}")
    result.structures = [refresh(s, s.source_candidate_ids, f"structures.{s.id}") for s in result.structures]
    result.arc_chains = [refresh(s, s.source_candidate_ids, f"arc_chains.{s.id}") for s in result.arc_chains]
    audit = {
        "policy": "explicit_saved_mask_input_visibility_refresh_v1", "used_for_grading": False,
        "grade_effect": "remeasured_fields_only_no_grade_override",
        "detection_masks_modified": False, "colour_modified": False,
        "source_observation_sha256": hashlib.sha256(json.dumps(
            source.model_dump(mode="json"), ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "candidate_mask_hashes": hashes, "items": records,
        "limitations": ["Same-radius controls may be unavailable in crowded or wide-arc annuli",
                        "Known low control coverage remains unknown / limited, not positive corroboration",
                        "This does not repair a failed foreground model or rediscover missed candidates"],
    }
    result.supplementary_diagnostics["pixel_measurement_refresh"] = audit
    return result, audit
