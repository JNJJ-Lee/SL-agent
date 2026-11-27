"""Finite read-only checks. Cannot edit masks, foregrounds, labels or grades."""
from dataclasses import replace
import hashlib
from pathlib import Path
import numpy as np

from ..core.llm_evidence import anonymous
from ..vision.structure_measurement import contexts_from_document, measure_structure


class MeasurementTools:
    def __init__(self, document, evidence, arrays=None):
        self.document, self.evidence, self.arrays = document, evidence, arrays
        self.structures = {s.id: s for s in document.structures}

    def masks(self, ids):
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(self.structures):
            raise ValueError("unknown_or_duplicate_structure")
        if self.arrays is None:
            raise ValueError("saved_pixels_unavailable")
        shape = tuple(self.document.image_shape)
        center = np.asarray(self.arrays.get("nucleus_yx", []))
        if center.shape != (2,) or not np.allclose(center, self.document.nucleus_xy[::-1], atol=1e-6, rtol=0):
            raise ValueError("saved_pixel_center_mismatch")
        entries = {e.candidate_id: e for e in self.document.candidate_handoff_review.entries} if self.document.candidate_handoff_review else {}
        masks = []
        for identity in ids:
            structure = self.structures[identity]
            members = structure.source_candidate_ids
            if not members:
                raise ValueError("exact_mask_binding_unavailable")
            components = []
            for cid in members:
                entry = entries.get(cid)
                key = entry.mask_key if entry else f"model_candidate_mask_{cid}"
                raw = np.asarray(self.arrays[key])
                if raw.shape != shape or not np.isin(raw, [0, 1]).all():
                    raise ValueError("invalid_saved_mask")
                mask = raw.astype(bool)
                if entry and (entry.measurement is None or int(mask.sum()) != entry.measurement.pixel_count or (entry.mask_sha256 and hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest() != entry.mask_sha256)):
                    raise ValueError("saved_mask_binding_mismatch")
                components.append(mask)
            union = np.logical_or.reduce(components)
            if not union.any() or int(union.sum()) != structure.pixel_count:
                raise ValueError("structure_pixel_count_mismatch")
            masks.append(union)
        return masks

    def execute(self, request):
        try:
            ids = request.structure_ids
            if request.tool == "configuration_detail":
                if ids or request.configuration_id not in self.evidence["configuration_candidates"]:
                    raise ValueError("unknown_configuration")
                from ..agents.configuration_local import build_configuration_local_evidence
                full = build_configuration_local_evidence(self.document, v2_semantics=True)
                result = next(c for c in full["configurations"] if c["configuration_id"] == request.configuration_id)
            else:
                if request.configuration_id is not None or len(set(ids)) != len(ids) or not set(ids).issubset(self.structures):
                    raise ValueError("unknown_or_duplicate_structure")
                if request.tool in ("structure_relation", "colour_relation") and len(ids) != 2:
                    raise ValueError("two_structures_required")
                if request.tool == "structure_relation":
                    a, b = (self.structures[i] for i in ids)
                    separation = abs(a.position_angle_deg - b.position_angle_deg) % 360
                    result = {"structure_ids": ids, "centroid_distance_px": float(np.linalg.norm(np.asarray(a.centroid_xy) - b.centroid_xy)),
                              "polar_separation_deg": min(separation, 360-separation), "median_radius_difference_px": abs(a.median_radius_px-b.median_radius_px),
                              "members": {i: self.evidence["structures"][i] for i in ids}, "source_identity": "not_established"}
                elif request.tool == "colour_relation":
                    a, b = (set(self.structures[i].source_candidate_ids) | {i} for i in ids)
                    original = (self.document.supplementary_diagnostics.get("multiband") or {}).get("relationship_audit") or {}
                    records = [p for p in original.get("component_pairs", [])
                               if (p.get("first") in a and p.get("second") in b) or (p.get("first") in b and p.get("second") in a)]
                    foreground = [p for p in original.get("candidate_vs_foreground", []) if p.get("candidate") in a | b]
                    result = {"structure_ids": ids, "pair_records": records, "candidate_vs_foreground": foreground,
                              "measurement_status": "available" if records else "unavailable", "new_colour_photometry": False}
                elif request.tool == "union_measurement":
                    if not 2 <= len(ids) <= 8:
                        raise ValueError("union_requires_2_to_8_structures")
                    union = np.logical_or.reduce(self.masks(ids))
                    candidate_ids = sorted({cid for i in ids for cid in self.structures[i].source_candidate_ids})
                    image, context = contexts_from_document(self.document, self.arrays, candidate_ids=candidate_ids, union=True)
                    context = replace(context, structure_id="SUPPLEMENTAL_UNION")
                    measured = measure_structure(union, image, context)
                    # Existing API returns a StructureObservation plus audit tuple.
                    if isinstance(measured, tuple):
                        measured = measured[0]
                    result = {"structure_ids": ids, "mask_sha256": hashlib.sha256(union.astype(np.uint8).tobytes()).hexdigest(),
                              "measurement": measured.model_dump(mode="json"), "gap_filled": False,
                              "independent_images_or_common_source": "not_established", "foreground_refitted": False}
                    result["pixel_array_sha256"] = {name: hashlib.sha256(np.asarray(self.arrays[name]).tobytes()).hexdigest()
                                                    for name in ("data", "rms", "residual", "psf", "nucleus_yx", "comparison_psf_mge_residual") if name in self.arrays}
                else:
                    raise ValueError("unknown_tool")
            return {"status": "completed", "tool": request.tool, "question": request.question,
                    "result": anonymous(result, (self.document.object_id, self.document.input_path))}
        except (ValueError, KeyError, TypeError, OSError, IndexError, StopIteration):
            return {"status": "unavailable", "tool": request.tool, "reason": "missing_or_inconsistent_measurement_binding",
                    "not_negative_evidence": True}


def load_bound_arrays(document, observation_path=None):
    raw = document.artifacts.get("vision_arrays")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() and observation_path:
        path = Path(observation_path).parent / path
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
