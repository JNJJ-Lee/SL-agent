"""Complete measurement handoff for the integrated grading workflow.

A comparison image made from the same exposure is a model-sensitivity check,
not an independent observation. No threshold occupancy proves physical origin.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from ..schemas.observation import (
    CandidateHandoffEntry, CandidateHandoffReview, ObservationDocument,
)


from .structure_measurement import (
    _psf_width, _input_radial_visibility, contexts_from_document,
    measure_structure, context_trace,
)


def _measure(document, candidate, arrays, threshold, inner_radius):
    from .structure_support import validate_measurement_mask
    key,expected_count = validate_measurement_mask(document,candidate,arrays)
    if key not in arrays:
        raise ValueError(f"missing pixel arrays: {key}")
    raw = np.asarray(arrays[key])
    if raw.shape != document.image_shape or not np.isin(raw, [0, 1]).all() or not raw.any():
        raise ValueError("candidate mask must be nonempty, binary and match the image shape")
    if int(raw.sum()) != expected_count:
        raise ValueError("saved mask pixel count disagrees with candidate provenance")
    count, total = candidate.snr_threshold_survival_count, candidate.snr_threshold_total_count
    persistence = count / total if count is not None and total else candidate.snr_threshold_survival_fraction
    image, context = contexts_from_document(document, arrays, structure_id=f"REVIEW_{candidate.id}",
        candidate_ids=[candidate.id], sep_survival=candidate.sep_survival_fraction, legacy_persistence=persistence)
    # Compatibility call signature retained for existing offline tools. The
    # individual handoff and live chains obtain these from the same runtime.
    context = replace(context, comparison_threshold=threshold, inner_radius=inner_radius)
    return measure_structure(raw, image, context)

def attach_candidate_review(
    document: ObservationDocument, arrays: Mapping | None = None, *,
    source: str = "saved_pixel_artifacts", output_dir: Path | None = None,
) -> ObservationDocument:
    """Return a copy. Missing/invalid masks remain explicit unmeasurable entries."""
    from .structure_support import measurement_key,validate_input_binding
    if arrays is None:
        path = document.artifacts.get("vision_arrays")
        if path and Path(path).is_file():
            with np.load(path, allow_pickle=False) as saved:
                return attach_candidate_review(
                    document, saved, source=source, output_dir=output_dir,
                )
        arrays = {}
    binding_error=None
    try:validate_input_binding(document,arrays)
    except ValueError as exc:binding_error=str(exc)
    _, runtime = contexts_from_document(document, arrays)
    threshold, inner = runtime.comparison_threshold, runtime.inner_radius
    candidates = document.model_candidates
    if len({c.id for c in candidates}) != len(candidates):
        raise ValueError("duplicate model candidate IDs")
    formal = {cid: s.id for s in document.structures for cid in s.source_candidate_ids}
    audits = {a.candidate_id: a for a in document.candidate_structure_audits}
    entries = []
    for candidate in candidates:
        audit = audits.get(candidate.id)
        values = dict(
            candidate_id=candidate.id, formal_structure_id=formal.get(candidate.id),
            legacy_verdict=audit.verdict if audit else None,
            legacy_handoff_class=audit.handoff_class if audit else None,
            mask_key=measurement_key(document,candidate.id), comparison_threshold_sigma=threshold,
        )
        try:
            if binding_error:raise ValueError(binding_error)
            measurement, noise, flux, detection, notes = _measure(
                document, candidate, arrays, threshold, inner
            )
            mask_hash = hashlib.sha256(np.asarray(arrays[values["mask_key"]], dtype=np.uint8).tobytes()).hexdigest()
            entries.append(CandidateHandoffEntry(
                **values, status="formal_reference" if candidate.id in formal else "measured_for_review",
                mask_sha256=mask_hash,
                measurement=measurement, aperture_noise_diagonal=noise, comparison_aperture_flux=flux,
                comparison_detection=detection, uncertainty_notes=notes,
            ))
        except ValueError as exc:
            entries.append(CandidateHandoffEntry(
                **values, status="unmeasurable", comparison_detection="unavailable",
                uncertainty_notes=[str(exc), "Measurement unavailable; this is not evidence against the candidate."],
            ))
    result = document.model_copy(deep=True)
    result.schema_version = "1.19"
    result.supplementary_diagnostics["shared_structure_measurement"] = context_trace(runtime)
    result.candidate_handoff_review = CandidateHandoffReview(
        source=source, entries=entries,
        grading_policy="integrated_candidate_evidence_v1",
    )
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if candidates and all(name in arrays for name in ("data", "residual")):
            path = output_dir / "candidate_handoff_review.png"
            _draw_review(result, arrays, path)
            result.artifacts["candidate_handoff_review"] = str(path.resolve())
    return result


def _draw_review(document, arrays, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    from matplotlib.lines import Line2D

    entries = {e.candidate_id: e for e in document.candidate_handoff_review.entries}
    xs_center, ys_center = document.nucleus_xy
    half = max(30, *(c.radius_px + 12 for c in document.model_candidates))
    x0, x1 = max(0, int(xs_center - half)), min(document.image_shape[1], int(xs_center + half + 1))
    y0, y1 = max(0, int(ys_center - half)), min(document.image_shape[0], int(ys_center + half + 1))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    try:
        for ax, key, title in zip(axes, ["data", "residual", "comparison_psf_mge_residual"], ["Input", "Primary residual", "Comparison residual"]):
            ax.set_title(title)
            if key in arrays:
                cut = np.asarray(arrays[key])[y0:y1, x0:x1]
                finite = cut[np.isfinite(cut)]
                if finite.size:
                    low, high = np.percentile(finite, [1, 99.5])
                    high = max(float(high), float(low) + 1e-9)
                    ax.imshow(cut, origin="lower", cmap="gray", norm=AsinhNorm(linear_width=(high-low)/20, vmin=low, vmax=high), extent=[x0-.5,x1-.5,y0-.5,y1-.5])
            else:
                ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center")
            for candidate in document.model_candidates:
                entry = entries[candidate.id]
                if entry.measurement is None:
                    continue
                color = "#ed55e9" if candidate.origin == "path_recovery" else "#54e577" if candidate.geometry_consistent_path_ids else "#ffad42"
                mask = np.asarray(arrays[entry.mask_key], dtype=float)
                # Contours outline actual detected pixels; no geometric gap filling.
                ax.contour(mask, levels=[.5], colors=[color], linewidths=.8)
                x, y = entry.measurement.centroid_xy
                ax.annotate(candidate.id, (x, y), xytext=(3, 3), textcoords="offset points", color=color, fontsize=8)
            ax.plot(xs_center, ys_center, "+", color="cyan", ms=8)
            ax.set(xlim=(x0-.5, x1-.5), ylim=(y0-.5, y1-.5), xlabel="x [pixel]")
        axes[0].set_ylabel("y [pixel]")
        fig.legend(handles=[Line2D([0],[0],color=color,label=label) for color,label in [("#ffad42","Off-route SEP"),("#54e577","SEP + geometry"),("#ed55e9","Route recovery")]], loc="outside lower center", ncol=3)
        fig.suptitle(f"{document.object_id}\nComplete candidate evidence: outlines show measured masks, not lens confidence", fontsize=11)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
