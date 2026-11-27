"""Shared exact-mask measurements. No detection, colour fitting or grading."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.ndimage import maximum_filter, label

from ..core.config import VisionConfig
from ..schemas.observation import StructureObservation
from .curved_geometry import measure_curved_geometry

INPUT_FIELDS = ("input_radial_contrast_snr", "input_radial_positive_fraction",
                "input_radial_control_coverage", "radial_width_px", "radial_width_psf")

@dataclass(frozen=True)
class ImageContext:
    shape: tuple[int, int]
    center_xy: tuple[float, float]
    arrays: object
    comparison_success: bool = False

@dataclass(frozen=True)
class MeasurementContext:
    comparison_threshold: float
    inner_radius: float
    core_radius: float
    psf_fwhm: float | None
    control_exclusion: np.ndarray
    threshold_levels: tuple[float, ...] | None
    survival_min_area: int
    survival_domain: np.ndarray | None
    structure_id: str = "MEASURED"
    candidate_ids: tuple[str, ...] = ()
    audit_ids: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    sep_survival: float | None = None
    legacy_persistence: float | None = None

def validate_mask(mask, shape):
    raw = np.asarray(mask)
    if raw.shape != tuple(shape) or not np.isin(raw, [0, 1]).all() or not raw.any():
        raise ValueError("Structure mask must be nonempty, binary and match image shape")
    return raw.astype(bool)

def all_candidate_exclusion(document, arrays):
    masks = []
    from .structure_support import measurement_key
    for candidate in document.model_candidates:
        key = measurement_key(document,candidate.id)
        if key in arrays and np.asarray(arrays[key]).shape == tuple(document.image_shape):
            masks.append(np.asarray(arrays[key], bool))
    return np.logical_or.reduce(masks) if masks else np.zeros(document.image_shape, bool)

def inherited_flags(document, candidate_ids):
    ids = set(candidate_ids)
    flags = []
    for s in document.structures:
        if ids.intersection(s.source_candidate_ids):
            flags.extend(s.flags)
    for c in document.model_candidates:
        if c.id in ids:
            flags.extend(c.flags)
    if document.candidate_handoff_review:
        for entry in document.candidate_handoff_review.entries:
            if entry.candidate_id in ids:
                if entry.measurement:
                    flags.extend(entry.measurement.flags)
                if entry.legacy_handoff_class:
                    flags.append(f"handoff_class:{entry.legacy_handoff_class}")
    for audit in document.candidate_structure_audits:
        if audit.candidate_id in ids:
            flags.append(f"handoff_class:{audit.handoff_class}")
            if audit.discovery_context:
                flags.append(f"audit_discovery_context:{audit.discovery_context}")
            flags.extend(audit.caution_flags)
    return tuple(dict.fromkeys(flags))

def contexts_from_document(document, arrays, *, structure_id="MEASURED", candidate_ids=(),
                           sep_survival=None, legacy_persistence=None, union=False):
    defaults = VisionConfig()
    p = document.provenance.parameters
    threshold = float(p.get("arc_snr_low") if p.get("arc_snr_low") is not None
                      else p.get("residual_structure_snr_low", defaults.structure_snr_low))
    inner = float(p.get("ring_inner_px", defaults.ring_inner_px))
    outer = float(p.get("ring_outer_px", defaults.ring_outer_px))
    core = float(p.get("near_core_radius_px", defaults.near_core_radius_px))
    minimum = p.get("snr_min_area", defaults.snr_min_area)
    if not np.isfinite([threshold, inner, outer, core]).all() or threshold <= 0 or inner < 0 or outer <= inner or core <= 0:
        raise ValueError("Invalid runtime threshold or radii")
    if isinstance(minimum, bool) or int(minimum) != minimum or minimum < 1:
        raise ValueError("Survival minimum area must be a positive integer")
    flags = list(inherited_flags(document, candidate_ids))
    levels = p.get("snr_thresholds")
    # Legacy individual caches retain their recorded detection survival when
    # effective runtime levels are unknown. A union cannot inherit a fragment.
    if levels is None and union:
        levels = defaults.snr_thresholds
        flags.append("legacy_union_survival_default_runtime")
    if levels is not None:
        levels = tuple(float(v) for v in levels)
        if any(not np.isfinite(v) or v <= 0 for v in levels):
            raise ValueError("Invalid runtime survival levels")
    yy, xx = np.indices(document.image_shape)
    cx, cy = document.nucleus_xy
    radius = np.hypot(xx-cx, yy-cy)
    source_mask = np.asarray(arrays.get("source_mask", np.zeros(document.image_shape, bool)), bool)
    if source_mask.shape != tuple(document.image_shape):
        raise ValueError("Source exclusion shape disagrees with observation")
    domain = (radius > inner) & (radius < outer) & ~source_mask
    comp = document.foreground_model_comparison
    image = ImageContext(tuple(document.image_shape), document.nucleus_xy, arrays,
                         comp is not None and comp.comparison_success)
    context = MeasurementContext(threshold, inner, core, _psf_width(arrays.get("psf")),
        all_candidate_exclusion(document, arrays), levels, int(minimum), domain, structure_id,
        tuple(candidate_ids), tuple(sorted(a.id for a in document.candidate_structure_audits if a.candidate_id in candidate_ids)),
        tuple(flags), sep_survival, legacy_persistence)
    return image, context

def input_contexts_from_document(document, arrays, *, exclusion=None):
    """Refresh only consumes center, input data/RMS, masks and PSF.

    Detection thresholds and foreground success are deliberately irrelevant to
    the five-field input-only refresh contract.
    """
    context = MeasurementContext(0., 0., 0., _psf_width(arrays.get("psf")),
        all_candidate_exclusion(document, arrays) if exclusion is None else exclusion,
        None, 1, None)
    return ImageContext(tuple(document.image_shape), document.nucleus_xy, arrays), context

def measure_threshold_survival(mask, snr, levels, min_area, *, domain=None, threshold_masks=None):
    """Same connected-component definition for detection, individuals and unions."""
    masks = threshold_masks if threshold_masks is not None else [(snr >= v) & (domain if domain is not None else True) for v in levels]
    survived = 0
    for active in masks:
        components, _ = label(np.asarray(mask, bool) & active)
        sizes = np.bincount(components.ravel())[1:]
        survived += int(bool(sizes.size and sizes.max() >= min_area))
    total = len(masks)
    return survived, total, survived / total if total else None

def radial_width(mask, center_xy, psf_fwhm):
    ys, xs = np.where(mask)
    radius = np.hypot(xs-center_xy[0], ys-center_xy[1])
    width = float(np.percentile(radius, 90)-np.percentile(radius, 10))
    return width, width / psf_fwhm if psf_fwhm is not None and psf_fwhm > 0 else None

def measure_input_fields(mask, image_context, measurement_context):
    mask = validate_mask(mask, image_context.shape)
    arrays = image_context.arrays
    width, relative = radial_width(mask, image_context.center_xy, measurement_context.psf_fwhm)
    contrast = positive = coverage = None
    if "data" in arrays:
        data, rms = np.asarray(arrays["data"], float), np.asarray(arrays["rms"], float)
        if data.shape != mask.shape or rms.shape != mask.shape:
            raise ValueError("Input data/RMS shape disagrees with structure mask")
        if not np.isfinite(data[mask]).all() or not np.isfinite(rms[mask]).all() or not (rms[mask] > 0).all():
            raise ValueError("Invalid input pixels or RMS on saved candidate mask")
        contrast, positive, coverage = _input_radial_visibility(data, rms, mask, image_context.center_xy,
                                                              measurement_context.control_exclusion)
    return dict(zip(INPUT_FIELDS, (contrast, positive, coverage, width, relative)))

def context_trace(context):
    return {"policy": "shared_structure_measurement_v1", "comparison_threshold": context.comparison_threshold,
            "inner_radius": context.inner_radius, "core_radius": context.core_radius,
            "psf_fwhm_px": context.psf_fwhm, "threshold_levels": context.threshold_levels,
            "survival_min_area": context.survival_min_area,
            "survival_domain": "runtime_open_annulus_excluding_source_mask",
            "control_exclusion_sha256": hashlib.sha256(context.control_exclusion.astype(np.uint8).tobytes()).hexdigest()}

def _psf_width(psf) -> float | None:
    """Gaussian-equivalent second-moment width, matching supplementary.py."""
    if psf is None:
        return None
    values = np.asarray(psf, dtype=float)
    if not np.isfinite(values).all() or values.sum() <= 0:
        return None
    values = np.maximum(values, 0)
    values /= values.sum()
    yy, xx = np.indices(values.shape)
    x0, y0 = np.sum(xx * values), np.sum(yy * values)
    variance = np.sum(values * ((xx - x0) ** 2 + (yy - y0) ** 2)) / 2
    return float(2.35482 * np.sqrt(variance)) if variance > 0 else None


def _input_radial_visibility(data, rms, mask, center_xy, exclude):
    """Measure input-image contrast against same-radius control pixels.

    This is deliberately not a second foreground fit.  Each candidate pixel
    is compared with robust controls in a one-pixel foreground-centric radial
    bin, excluding all detected candidate masks and a two-pixel guard band.
    The result approximates whether the feature is visible in the input VIS
    image rather than existing only after subtraction.
    """
    data = np.asarray(data, dtype=float)
    rms = np.asarray(rms, dtype=float)
    yy, xx = np.indices(mask.shape)
    cx, cy = center_xy
    radius_bin = np.floor(np.hypot(xx - cx, yy - cy)).astype(int)
    guarded = maximum_filter(np.asarray(exclude, dtype=np.uint8), size=5) > 0
    valid = np.isfinite(data) & np.isfinite(rms) & (rms > 0) & ~guarded
    candidate_y, candidate_x = np.where(mask)
    contrast = np.full(candidate_y.size, np.nan)
    baseline_error = np.full(candidate_y.size, np.nan)
    for radial_bin in np.unique(radius_bin[mask]):
        controls = valid & (radius_bin == radial_bin)
        values = data[controls]
        if values.size < 12:
            continue
        baseline = float(np.median(values))
        mad = float(1.4826 * np.median(np.abs(values - baseline)))
        use = radius_bin[candidate_y, candidate_x] == radial_bin
        contrast[use] = data[candidate_y[use], candidate_x[use]] - baseline
        baseline_error[use] = mad / np.sqrt(values.size)
    measured = np.isfinite(contrast)
    coverage = float(np.mean(measured)) if measured.size else 0.0
    if not measured.any():
        return None, None, coverage
    local_rms = rms[candidate_y[measured], candidate_x[measured]]
    noise = float(np.sqrt(np.sum(local_rms ** 2 + baseline_error[measured] ** 2)))
    snr = float(np.sum(contrast[measured]) / noise) if noise > 0 else None
    positive = float(np.mean(contrast[measured] / local_rms >= 1.0))
    return snr, positive, coverage


def measure_structure(mask, image_context, measurement_context):
    mask = validate_mask(mask, image_context.shape)
    arrays = image_context.arrays
    required = {"residual", "rms"}
    if not required.issubset(arrays):
        raise ValueError("Structure measurement requires residual and RMS")
    residual, rms = (np.asarray(arrays[name], dtype=float) for name in ("residual", "rms"))
    for name, array in (("residual", residual), ("rms", rms)):
        if array.shape != mask.shape or not np.isfinite(array[mask]).all():
            raise ValueError(f"{name} invalid at candidate pixels")
    if not (rms[mask] > 0).all():
        raise ValueError("input RMS must be positive at candidate pixels")
    xs_center, ys_center = image_context.center_xy
    if "nucleus_yx" in arrays and not np.allclose(
        np.asarray(arrays["nucleus_yx"]), [ys_center, xs_center], atol=1e-6, rtol=0,
    ):
        raise ValueError("saved pixel center disagrees with observation")
    ys, xs = np.where(mask)
    centroid = (float(xs.mean()), float(ys.mean()))
    dx, dy = xs - xs_center, ys - ys_center
    radii = np.hypot(dx, dy)
    core_radius = measurement_context.core_radius
    if not np.isfinite(core_radius) or core_radius <= 0:
        raise ValueError("core radius must be finite and positive")
    core_overlap = float(np.mean(radii <= core_radius))
    radial_width_px, radial_width_psf = radial_width(mask, image_context.center_xy, measurement_context.psf_fwhm)
    ordered_angles = np.sort(np.degrees(np.arctan2(dy, dx)) % 360)
    # The enclosing angular span is nonnegative; subtraction can round a
    # singleton span to -1 ulp. This enforces its domain, not an evidence cut.
    extent = float(max(0., 360 - np.max(np.diff(np.r_[ordered_angles, ordered_angles[0] + 360]))))
    axis_ratio = misalignment = None
    if len(xs) >= 2:
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(np.column_stack((xs, ys)), rowvar=False, bias=True))
        if eigenvalues[-1] > 0:
            axis_ratio = float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-9)))
            radial = np.array([centroid[0] - xs_center, centroid[1] - ys_center])
            if np.linalg.norm(radial) > 0:
                tangent = np.array([-radial[1], radial[0]]) / np.linalg.norm(radial)
                misalignment = float(np.degrees(np.arccos(np.clip(abs(eigenvectors[:, -1] @ tangent), 0, 1))))
    noise = float(np.sqrt(np.sum(rms[mask] ** 2)))
    flux = float(residual[mask].sum())
    if not np.isfinite([noise, flux]).all() or noise <= 0:
        raise ValueError("non-finite or zero aperture-noise measurement")
    input_fields = measure_input_fields(mask, image_context, measurement_context)
    input_contrast_snr = input_fields["input_radial_contrast_snr"]
    input_positive_fraction = input_fields["input_radial_positive_fraction"]
    input_control_coverage = input_fields["input_radial_control_coverage"]
    survival = nearby = negative = comparison_flux = None
    detection = "unavailable"
    notes = [
        "Geometry and detection reuse the same residual pixels; they are correlated, search-conditioned measurements.",
        "Aperture SNR uses diagonal input RMS only; pixel covariance, foreground-fit uncertainty and search trials are not calibrated.",
        "Comparison threshold occupancy is not a retained-flux fraction or a probability of being real.",
        "This review reports pixel geometry; sky coordinates are not recomputed.",
    ]
    if image_context.comparison_success and "comparison_psf_mge_residual" in arrays:
        comp = np.asarray(arrays["comparison_psf_mge_residual"], dtype=float)
        if comp.shape == mask.shape and np.isfinite(comp[mask]).all():
            valid = np.isfinite(comp) & np.isfinite(rms) & (rms > 0)
            comp_snr = np.full(mask.shape, np.nan)
            np.divide(comp, rms, out=comp_snr, where=valid)
            survival = float(np.mean(comp_snr[mask] >= measurement_context.comparison_threshold))
            negative = float(np.mean(comp_snr[mask] <= -measurement_context.comparison_threshold))
            nearby = float(np.mean(maximum_filter((comp_snr >= measurement_context.comparison_threshold).astype(float), size=3, mode="constant")[mask]))
            comparison_flux = float(comp[mask].sum())
            detection = "detected" if survival > 0 else "below_threshold"
            if survival == 0:
                notes.append("No candidate pixels exceed the comparison threshold; this does not establish erasure, artifact or intrinsic origin.")
        else:
            notes.append("Comparison pixels are invalid; model sensitivity is unavailable, not negative evidence.")
    if detection == "unavailable":
        notes.append("No successful, valid comparison residual is available.")
    persistence = measurement_context.legacy_persistence
    if measurement_context.threshold_levels is not None:
        _, _, persistence = measure_threshold_survival(mask, residual / rms,
            measurement_context.threshold_levels, measurement_context.survival_min_area,
            domain=measurement_context.survival_domain)
    inner = float(np.mean(radii <= measurement_context.inner_radius + 1.0))
    audits = list(measurement_context.audit_ids)
    measurement = StructureObservation(
        id=measurement_context.structure_id, centroid_xy=centroid,
        radius_px=float(np.hypot(centroid[0] - xs_center, centroid[1] - ys_center)),
        position_angle_deg=float(np.degrees(np.arctan2(-(centroid[0] - xs_center), -(centroid[1] - ys_center))) % 360),
        pixel_count=len(xs), integrated_flux=flux, integrated_snr=flux / noise,
        median_radius_px=float(np.median(radii)), angular_extent_deg=extent,
        axis_ratio=axis_ratio, tangential_misalignment_deg=misalignment,
        threshold_survival_fraction=persistence, sep_survival_fraction=measurement_context.sep_survival,
        inner_connection_fraction=inner, connects_to_inner_region=inner > 0,
        near_core=core_overlap > 0, subtraction_core_overlap_fraction=core_overlap,
        comparison_integrated_snr=comparison_flux / noise if comparison_flux is not None else None,
        occupied_angle_bins_5deg=sorted(set((ordered_angles // 5).astype(int).tolist())),
        foreground_comparison_survival_fraction=survival,
        comparison_nearby_survival_fraction=nearby, comparison_negative_fraction=negative,
        input_radial_contrast_snr=input_contrast_snr,
        input_radial_positive_fraction=input_positive_fraction,
        input_radial_control_coverage=input_control_coverage,
        radial_width_px=radial_width_px,
        radial_width_psf=radial_width_psf,
        **measure_curved_geometry(mask, (ys_center, xs_center)),
        source_candidate_ids=list(measurement_context.candidate_ids), candidate_audit_ids=audits,
        flags=list(dict.fromkeys(["complete_review_measurement", "eligible_for_integrated_grading", "physical_origin_unresolved", "shared_structure_measurement_v1", *measurement_context.flags])),
    )
    return measurement, noise, comparison_flux, detection, notes
