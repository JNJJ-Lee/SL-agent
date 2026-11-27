"""Deterministic, label-blind auxiliary measurements (not physical diagnoses).

Keep morphology at native VIS resolution. Operative colour apertures use a
common PSF; a native-PSF shared-geometry template fit is also retained as a
measurement-only comparison. Arc chains contain only the union of observed
pixels, never interpolated gaps.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.signal import fftconvolve

from .structure_measurement import _psf_width, contexts_from_document, measure_structure, context_trace
from .foreground_models import _normalized_psf


def psf_width(psf):
    return _psf_width(psf)


def measure_arc_chains(document, arrays, fwhm):
    """Local proximity + tangent compatibility; grouping is not multiple imaging."""
    review = document.candidate_handoff_review
    if review is None:
        return [], []
    entries = {e.candidate_id: e for e in review.entries if e.measurement is not None}
    from .structure_support import records as support_records
    roles=support_records(document)
    eligible = {
        cid: e for cid, e in entries.items()
        if roles.get(cid,{}).get('role')!='foreground'
        and e.measurement.axis_ratio is not None and e.measurement.axis_ratio >= 1.5
        and e.measurement.tangential_misalignment_deg is not None
        and e.measurement.tangential_misalignment_deg <= 35
        and e.measurement.integrated_flux > 0 and e.mask_key in arrays
    }
    adjacency = {cid: set() for cid in eligible}
    distances = {cid: distance_transform_edt(~np.asarray(arrays[e.mask_key], bool)) for cid, e in eligible.items()}
    gap = max(2.0, min(4.0, fwhm or 2.0))
    for a, b in combinations(sorted(eligible), 2):
        ma, mb = (eligible[c].measurement for c in (a, b))
        if abs(ma.median_radius_px - mb.median_radius_px) > gap:
            continue
        if distances[a][np.asarray(arrays[eligible[b].mask_key], bool)].min() <= gap:
            adjacency[a].add(b)
            adjacency[b].add(a)
    chains, records, visited = [], [], set()
    for root in sorted(adjacency):
        if root in visited:
            continue
        stack, group = [root], set()
        while stack:
            cid = stack.pop()
            if cid in group:
                continue
            group.add(cid)
            stack.extend(sorted(adjacency[cid] - group))
        visited.update(group)
        if len(group) < 2:
            continue
        ids = sorted(group)
        mask = np.logical_or.reduce([np.asarray(arrays[eligible[c].mask_key], bool) for c in ids])
        chain_id = "CHAIN_" + "_".join(ids)
        image_context, measurement_context = contexts_from_document(document, arrays,
            structure_id=chain_id, candidate_ids=ids, union=True)
        measurement, *_ = measure_structure(mask, image_context, measurement_context)
        # Union SEP grid is intentionally not rerun: no invented SEP survival.
        measurement.candidate_audit_ids = sorted({a for c in ids for a in eligible[c].measurement.candidate_audit_ids})
        measurement.flags.extend(["observed_pixel_union_no_gap_filling", "fragment_group_not_physical_image_count"])
        from .structure_semantics import chain_evidence
        measurement.member_provenance_cautions, measurement.chain_level_evidence = chain_evidence(
            document, measurement, arrays, mask)
        measurement.chain_level_evidence['member_mask_sha256']={cid:eligible[cid].mask_sha256 for cid in ids}
        # A group must itself have measured curved geometry, not just proximity.
        accepted = bool(measurement.local_shape_count >= 2 and
                        (measurement.local_tangential_fraction or 0) >= 0.67)
        records.append({"id": chain_id, "members": ids, "accepted": accepted,
                        "gap_limit_px": gap, "pixel_count": int(mask.sum()),
                        "measurement_context": context_trace(measurement_context),
                        "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()})
        if accepted:
            chains.append(measurement)
    return chains, records


def aperture_measurement(data, rms, kernel, aperture, sky):
    """Propagate the aperture's adjoint convolution weights on native pixels.

    Includes covariance introduced by OUR convolution, not pre-existing input
    covariance, PSF uncertainty, foreground contamination, or selection trials.
    """
    weights = aperture.astype(float) - sky.astype(float) * aperture.sum() / sky.sum()
    effective = fftconvolve(weights, kernel[::-1, ::-1], mode="same")
    flux = float(np.sum(effective * data))
    error = float(np.sqrt(np.sum((effective * rms)**2)))
    return flux, error


def _rotate_mask(mask, center_xy, angle_deg):
    """Nearest-pixel rigid rotation for control apertures; never a signal mask."""
    ys, xs = np.where(mask)
    cx, cy = center_xy
    angle = np.radians(angle_deg)
    dx, dy = xs-cx, ys-cy
    xr = np.rint(cx + dx*np.cos(angle) - dy*np.sin(angle)).astype(int)
    yr = np.rint(cy + dx*np.sin(angle) + dy*np.cos(angle)).astype(int)
    result = np.zeros(mask.shape, bool)
    inside = (xr >= 0) & (xr < mask.shape[1]) & (yr >= 0) & (yr < mask.shape[0])
    result[yr[inside], xr[inside]] = True
    return result


def _elliptical_foreground_residual(data, document, exclude):
    """Protected, fixed-geometry radial profile for colour measurement only."""
    yy, xx = np.indices(data.shape)
    cx, cy = document.nucleus_xy
    dx, dy = xx-cx, yy-cy
    galaxy = document.foreground_galaxy
    pa = np.radians(galaxy.position_angle_deg or 0.0) if galaxy else 0.0
    q = 1.0 / max(galaxy.axis_ratio or 1.0, 1.0) if galaxy else 1.0
    xrot = dx*np.cos(pa) + dy*np.sin(pa)
    yrot = -dx*np.sin(pa) + dy*np.cos(pa)
    radius = np.sqrt(xrot**2 + (yrot/max(q, 0.25))**2)
    centers, values = [], []
    for lo in np.arange(0.0, min(40.0, radius.max()), 0.75):
        use = (radius >= lo) & (radius < lo+0.75) & ~exclude & np.isfinite(data)
        if use.sum() >= 12:
            centers.append(lo+0.375)
            values.append(float(np.median(data[use])))
    if len(centers) < 8:
        return None
    profile = np.interp(radius, centers, values, left=values[0], right=values[-1])
    return data-profile


def _robust_scatter(values):
    values = np.asarray(values, float)
    if values.size < 4:
        return None
    scale = 1.4826*np.median(np.abs(values-np.median(values)))
    return float(scale) if np.isfinite(scale) and scale > 0 else None


def _gaussian_matching_kernel(source_fwhm, target_fwhm):
    """Documented width-matching approximation; no deconvolution."""
    sigma = np.sqrt(max(target_fwhm**2-source_fwhm**2, 0.0))/2.35482
    if sigma < 0.05:
        return np.ones((1, 1), float)
    half = max(2, int(np.ceil(4*sigma)))
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    kernel = np.exp(-0.5*(xx**2+yy**2)/sigma**2)
    return kernel/kernel.sum()


def _shared_elliptical_radius(document):
    """Return the deterministic foreground geometry shared by all bands."""
    yy, xx = np.indices(document.image_shape)
    cx, cy = document.nucleus_xy
    galaxy = document.foreground_galaxy
    pa = np.radians(galaxy.position_angle_deg or 0.0) if galaxy else 0.0
    q = 1.0 / max(galaxy.axis_ratio or 1.0, 1.0) if galaxy else 1.0
    dx, dy = xx - cx, yy - cy
    xrot = dx * np.cos(pa) + dy * np.sin(pa)
    yrot = -dx * np.sin(pa) + dy * np.cos(pa)
    return np.sqrt(xrot**2 + (yrot / max(q, 0.25))**2)


def _shared_elliptical_polar_coordinates(document):
    yy, xx = np.indices(document.image_shape)
    cx, cy = document.nucleus_xy
    galaxy = document.foreground_galaxy
    pa = np.radians(galaxy.position_angle_deg or 0.0) if galaxy else 0.0
    q = 1.0 / max(galaxy.axis_ratio or 1.0, 1.0) if galaxy else 1.0
    dx, dy = xx - cx, yy - cy
    xrot = dx * np.cos(pa) + dy * np.sin(pa)
    yrot = -dx * np.sin(pa) + dy * np.cos(pa)
    elliptical_y = yrot / max(q, 0.25)
    return np.hypot(xrot, elliptical_y), np.arctan2(elliptical_y, xrot)


def _radial_hat_components(radius, psf, spacing_px, maximum_radius_px=45.0):
    """Flexible non-parametric foreground basis convolved with a band's PSF."""
    centers = np.arange(0.0, maximum_radius_px + spacing_px, spacing_px)
    components = []
    for center in centers:
        intrinsic = np.clip(1.0 - np.abs(radius - center) / spacing_px, 0.0, 1.0)
        components.append(fftconvolve(intrinsic, psf, mode="same"))
    return centers, components


def _bspline_multipole_components(
    document, psf, spacing_px=3.0, maximum_radius_px=45.0
):
    """Cubic radial B-splines with m=0,1,2 angular terms.

    The low angular order follows the classical lens-light subtraction idea:
    enough freedom for smooth lopsided/quadrupole light, but no high-frequency
    basis that can easily trace an arc. Candidate regions are excluded while
    these foreground coefficients are fitted.
    """
    radius, angle = _shared_elliptical_polar_coordinates(document)
    degree = 3
    interior = np.arange(spacing_px, maximum_radius_px, spacing_px)
    knots = np.concatenate([
        np.repeat(0.0, degree + 1), interior,
        np.repeat(maximum_radius_px, degree + 1),
    ])
    clipped_radius = np.clip(radius, 0.0, maximum_radius_px)
    radial_design = BSpline.design_matrix(
        clipped_radius.ravel(), knots, degree, extrapolate=False
    ).toarray()
    components = []
    labels = []
    nonnegative = []
    for radial_index in range(radial_design.shape[1]):
        radial = radial_design[:, radial_index].reshape(radius.shape)
        for order, trig_name, angular in (
            (0, "constant", np.ones_like(angle)),
            (1, "cos", np.cos(angle)),
            (1, "sin", np.sin(angle)),
            (2, "cos", np.cos(2.0 * angle)),
            (2, "sin", np.sin(2.0 * angle)),
        ):
            components.append(fftconvolve(radial * angular, psf, mode="same"))
            labels.append(f"B{radial_index}_m{order}_{trig_name}")
            nonnegative.append(order == 0)
    return knots, labels, components, nonnegative


def _native_psf_bspline_multipole_fit(
    document,
    bands,
    original_candidate_masks,
    contaminant,
    spacing_px=3.0,
):
    """Protected B-spline foreground fit followed by signed template fluxes."""
    radius = _shared_elliptical_radius(document)
    yy, xx = np.indices(document.image_shape)
    cx, cy = document.nucleus_xy
    candidate_ids = sorted(original_candidate_masks)
    candidate_union = (
        np.logical_or.reduce([original_candidate_masks[key] for key in candidate_ids])
        if candidate_ids else np.zeros(document.image_shape, bool)
    )
    protected = binary_dilation(candidate_union, iterations=3)
    base_region = (radius <= 45.0) & ((~contaminant) | candidate_union)
    output = {
        "status": "unavailable",
        "method": "protected_cubic_radial_bspline_multipole_m0_m1_m2",
        "radial_knot_spacing_px": float(spacing_px),
        "bands": {},
    }
    for band, (data, rms, psf) in bands.items():
        valid = base_region & np.isfinite(data) & np.isfinite(rms) & (rms > 0)
        foreground_train = valid & ~protected
        if foreground_train.sum() < 250 or valid.sum() < 300:
            output["bands"][band] = {"status": "insufficient_fit_pixels"}
            continue
        knots, labels, foreground_components, nonnegative = _bspline_multipole_components(
            document, psf, spacing_px=spacing_px
        )
        xscale = max(float(document.image_shape[1]), 1.0)
        yscale = max(float(document.image_shape[0]), 1.0)
        background_components = [
            np.ones(document.image_shape, float),
            (xx - cx) / xscale,
            (yy - cy) / yscale,
        ]
        foreground_design_components = foreground_components + background_components
        design = np.column_stack([item[foreground_train] for item in foreground_design_components])
        noise = rms[foreground_train]
        weighted_design = design / noise[:, None]
        weighted_data = data[foreground_train] / noise
        lower = np.asarray(
            [0.0 if value else -np.inf for value in nonnegative]
            + [-np.inf] * len(background_components), float
        )
        upper = np.full(lower.size, np.inf)
        keep = np.ones(weighted_data.size, bool)
        foreground_fit = None
        for _ in range(2):
            foreground_fit = lsq_linear(
                weighted_design[keep], weighted_data[keep],
                bounds=(lower, upper), max_iter=160,
            )
            if not foreground_fit.success:
                break
            normalized = weighted_data - weighted_design @ foreground_fit.x
            next_keep = np.abs(normalized) <= 5.0
            if next_keep.sum() < 250 or np.array_equal(next_keep, keep):
                break
            keep = next_keep
        if foreground_fit is None or not foreground_fit.success:
            output["bands"][band] = {"status": "foreground_fit_failed"}
            continue
        foreground_model = np.sum([
            component * coefficient
            for component, coefficient in zip(
                foreground_design_components, foreground_fit.x
            )
        ], axis=0)
        source_components = []
        for candidate_id in candidate_ids:
            intrinsic = original_candidate_masks[candidate_id].astype(float)
            intrinsic /= max(float(intrinsic.sum()), 1.0)
            observed = fftconvolve(intrinsic, psf, mode="same")
            observed /= max(float(observed.sum()), 1e-12)
            source_components.append(observed)
        residual = data - foreground_model
        source_design_components = source_components + background_components
        source_design = np.column_stack([item[valid] for item in source_design_components])
        source_noise = rms[valid]
        weighted_source_design = source_design / source_noise[:, None]
        weighted_residual = residual[valid] / source_noise
        source_fit = np.linalg.lstsq(
            weighted_source_design, weighted_residual, rcond=1e-10
        )[0]
        source_covariance = np.linalg.pinv(
            weighted_source_design.T @ weighted_source_design
        )
        source_models = [
            component * source_fit[index]
            for index, component in enumerate(source_components)
        ]
        correction_model = np.sum([
            component * coefficient
            for component, coefficient in zip(
                background_components, source_fit[len(source_components):]
            )
        ], axis=0)
        full_model = foreground_model + correction_model
        if source_models:
            full_model += np.sum(source_models, axis=0)
        source_rows = {}
        for index, candidate_id in enumerate(candidate_ids):
            mask = original_candidate_masks[candidate_id]
            source_flux = float(source_fit[index])
            formal_error = float(np.sqrt(max(source_covariance[index, index], 0.0)))
            own_template = float(source_components[index][mask].sum())
            other_templates = [
                source_components[j][mask].sum()
                for j in range(len(source_components)) if j != index
            ]
            source_rows[candidate_id] = {
                "raw_aperture_flux_zp25": float(np.sum(data[mask])),
                "raw_aperture_rms_error_zp25": float(np.sqrt(np.sum(rms[mask] ** 2))),
                "fitted_foreground_plus_background_flux_in_mask_zp25": float(
                    np.sum((foreground_model + correction_model)[mask])
                ),
                "fitted_source_total_flux_zp25": source_flux,
                "formal_fit_error_zp25": formal_error,
                "formal_fit_snr": source_flux / formal_error if formal_error > 0 else None,
                "candidate_template_fraction_in_original_mask": own_template,
                "maximum_other_template_to_own_overlap_in_mask": float(
                    max(other_templates, default=0.0) / max(own_template, 1e-12)
                ),
                "status": "measured_signed_flux",
            }
        normalized_residual = (data - full_model)[valid] / rms[valid]
        output["bands"][band] = {
            "status": "measured",
            "foreground_fit_pixel_count": int(foreground_train.sum()),
            "source_fit_pixel_count": int(valid.sum()),
            "retained_foreground_pixels_after_5sigma_clipping": int(keep.sum()),
            "bspline_knots_px": [float(value) for value in knots],
            "foreground_component_labels": labels,
            "normalized_residual_rms": float(np.sqrt(np.mean(normalized_residual**2))),
            "candidates": source_rows,
        }
    if any(item.get("status") == "measured" for item in output["bands"].values()):
        output["status"] = "measured"
    return output


def _native_psf_shared_geometry_fit(
    document,
    arrays,
    bands,
    original_candidate_masks,
    contaminant,
    spacing_px,
):
    """Fit foreground and fixed candidate templates on every native band.

    This is a shared-geometry multiband measurement, not a lens model.
    Candidate masks define reproducible intrinsic-support templates; no
    per-band detection is allowed. Signed source amplitudes avoid positive
    flux selection bias.
    """
    radius = _shared_elliptical_radius(document)
    yy, xx = np.indices(document.image_shape)
    cx, cy = document.nucleus_xy
    candidate_ids = sorted(original_candidate_masks)
    candidate_union = (
        np.logical_or.reduce([original_candidate_masks[key] for key in candidate_ids])
        if candidate_ids else np.zeros(document.image_shape, bool)
    )
    fit_region = (radius <= 45.0) & ((~contaminant) | candidate_union)
    output = {
        "status": "unavailable",
        "radial_basis_spacing_px": float(spacing_px),
        "shared_geometry": {
            "center_xy": [float(cx), float(cy)],
            "axis_ratio_definition": "minor_over_major_from_VIS_foreground_geometry",
            "position_angle_definition": "shared_VIS_foreground_geometry",
        },
        "bands": {},
    }
    for band, (data, rms, psf) in bands.items():
        valid = fit_region & np.isfinite(data) & np.isfinite(rms) & (rms > 0)
        if valid.sum() < 150:
            output["bands"][band] = {"status": "insufficient_fit_pixels"}
            continue
        centers, foreground_components = _radial_hat_components(radius, psf, spacing_px)
        source_components = []
        for candidate_id in candidate_ids:
            intrinsic = original_candidate_masks[candidate_id].astype(float)
            intrinsic_sum = float(intrinsic.sum())
            if intrinsic_sum <= 0:
                source_components.append(np.zeros_like(intrinsic))
                continue
            intrinsic /= intrinsic_sum
            observed = fftconvolve(intrinsic, psf, mode="same")
            observed_sum = float(observed.sum())
            source_components.append(observed / observed_sum if observed_sum > 0 else observed)
        xscale = max(float(document.image_shape[1]), 1.0)
        yscale = max(float(document.image_shape[0]), 1.0)
        background_components = [
            np.ones(document.image_shape, float),
            (xx - cx) / xscale,
            (yy - cy) / yscale,
        ]
        components = foreground_components + source_components + background_components
        design = np.column_stack([item[valid] for item in components])
        noise = rms[valid]
        weighted_design = design / noise[:, None]
        weighted_data = data[valid] / noise
        foreground_count = len(foreground_components)
        source_count = len(source_components)
        lower = np.concatenate([
            np.zeros(foreground_count),
            np.full(source_count, -np.inf),
            np.full(len(background_components), -np.inf),
        ])
        upper = np.full(len(components), np.inf)
        keep = np.ones(weighted_data.size, bool)
        fit = None
        for _ in range(2):
            fit = lsq_linear(
                weighted_design[keep], weighted_data[keep],
                bounds=(lower, upper), max_iter=120,
            )
            if not fit.success:
                break
            normalized_residual = weighted_data - weighted_design @ fit.x
            next_keep = np.abs(normalized_residual) <= 5.0
            if next_keep.sum() < 150 or np.array_equal(next_keep, keep):
                break
            keep = next_keep
        if fit is None or not fit.success:
            output["bands"][band] = {"status": "fit_failed"}
            continue
        coefficients = fit.x
        model_components = [
            component * coefficient
            for component, coefficient in zip(components, coefficients)
        ]
        foreground_model = np.sum(model_components[:foreground_count], axis=0)
        source_models = model_components[foreground_count:foreground_count + source_count]
        background_model = np.sum(model_components[foreground_count + source_count:], axis=0)
        full_model = foreground_model + background_model
        if source_models:
            full_model = full_model + np.sum(source_models, axis=0)
        normalized_residual = (data - full_model)[valid] / rms[valid]
        covariance = np.linalg.pinv(weighted_design[keep].T @ weighted_design[keep])
        source_rows = {}
        for index, candidate_id in enumerate(candidate_ids):
            coefficient_index = foreground_count + index
            mask = original_candidate_masks[candidate_id]
            raw_flux = float(np.sum(data[mask]))
            raw_error = float(np.sqrt(np.sum(rms[mask] ** 2)))
            foreground_flux = float(np.sum((foreground_model + background_model)[mask]))
            source_flux = float(coefficients[coefficient_index])
            formal_error = float(np.sqrt(max(covariance[coefficient_index, coefficient_index], 0.0)))
            other_templates = [
                source_components[j][mask].sum()
                for j in range(source_count) if j != index
            ]
            own_template = float(source_components[index][mask].sum())
            cross_talk = float(max(other_templates, default=0.0) / max(own_template, 1e-12))
            source_rows[candidate_id] = {
                "raw_aperture_flux_zp25": raw_flux,
                "raw_aperture_rms_error_zp25": raw_error,
                "fitted_foreground_plus_background_flux_in_mask_zp25": foreground_flux,
                "fitted_source_total_flux_zp25": source_flux,
                "formal_fit_error_zp25": formal_error,
                "formal_fit_snr": source_flux / formal_error if formal_error > 0 else None,
                "candidate_template_fraction_in_original_mask": own_template,
                "maximum_other_template_to_own_overlap_in_mask": cross_talk,
                "status": "measured_signed_flux",
            }
        output["bands"][band] = {
            "status": "measured",
            "fit_pixel_count": int(valid.sum()),
            "retained_after_5sigma_clipping": int(keep.sum()),
            "foreground_radial_basis_centers_px": [float(value) for value in centers],
            "foreground_coefficients": [float(value) for value in coefficients[:foreground_count]],
            "background_coefficients": [
                float(value) for value in coefficients[foreground_count + source_count:]
            ],
            "normalized_residual_rms": float(np.sqrt(np.mean(normalized_residual**2))),
            "candidates": source_rows,
        }
    if any(item.get("status") == "measured" for item in output["bands"].values()):
        output["status"] = "measured"
    return output


def _native_psf_joint_colour_measurement(
    document, arrays, bands, original_candidate_masks, contaminant
):
    """Run two foreground flexibilities and expose model sensitivity."""
    variants = {
        "radial_hat_2px": _native_psf_shared_geometry_fit(
            document, arrays, bands, original_candidate_masks, contaminant, 2.0
        ),
        "radial_hat_3px": _native_psf_shared_geometry_fit(
            document, arrays, bands, original_candidate_masks, contaminant, 3.0
        ),
        "protected_bspline_m012_3px": _native_psf_bspline_multipole_fit(
            document, bands, original_candidate_masks, contaminant, 3.0
        ),
    }
    candidates = {}
    for candidate_id in sorted(original_candidate_masks):
        candidates[candidate_id] = {}
        for band in sorted(bands):
            records = []
            for variant_name, variant in variants.items():
                band_record = variant.get("bands", {}).get(band, {})
                candidate = band_record.get("candidates", {}).get(candidate_id)
                if candidate:
                    records.append((variant_name, candidate))
            if not records:
                candidates[candidate_id][band] = {"status": "unavailable"}
                continue
            primary = records[0][1]
            fluxes = np.asarray(
                [record["fitted_source_total_flux_zp25"] for _, record in records], float
            )
            formal_error = float(primary["formal_fit_error_zp25"])
            model_error = float(np.std(fluxes, ddof=1)) if fluxes.size > 1 else None
            total_error = float(np.hypot(formal_error, model_error or 0.0))
            flux = float(primary["fitted_source_total_flux_zp25"])
            candidates[candidate_id][band] = {
                "status": "measured_signed_flux",
                "raw_aperture_flux_zp25": primary["raw_aperture_flux_zp25"],
                "foreground_plus_background_flux_zp25": primary["fitted_foreground_plus_background_flux_in_mask_zp25"],
                "source_flux_zp25": flux,
                "rms_and_fit_error_zp25": formal_error,
                "foreground_model_error_zp25": model_error,
                "psf_error_zp25": None,
                "psf_error_status": "unavailable_no_input_PSF_uncertainty_model",
                "total_error_excluding_unknown_PSF_error_zp25": total_error,
                "snr_excluding_unknown_PSF_error": flux / total_error if total_error > 0 else None,
                "template_cross_talk_ratio": primary["maximum_other_template_to_own_overlap_in_mask"],
                "variant_fluxes_zp25": {
                    name: record["fitted_source_total_flux_zp25"]
                    for name, record in records
                },
            }
    relationships = []
    for first, second in combinations(sorted(candidates), 2):
        first_fluxes = {
            band: {
                "flux_zp25": record.get("source_flux_zp25"),
                "error_including_local_controls": record.get(
                    "total_error_excluding_unknown_PSF_error_zp25"
                ),
            }
            for band, record in candidates[first].items()
            if record.get("status") == "measured_signed_flux"
        }
        second_fluxes = {
            band: {
                "flux_zp25": record.get("source_flux_zp25"),
                "error_including_local_controls": record.get(
                    "total_error_excluding_unknown_PSF_error_zp25"
                ),
            }
            for band, record in candidates[second].items()
            if record.get("status") == "measured_signed_flux"
        }
        diagnostic = _flux_scale_sed_diagnostic(
            first_fluxes, second_fluxes, min_common_bands=2
        )
        common_positive_snr3 = [
            band
            for band in sorted(set(candidates[first]).intersection(candidates[second]))
            if candidates[first][band].get("snr_excluding_unknown_PSF_error") is not None
            and candidates[second][band].get("snr_excluding_unknown_PSF_error") is not None
            and candidates[first][band]["snr_excluding_unknown_PSF_error"] >= 3.0
            and candidates[second][band]["snr_excluding_unknown_PSF_error"] >= 3.0
        ]
        relationships.append({
            "first": first,
            "second": second,
            "positive_snr3_common_bands": common_positive_snr3,
            "positive_snr3_common_band_count": len(common_positive_snr3),
            **diagnostic,
        })
    return {
        "policy": "native_psf_shared_geometry_multiband_template_fit_v1",
        "status": "measured" if candidates else "unavailable",
        "used_for_grading": False,
        "candidates": candidates,
        "relationship_diagnostics": relationships,
        "foreground_variants": variants,
        "limitations": [
            "Candidate templates use fixed VIS mask support and are not source-plane reconstructions.",
            "Shared geometry comes from the selected VIS foreground and can remain wrong.",
            "Two radial-hat spacings plus one protected cubic B-spline m=0,1,2 model estimate foreground-method sensitivity, not complete model uncertainty.",
            "Input PSF uncertainty is unavailable and therefore not included in total error.",
            "Signed fluxes are retained; no per-band detection or positive-flux requirement is imposed.",
        ],
    }


def _magnitude_record(flux, error, min_snr=3.0):
    snr = flux/error if error > 0 else None
    measured = bool(snr is not None and np.isfinite(snr) and snr >= min_snr and flux > 0)
    return {"flux_zp25": float(flux), "error_including_local_controls": float(error),
            "snr": float(snr) if snr is not None else None,
            "magnitude": float(25-2.5*np.log10(flux)) if measured else None,
            "magnitude_error": float(2.5/np.log(10)/snr) if measured else None,
            "status": "measured" if measured else "low_snr_or_nonpositive"}


def _flux_scale_sed_diagnostic(first, second, min_common_bands=2):
    """Fit F1 ~= alpha*F2 in flux space without imposing a grade threshold.

    Unlike magnitude colours, finite low-S/N and negative flux measurements
    remain usable here.  The result is diagnostic only because native
    covariance and foreground-model uncertainty are not fully propagated.
    """
    bands = []
    for band in sorted(set(first).intersection(second)):
        a, b = first[band], second[band]
        values = (
            a.get("flux_zp25"), a.get("error_including_local_controls"),
            b.get("flux_zp25"), b.get("error_including_local_controls"),
        )
        if all(value is not None and np.isfinite(value) for value in values) and values[1] > 0 and values[3] > 0:
            bands.append(band)
    if len(bands) < min_common_bands:
        return {"status": "unknown", "reason": "insufficient_finite_flux_bands", "bands": bands}

    flux_a = np.asarray([first[band]["flux_zp25"] for band in bands], float)
    error_a = np.asarray([first[band]["error_including_local_controls"] for band in bands], float)
    flux_b = np.asarray([second[band]["flux_zp25"] for band in bands], float)
    error_b = np.asarray([second[band]["error_including_local_controls"] for band in bands], float)

    def objective(log_alpha):
        alpha = float(np.exp(log_alpha))
        variance = error_a**2 + alpha**2*error_b**2
        return float(np.sum((flux_a-alpha*flux_b)**2/variance))

    fit = minimize_scalar(objective, bounds=(-12.0, 12.0), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        return {"status": "unknown", "reason": "flux_scale_fit_failed", "bands": bands}
    alpha = float(np.exp(fit.x))
    variance = error_a**2 + alpha**2*error_b**2
    residual = flux_a-alpha*flux_b
    chi2 = float(np.sum(residual**2/variance))
    dof = len(bands)-1
    return {
        "status": "measured_not_calibrated_for_grading",
        "bands": bands,
        "band_count": len(bands),
        "best_flux_scale_alpha": alpha,
        "same_sed_chi2": chi2,
        "same_sed_dof": dof,
        "same_sed_reduced_chi2": chi2/max(dof, 1),
        "per_band_diagnostics": {
            band: {
                "first_flux_zp25": float(flux_a[index]),
                "second_flux_zp25": float(flux_b[index]),
                "residual_flux_zp25": float(residual[index]),
                "residual_sigma": float(residual[index]/np.sqrt(variance[index])),
            }
            for index, band in enumerate(bands)
        },
        "interpretation": "Continuous same-SED flux-shape diagnostic; no Q1 grade threshold is applied.",
    }


def _gray_colour_test(
    first,
    second,
    systematic_floor_mag=0.10,
    min_common_bands=3,
    min_band_snr=None,
    consistent_max_departure_mag=0.20,
    consistent_max_reduced_chi2=2.0,
    inconsistent_min_departure_mag=0.35,
    inconsistent_min_sigma=3.0,
):
    """Test whether two SEDs differ only by an achromatic flux scale."""
    flux_scale_diagnostic = _flux_scale_sed_diagnostic(first, second)
    bands = sorted(set(first).intersection(second))
    bands = [
        b
        for b in bands
        if first[b].get("magnitude") is not None
        and second[b].get("magnitude") is not None
        and (
            min_band_snr is None
            or (
                first[b].get("snr") is not None
                and second[b].get("snr") is not None
                and first[b]["snr"] >= min_band_snr
                and second[b]["snr"] >= min_band_snr
            )
        )
    ]
    if len(bands) < min_common_bands:
        return {"status": "unknown", "reason": "fewer_than_three_reliable_common_bands", "bands": bands,
                "flux_scale_diagnostic": flux_scale_diagnostic}
    difference = np.array([first[b]["magnitude"]-second[b]["magnitude"] for b in bands])
    variance = np.array([first[b]["magnitude_error"]**2 + second[b]["magnitude_error"]**2
                         + systematic_floor_mag**2 for b in bands])
    offset = float(np.sum(difference/variance)/np.sum(1/variance))
    departures = difference-offset
    significance = np.abs(departures)/np.sqrt(variance)
    maximum = float(np.max(np.abs(departures)))
    max_sigma = float(np.max(significance))
    chi2 = float(np.sum(departures**2/variance))
    dof = len(bands)-1
    reduced_chi2 = chi2/max(dof, 1)
    if maximum >= inconsistent_min_departure_mag and max_sigma >= inconsistent_min_sigma:
        status = "strongly_inconsistent"
    elif maximum <= consistent_max_departure_mag and reduced_chi2 <= consistent_max_reduced_chi2:
        status = "consistent_with_achromatic_scaling"
    else:
        status = "inconclusive"
    per_band = {
        band: {
            "magnitude_difference": float(difference[index]),
            "difference_error_including_systematic": float(np.sqrt(variance[index])),
            "departure_from_gray_offset_mag": float(departures[index]),
            "departure_sigma": float(significance[index]),
        }
        for index, band in enumerate(bands)
    }
    return {"status": status, "bands": bands, "reliable_common_band_count": len(bands),
            "gray_offset_mag": offset,
            "maximum_color_departure_mag": maximum, "maximum_departure_sigma": max_sigma,
            "chi2": chi2, "degrees_of_freedom": dof, "reduced_chi2": reduced_chi2,
            "systematic_floor_mag": systematic_floor_mag,
            "per_band_diagnostics": per_band,
            "flux_scale_diagnostic": flux_scale_diagnostic,
            "interpretation": "Consistency supports common-source imaging but is not unique to lensing; inconsistency can also arise from contamination, dust, variability or microlensing."}


def _tiered_colour_test(first, second, config):
    """Return decisive high-quality evidence or a non-decisive weak tier.

    The suggestive tier is available through either three bands at the lower
    S/N boundary or two bands at the high S/N boundary.  Its status is kept
    distinct so it can never inherit the high-tier A-cap semantics.
    """
    common = {
        "systematic_floor_mag": config.colour_systematic_floor_mag,
        "consistent_max_departure_mag": config.colour_consistent_max_departure_mag,
        "consistent_max_reduced_chi2": config.colour_consistent_max_reduced_chi2,
        "inconsistent_min_departure_mag": config.colour_inconsistent_min_departure_mag,
        "inconsistent_min_sigma": config.colour_inconsistent_min_sigma,
    }
    high = _gray_colour_test(
        first,
        second,
        min_common_bands=config.colour_min_common_bands,
        min_band_snr=config.colour_min_band_snr,
        **common,
    )
    if high["status"] != "unknown":
        high["evidence_tier"] = "high_confidence"
        return high

    lower_snr_three_band = _gray_colour_test(
        first,
        second,
        min_common_bands=config.colour_min_common_bands,
        min_band_snr=config.colour_suggestive_min_band_snr,
        **common,
    )
    high_snr_two_band = _gray_colour_test(
        first,
        second,
        min_common_bands=config.colour_suggestive_min_common_bands,
        min_band_snr=config.colour_min_band_snr,
        **common,
    )
    usable = [
        item
        for item in (lower_snr_three_band, high_snr_two_band)
        if item["status"] != "unknown"
    ]
    if not usable:
        high["evidence_tier"] = "flux_diagnostic_only"
        high["suggestive_attempts"] = {
            "lower_snr_three_band": lower_snr_three_band,
            "high_snr_two_band": high_snr_two_band,
        }
        return high
    selected = max(
        usable,
        key=lambda item: (
            item.get("reliable_common_band_count", 0),
            -item.get("reduced_chi2", float("inf")),
        ),
    )
    selected = dict(selected)
    selected["high_confidence_test"] = high
    selected["evidence_tier"] = "suggestive_non_decisive"
    selected["status"] = {
        "consistent_with_achromatic_scaling": "suggestive_consistent_with_achromatic_scaling",
        "strongly_inconsistent": "suggestive_colour_conflict",
        "inconclusive": "suggestive_inconclusive",
    }[selected["status"]]
    selected["interpretation"] = (
        "Suggestive two-band or S/N 2.5-3 colour relation. It is auditable "
        "corroboration only and cannot promote, veto, or cap a Q1 grade."
    )
    return selected


def _colour_relationship_audit(decontaminated, raw, masks=None, config=None):
    from ..core.config import VisionConfig

    config = config or VisionConfig()
    candidates = sorted(decontaminated)
    pairs = []
    for first, second in combinations(candidates, 2):
        overlap = None
        if masks and first in masks and second in masks:
            overlap = float(np.sum(masks[first] & masks[second]) /
                            max(1, min(masks[first].sum(), masks[second].sum())))
        test = _tiered_colour_test(
            decontaminated[first], decontaminated[second], config
        )
        if overlap is not None and overlap > config.colour_candidate_overlap_max:
            test = {"status": "unknown", "reason": "common_psf_apertures_overlap",
                    "bands": test.get("bands", []), "overlap_fraction": overlap}
        else:
            test["overlap_fraction"] = overlap
        pairs.append({"first": first, "second": second, **test})
    foreground = []
    if "foreground" in raw:
        for candidate in candidates:
            test = _tiered_colour_test(
                decontaminated[candidate], raw["foreground"], config
            )
            overlap = None
            if masks and candidate in masks and "foreground" in masks:
                overlap = float(np.sum(masks[candidate] & masks["foreground"])/
                                max(1, masks[candidate].sum()))
            if overlap is not None and overlap > config.colour_foreground_core_overlap_max:
                test = {"status": "unknown", "reason": "candidate_aperture_overlaps_foreground_core",
                        "bands": test.get("bands", []), "foreground_core_overlap_fraction": overlap}
            else:
                status = test["status"]
                test["status"] = ({
                    "strongly_inconsistent": "distinct_from_foreground",
                    "consistent_with_achromatic_scaling": "indistinguishable_from_foreground",
                    "suggestive_colour_conflict": "suggestive_distinct_from_foreground",
                    "suggestive_consistent_with_achromatic_scaling": "suggestive_indistinguishable_from_foreground",
                }.get(status, status))
                test["foreground_core_overlap_fraction"] = overlap
            foreground.append({"candidate": candidate, **test})
    thresholds = {
        "minimum_band_snr": config.colour_min_band_snr,
        "minimum_reliable_common_bands": config.colour_min_common_bands,
        "suggestive_minimum_band_snr": config.colour_suggestive_min_band_snr,
        "suggestive_minimum_common_bands": config.colour_suggestive_min_common_bands,
        "minimum_local_controls": config.colour_min_local_controls,
        "systematic_floor_mag": config.colour_systematic_floor_mag,
        "consistent_max_departure_mag": config.colour_consistent_max_departure_mag,
        "consistent_max_reduced_chi2": config.colour_consistent_max_reduced_chi2,
        "inconsistent_min_departure_mag": config.colour_inconsistent_min_departure_mag,
        "inconsistent_min_sigma": config.colour_inconsistent_min_sigma,
        "candidate_aperture_overlap_max": config.colour_candidate_overlap_max,
        "foreground_core_overlap_max": config.colour_foreground_core_overlap_max,
    }
    return {"policy": "achromatic_sed_shape_v3_tiered_configuration_gated", "component_pairs": pairs,
            "candidate_vs_foreground": foreground,
            "thresholds": thresholds,
            "grade_use": "Only high-confidence pairs selected later by a supported lens-configuration hypothesis may affect a grade. Suggestive relations are audit-only and cannot promote, veto, or cap. Reliable inconsistency can weaken that configuration; consistency supports but never creates it. Foreground similarity is non-discriminating and never acts alone as a grade cap.",
            "grade_semantics": {
                "A": "Compatible colour evidence may corroborate clear morphology; unexplained reliable conflict in a required same-source pair can cap A at B.",
                "B": "Colour support cannot promote incomplete morphology; conflict or unavailable colour can leave a probable system at B.",
                "C": "Colour conflict may support ambiguity when morphology already has a viable non-lens interpretation; no standalone C boundary is calibrated yet.",
                "unknown": "Missing or failed colour measurement is recorded as unknown evidence and cannot by itself make the whole object unknown.",
            },
            "limitations": ["Thresholds and the systematic floor are provisional measurement categories, not Q1-calibrated A/B/C cuts.",
                            "Dust, time delay plus variability, microlensing and remaining subtraction error can produce real colour differences."]}


def measure_colours(document, arrays, path, config=None):
    from astropy.io import fits
    from ..core.config import VisionConfig

    config = config or VisionConfig()
    result = {"policy": "common_psf_protected_elliptical_profile_v3_tiered", "status": "unavailable",
              "bands": {}, "apertures": {}, "colours": {}, "decontaminated_apertures": {},
              "relationship_audit": {},
              "limitations": ["Raw-image aperture colours are retained separately and are not grade evidence.",
                  "Bands are approximately matched to the broadest measured PSF second-moment width without deconvolution.",
                  "Protected fixed-geometry elliptical-profile subtraction is used for candidate colours; local rotated controls inflate errors.",
                  "S/N 2.5-3 or two-band relations are retained as suggestive non-decisive evidence; only the original S/N>=3 three-band tier can affect grading.",
                  "Native input covariance, PSF uncertainty and colour gradients are not fully calibrated.",
                  "No blue-source requirement or exact-colour-equality rule is used."]}
    if document.input_format != "fits":
        result["reason"] = "calibrated_fits_required"
        return result
    with fits.open(path, memmap=False) as hdus:
        names = {h.name for h in hdus}
        bands = {}
        h, w = document.image_shape
        y, x = np.mgrid[0:h:complex(0, 5), 0:w:complex(0, 5)]
        x, y = np.minimum(x, w-1), np.minimum(y, h-1)
        primary_flux = f"{document.band}_FLUX"
        for band in dict.fromkeys([document.band, "NIR_Y", "NIR_J", "NIR_H"]):
            required = [f"{band}_{ext}" for ext in ("FLUX", "RMS", "PSF")]
            if not all(n in names for n in required):
                result["bands"][band] = {"status": "unavailable", "reason": "missing_flux_rms_or_psf"}
                continue
            flux, rms, psf = [np.asarray(hdus[n].data, float) for n in required]
            zp = hdus[required[0]].header.get("MAGZERO")
            reason = None
            if flux.shape != document.image_shape or rms.shape != flux.shape:
                reason = "different_pixel_grid_requires_validated_reprojection"
            elif not np.isfinite(flux).all() or not np.isfinite(rms).all() or not (rms > 0).all():
                reason = "invalid_pixels"
            elif zp is None or not np.isfinite(float(zp)):
                reason = "missing_magnitude_zeropoint"
            else:
                from astropy.wcs import WCS

                ref = WCS(hdus[primary_flux].header).celestial if primary_flux in names else None
                bwcs = WCS(hdus[required[0]].header).celestial
                if ref is None or not ref.has_celestial or not bwcs.has_celestial:
                    reason = "missing_celestial_wcs"
                else:
                    bx, by = bwcs.world_to_pixel_values(*ref.pixel_to_world_values(x, y))
                    if not np.isfinite([bx, by]).all() or np.max(np.hypot(bx-x, by-y)) > 0.05:
                        reason = "wcs_mismatch_requires_validated_reprojection"
            p = _normalized_psf(psf)
            if p is None or any(n % 2 == 0 for n in psf.shape) or not np.isfinite(psf).all():
                reason = "invalid_or_even_sized_psf"
            if reason:
                result["bands"][band] = {"status": "unavailable", "reason": reason}
                continue
            scale = 10 ** (-0.4 * (float(zp) - 25.0))
            bands[band] = (flux * scale, rms * scale, p)
            result["bands"][band] = {"status": "measured", "magzero": float(zp), "common_zero_point": 25.0}
        if document.band not in bands or len(bands) < 2:
            result["reason"] = "fewer_than_two_calibrated_aligned_bands_including_primary"
            return result
        widths = {band: psf_width(values[2]) for band, values in bands.items()}
        if any(value is None for value in widths.values()):
            result["reason"] = "psf_width_measurement_failed"
            return result
        target_fwhm = max(widths.values())
        kernels = {band: _gaussian_matching_kernel(width, target_fwhm)
                   for band, width in widths.items()}
        result["psf_matching"] = {"method": "gaussian_second_moment_width_no_deconvolution",
                                  "input_fwhm_px": widths, "target_fwhm_px": target_fwhm,
                                  "limitation": "Matches one PSF width moment, not the complete non-Gaussian PSF shape."}
        yy, xx = np.indices(document.image_shape)
        radius = np.hypot(xx-document.nucleus_xy[0], yy-document.nucleus_xy[1])
        sky = (radius >= 45) & (radius <= 65)
        # Mask detected neighbours in the sky aperture. This same sky is used in all bands.
        if "source_mask" in arrays:
            sky &= ~binary_dilation(np.asarray(arrays["source_mask"], bool), iterations=3)
        if sky.sum() < 100:
            result["reason"] = "insufficient_common_sky_pixels"
            return result
        masks = {"foreground": radius <= 4}
        if document.candidate_handoff_review:
            masks.update({e.candidate_id: np.asarray(arrays[e.mask_key], bool)
                          for e in document.candidate_handoff_review.entries if e.mask_key in arrays})
        original_candidate_masks = {key: value for key, value in masks.items() if key != "foreground"}
        aperture_growth = max(1, int(np.ceil(target_fwhm/2.0)))
        candidate_masks = {key: binary_dilation(value, iterations=aperture_growth)
                           for key, value in original_candidate_masks.items()}
        masks.update(candidate_masks)
        result["candidate_aperture_growth_px"] = aperture_growth
        candidate_union = (np.logical_or.reduce(list(candidate_masks.values()))
                           if candidate_masks else np.zeros(document.image_shape, bool))
        protected = binary_dilation(candidate_union, iterations=3)
        contaminant = np.asarray(arrays.get("source_mask", np.zeros(document.image_shape)), bool)
        result["native_psf_joint_template_photometry"] = _native_psf_joint_colour_measurement(
            document, arrays, bands, original_candidate_masks, contaminant
        )
        profile_exclude = protected | binary_dilation(contaminant, iterations=2)
        for band, (data, rms, _) in bands.items():
            kernel = kernels[band]
            matched = fftconvolve(data, kernel, mode="same")
            foreground_residual = _elliptical_foreground_residual(matched, document, profile_exclude)
            for key, mask in masks.items():
                if not mask.any():
                    continue
                flux, err = aperture_measurement(data, rms, kernel, mask, sky)
                raw_snr = flux/err if err > 0 else None
                raw_measured = bool(
                    flux > 0
                    and raw_snr is not None
                    and raw_snr >= config.colour_suggestive_min_band_snr
                )
                record = {"flux_zp25": flux, "noise_diagonal_native": err,
                          "snr_nominal": raw_snr,
                          "magnitude": float(25 - 2.5*np.log10(flux)) if raw_measured else None}
                result["apertures"].setdefault(key, {})[band] = record
            if foreground_residual is not None:
                for key, mask in candidate_masks.items():
                    raw_error = result["apertures"][key][band]["noise_diagonal_native"]
                    control_fluxes = []
                    for angle in np.arange(24.0, 360.0, 24.0):
                        control = _rotate_mask(mask, document.nucleus_xy, float(angle))
                        if control.sum() < max(3, int(0.8*mask.sum())):
                            continue
                        # Other candidate flux is deliberately allowed in controls:
                        # it inflates the empirical scatter instead of making the
                        # uncertainty unavailable around a populated ring.
                        blocked = contaminant
                        if np.mean(blocked[control]) > 0.15:
                            continue
                        control_fluxes.append(float(np.sum(foreground_residual[control])))
                    local_scatter = _robust_scatter(control_fluxes)
                    error = max(raw_error, local_scatter or 0.0)
                    record = _magnitude_record(
                        float(np.sum(foreground_residual[mask])), error,
                        min_snr=config.colour_suggestive_min_band_snr,
                    )
                    record.update({"diagonal_noise_with_common_psf": raw_error,
                                   "local_control_scatter": local_scatter,
                                   "local_control_count": len(control_fluxes),
                                   "local_controls_may_include_candidate_flux": True,
                                   "color_aperture_pixel_count": int(mask.sum()),
                                   "source_detection_mask_sha256": hashlib.sha256(
                                       original_candidate_masks[key].astype(np.uint8).tobytes()).hexdigest(),
                                   "foreground_method": "protected_fixed_geometry_elliptical_radial_profile"})
                    if len(control_fluxes) < config.colour_min_local_controls:
                        record["status"] = "insufficient_local_controls"
                        record["magnitude"] = record["magnitude_error"] = None
                    result["decontaminated_apertures"].setdefault(key, {})[band] = record
        for records in result["decontaminated_apertures"].values():
            finite_fluxes = [float(record["flux_zp25"]) for record in records.values()
                             if record.get("flux_zp25") is not None and np.isfinite(record["flux_zp25"])]
            signed_sum = float(np.sum(finite_fluxes)) if finite_fluxes else 0.0
            absolute_sum = float(np.sum(np.abs(finite_fluxes))) if finite_fluxes else 0.0
            for record in records.values():
                flux = record.get("flux_zp25")
                record["normalized_flux_by_signed_sum"] = (
                    float(flux/signed_sum) if flux is not None and abs(signed_sum) > 0 else None
                )
                record["normalized_flux_by_absolute_sum"] = (
                    float(flux/absolute_sum) if flux is not None and absolute_sum > 0 else None
                )
        for key, records in result["apertures"].items():
            for a, b in combinations(bands, 2):
                ra, rb = records[a], records[b]
                available = ra["magnitude"] is not None and rb["magnitude"] is not None
                result["colours"].setdefault(key, {})[f"{a}-{b}"] = {
                    "status": "measured_contaminated_aperture" if available else "low_snr_unknown",
                    "value_mag": ra["magnitude"]-rb["magnitude"] if available else None,
                    "error_mag_nominal": float(2.5/np.log(10)*np.hypot(1/ra["snr_nominal"], 1/rb["snr_nominal"])) if available else None}
        raw_for_relationship = {}
        for key, records in result["apertures"].items():
            raw_for_relationship[key] = {}
            for band, record in records.items():
                snr = record["snr_nominal"]
                raw_for_relationship[key][band] = {
                    "magnitude": record["magnitude"],
                    "magnitude_error": float(2.5/np.log(10)/snr) if record["magnitude"] is not None else None,
                    "snr": snr,
                }
        result["relationship_audit"] = _colour_relationship_audit(
            result["decontaminated_apertures"], raw_for_relationship, masks, config)
        joint = result.get("native_psf_joint_template_photometry", {})
        combined_rows = []
        for candidate_id, candidate_bands in joint.get("candidates", {}).items():
            for band, joint_record in candidate_bands.items():
                old_record = result["decontaminated_apertures"].get(
                    candidate_id, {}
                ).get(band, {})
                old_reliable = bool(
                    old_record.get("status") == "measured"
                    and old_record.get("snr") is not None
                    and old_record["snr"] >= config.colour_min_band_snr
                )
                variant_fluxes = np.asarray(
                    list((joint_record.get("variant_fluxes_zp25") or {}).values()),
                    float,
                )
                joint_snr = joint_record.get("snr_excluding_unknown_PSF_error")
                joint_reliable = bool(
                    joint_snr is not None
                    and np.isfinite(joint_snr)
                    and joint_snr >= config.colour_min_band_snr
                    and variant_fluxes.size >= 2
                    and np.all(variant_fluxes > 0)
                    and joint_record.get("template_cross_talk_ratio", np.inf) <= 0.5
                )
                mean_flux = float(np.mean(np.abs(variant_fluxes))) if variant_fluxes.size else 0.0
                method_fractional_range = (
                    float(np.ptp(variant_fluxes) / mean_flux)
                    if variant_fluxes.size >= 2 and mean_flux > 0 else None
                )
                method_sensitive = bool(
                    variant_fluxes.size >= 2
                    and (
                        np.any(variant_fluxes <= 0)
                        or (
                            method_fractional_range is not None
                            and method_fractional_range > 0.5
                        )
                    )
                )
                if method_sensitive:
                    status = "foreground_method_sensitive"
                elif old_reliable and joint_reliable:
                    status = "dual_method_positive_measurement"
                elif joint_reliable:
                    status = "joint_fit_rescue"
                elif old_reliable:
                    status = "aperture_only_reliable"
                else:
                    status = "unmeasurable"
                combined_rows.append({
                    "candidate": candidate_id,
                    "band": band,
                    "status": status,
                    "old_aperture_reliable": old_reliable,
                    "joint_fit_reliable": joint_reliable,
                    "foreground_method_sensitive": method_sensitive,
                    "foreground_method_fractional_flux_range": method_fractional_range,
                    "successful_joint_variant_count": int(variant_fluxes.size),
                })
        result["cross_method_observability_audit"] = {
            "policy": "complementary_not_voting_v1",
            "used_for_grading": False,
            "rows": combined_rows,
            "status_counts": {
                status: sum(row["status"] == status for row in combined_rows)
                for status in (
                    "dual_method_positive_measurement",
                    "joint_fit_rescue",
                    "aperture_only_reliable",
                    "foreground_method_sensitive",
                    "unmeasurable",
                )
            },
            "interpretation": (
                "Methods complement each other; they are not independent votes. "
                "Foreground-sensitive measurements remain unknown colour evidence."
            ),
        }
        result["status"] = "measured"
        result["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result


def attach_supplementary(document, arrays, image, config=None, output_dir=None):
    from .detector_crosscheck import measure_detector_crosscheck
    from .arc_ridge_consistency import measure_arc_ridge_consistency
    from .global_configuration import measure_global_configuration
    from .morphology_correspondence import (
        measure_morphology_correspondence,
        write_morphology_correspondence_diagnostic,
    )
    width = psf_width(image.psf)
    document.arc_chains, chains = measure_arc_chains(document, arrays, width)
    morphology = measure_morphology_correspondence(document, arrays)
    global_configuration = measure_global_configuration(document, arrays)
    arc_ridge = measure_arc_ridge_consistency(document, arrays)
    detector_crosscheck = measure_detector_crosscheck(document, arrays, config)
    document.supplementary_diagnostics = {
        **document.supplementary_diagnostics,
        "policy": "scientific_revision_v0320_measurement_only", "psf_fwhm_px": width,
        "psf_width_definition": "positive_psf_second_moment_gaussian_equivalent_not_measured_halfmaximum",
        "arc_chain_audit": chains,
        "morphology_correspondence": morphology,
        "global_configuration_audit": global_configuration,
        "arc_ridge_consistency": arc_ridge,
        "detector_crosscheck": detector_crosscheck,
        "signed_route_apertures": measure_signed_routes(arrays),
        "multiband": measure_colours(document, arrays, image.path, config),
        "origin_diagnosis": {"psf_artifact": "unknown", "intrinsic_morphology": "unknown",
                             "reason": "residual_connectivity_asymmetry_core_fraction_are_not_origin_tests"},
    }
    try:
        diagnostic = write_morphology_correspondence_diagnostic(
            document, arrays, morphology, output_dir
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        diagnostic = None
        morphology["diagnostic_write_status"] = "failed_without_scientific_effect"
        morphology["diagnostic_write_error_type"] = type(exc).__name__
    if diagnostic is not None:
        document.artifacts["morphology_correspondence_diagnostic"] = str(diagnostic)
    return document


def measure_signed_routes(arrays):
    """Whole searched apertures, including negative/subthreshold pixels.

    These are not search-corrected detections. Keep the data available rather
    than equating failure of three threshold layers with a nonexistent arc.
    """
    records = []
    for key in sorted(arrays):
        if not key.startswith("geometric_path_mask_"):
            continue
        mask = np.asarray(arrays[key], bool).copy()
        if "source_mask" in arrays:
            mask &= ~np.asarray(arrays["source_mask"], bool)
        residual, rms = arrays["residual"], arrays["rms"]
        mask &= np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
        if not mask.any():
            continue
        flux = float(np.sum(residual[mask]))
        noise = float(np.sqrt(np.sum(rms[mask]**2)))
        records.append({"mask_key": key, "pixel_count": int(mask.sum()),
            "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
            "signed_flux": flux, "nominal_snr_diagonal": flux/noise,
            "negative_pixel_fraction": float(np.mean(residual[mask] < 0)),
            "above_2sigma_fraction": float(np.mean(residual[mask]/rms[mask] >= 2)),
            "status": "diagnostic_not_calibrated_detection",
            "limitations": ["Search trials, native pixel covariance and foreground uncertainty are not calibrated.",
                            "A full ellipse can dilute a partial arc; low mean is not a rejection."]})
    return records
