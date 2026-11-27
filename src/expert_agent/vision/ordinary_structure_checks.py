"""Observed polar geometry and radial Fourier phase comparisons.

These are scoped descriptors, not an intrinsic-ring/spiral classifier. No
deprojection or mass/source reconstruction is done. Both a lens arc and an
ordinary galaxy can match these shapes. All measurements share the exposure.
Method context: Davis et al. 2012, doi:10.1088/0067-0049/199/2/33;
this local comparison is not an implementation of their full 2DFFT pipeline.
"""
import math
import numpy as np
from scipy.ndimage import map_coordinates

VERSION = 'ordinary_polar_comparison_20261103_v1'
METHOD_SOURCE = 'https://arxiv.org/abs/1202.4780'


def _scope(mask, center, psf):
    mask = np.asarray(mask, bool)
    center = np.asarray(center, float)
    if mask.ndim != 2 or center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('2D observed mask and finite centre [x,y] required')
    if not np.isfinite(psf) or psf <= 0:
        raise ValueError('Positive PSF FWHM in pixels required')
    pixels = np.argwhere(mask)[:, ::-1].astype(float)
    offset = pixels - center
    return mask, center, pixels, np.linalg.norm(offset, axis=1), np.arctan2(offset[:, 1], offset[:, 0])


def polar_shape_comparison(mask, center, psf):
    mask, center, pixels, radius, theta = _scope(mask, center, psf)
    result = dict(version=VERSION, status='insufficient_geometric_scope',
                  measured_pixels=len(pixels), models={}, lens_origin_certified=False,
                  intrinsic_ring_excluded=False, spiral_identity_certified=False,
                  not_a_global_rejection=True, source=METHOD_SOURCE,
                  measured_length_in_gaps_added=0,
                  limitation='Projected observed pixels only; neither geometric fit certifies physical origin.')
    usable = radius > 0
    radius, theta = radius[usable], theta[usable] % (2 * np.pi)
    if len(radius) < 3:
        return result
    order = np.argsort(theta); theta, radius = theta[order], radius[order]
    gaps = np.diff(np.r_[theta, theta[0] + 2 * np.pi])
    start = theta[(int(np.argmax(gaps)) + 1) % len(theta)]
    theta = (theta - start) % (2 * np.pi)
    if np.unique(theta).size < 3:
        return result
    # Equal angular bins avoid treating thick pixel columns as repeated votes.
    bins = max(3, int(np.ceil(2 * np.pi * np.median(radius) / psf)))
    ids = np.floor(theta / (2 * np.pi) * bins).astype(int)
    t = np.array([np.median(theta[ids == b]) for b in np.unique(ids)])
    r = np.array([np.median(radius[ids == b]) for b in np.unique(ids)])
    if len(r) < 3:
        return result
    fits = [('constant_radius', np.ones((len(r), 1)), r, False),
            ('log_spiral', np.column_stack([np.ones(len(r)), t]), np.log(r), True),
            ('elliptical_radial_harmonic', np.column_stack([np.ones(len(r)), np.cos(2*t), np.sin(2*t)]), r, False)]
    for name, design, target, logarithmic in fits:
        coef, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
        if rank < design.shape[1]:
            result['models'][name] = dict(status='rank_deficient', radial_rms_psf=None)
            continue
        predicted = design @ coef
        if logarithmic:
            predicted = np.exp(predicted)
        result['models'][name] = dict(status='measured', radial_rms_psf=float(np.sqrt(np.mean((r-predicted)**2))/psf),
                                      parameters=coef.tolist(), fitted_parameters=len(coef),
                                      condition_number=float(singular[0]/singular[-1]))
    spiral = result['models']['log_spiral']
    if spiral['status'] == 'measured':
        spiral['log_radius_slope_per_rad'] = spiral['parameters'][1]
        spiral['apparent_pitch_angle_deg'] = float(np.degrees(np.arctan(spiral['parameters'][1])))
        spiral['deprojected'] = False
    result.update(status='measured', angular_bins_measured=len(r),
                  observed_angular_span_deg=float(np.degrees(t.max()-t.min())))
    return result


def _phase_fit(radii, coefficients, dc, candidate_radius, candidate_theta, order):
    radius = np.asarray(radii, float); c = np.asarray(coefficients, complex)
    dc = np.asarray(dc, float); amplitude = abs(c)
    result = dict(status='insufficient_radial_scope', phase_winding_gain=None,
                  radial_winding_amplitude_rad=None, candidate_phase_alignment=None,
                  harmonic_strength=None, physical_origin_certified=False)
    # Floating-point zero, not a selected astrophysical detection threshold.
    valid = (amplitude > np.finfo(float).eps * np.maximum(dc, np.finfo(float).tiny)) & np.isfinite(amplitude)
    if valid.sum() < 3:
        return result
    x = np.log(radius[valid]); phase = np.unwrap(np.angle(c[valid])); weight = amplitude[valid]**2
    weight /= weight.max()
    design = np.column_stack([np.ones(len(x)), x]); root = np.sqrt(weight)
    coef, _, rank, _ = np.linalg.lstsq(design*root[:, None], phase*root, rcond=None)
    if rank != 2:
        return result
    fitted = design @ coef; mean = np.average(phase, weights=weight)
    constant_error = float(np.average((phase-mean)**2, weights=weight))
    winding_error = float(np.average((phase-fitted)**2, weights=weight))
    gain = 0. if constant_error <= np.finfo(float).eps else max(0., 1-winding_error/constant_error)
    good = candidate_radius > 0
    alignment = None
    if good.any():
        expected = coef[0] + coef[1]*np.log(candidate_radius[good])
        alignment = float(np.mean(np.cos(order*candidate_theta[good]+expected)))
    result.update(status='measured', phase_winding_gain=float(gain), phase_slope_per_log_radius=float(coef[1]),
                  phase_residual_rms_rad=math.sqrt(winding_error), constant_phase_rms_rad=math.sqrt(constant_error),
                  radial_winding_amplitude_rad=float(abs(coef[1])*(x.max()-x.min())),
                  candidate_phase_alignment=alignment, harmonic_strength=float(amplitude.sum()/max(dc.sum(), np.finfo(float).tiny)),
                  radii_used_px=radius[valid].tolist(), no_empirical_detection_threshold_applied=True)
    return result


def foreground_pattern_comparison(mask, context):
    mask, center, pixels, radius, theta = _scope(mask, context['center'], context['psf'])
    arrays = context['arrays']; psf = float(context['psf'])
    full = np.asarray(context['full'], bool)
    if mask.shape != full.shape or np.any(mask & ~full):
        raise ValueError('Candidate must be contained in full observations')
    planes = dict(raw=np.asarray(arrays['data'], float), foreground=np.asarray(arrays['model'], float),
                  residual=np.asarray(arrays['residual'], float))
    rms = np.asarray(arrays['rms'], float)
    if any(a.shape != mask.shape for a in [*planes.values(), rms]):
        raise ValueError('Aligned scientific arrays required')
    radii = np.arange(psf, (float(radius.max())+psf) if len(radius) else psf, psf)
    samples = {name:[] for name in planes}; used=[]; coefficients={name:[] for name in planes}; dc={name:[] for name in planes}
    # Complete annuli: boundary/missing pixels remain explicitly unavailable.
    for r in radii:
        n = max(8, int(np.ceil(2*np.pi*r/psf)))
        angles = np.arange(n)*2*np.pi/n
        xy = center[:,None] + r*np.array([np.cos(angles), np.sin(angles)])
        if not ((xy[0]>=0)&(xy[0]<=mask.shape[1]-1)&(xy[1]>=0)&(xy[1]<=mask.shape[0]-1)).all():
            continue
        values = {name:map_coordinates(a, xy[::-1], order=1, mode='constant', cval=np.nan, prefilter=False) for name,a in planes.items()}
        noise = map_coordinates(rms, xy[::-1], order=1, mode='constant', cval=np.nan, prefilter=False)
        if not np.isfinite(noise).all() or np.any(noise<=0) or not all(np.isfinite(v).all() for v in values.values()):
            continue
        used.append(r)
        for name, v in values.items():
            centered = v-v.mean(); c = complex(np.mean(centered*np.exp(-2j*angles)))
            coefficients[name].append(c); dc[name].append(float(np.mean(abs(v))))
            samples[name].append(dict(radius_px=float(r),real=float(c.real),imag=float(c.imag),
                                      azimuth_samples=n,absolute_mean=float(np.mean(abs(v)))))
    result = dict(version=VERSION, source=METHOD_SOURCE, annuli_requested=len(radii), annuli_measured=len(used),
                  harmonic_order=2, radial_step_psf=1., deprojected=False, physical_origin_certified=False,
                  measurements_are_independent_votes=False, not_a_global_rejection=True,
                  limitation='Projected phase trend only; lens structures, disk twists, blends and noise can imitate winding. No significance or intrinsic-spiral certification.')
    for name in planes:
        result[name]=dict(_phase_fit(used,coefficients[name],dc[name],radius,theta,2),samples=samples[name])
    return result
