"""A consistent raw-light centre proposal conditioned on learned fit support."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter
from .learned_foreground import probability_map


def refine_center(prep, model, config):
    if prep.human_foreground_seed is not None or 'human_foreground_override' in prep.flags:
        raise ValueError('Autonomous centre refinement must not consume human geometry')
    data, rms = prep.image.data, prep.image.rms
    p = probability_map(model, data, rms, prep.center_selection['selected_centroid_xy'],
                    prep.segmentation, prep.center_selection.get('selected_sep_label'), prep.fit_mask)
    valid = np.isfinite(data) & np.isfinite(rms) & (rms > 0)
    snr = np.divide(data, rms, out=np.zeros_like(data), where=valid)
    score = gaussian_filter(np.maximum(snr, 0) * p, 1)
    yy, xx = np.indices(data.shape)
    rx, ry = prep.center_selection.get('reference_xy', [data.shape[1]/2, data.shape[0]/2])
    allowed = (np.hypot(xx-rx, yy-ry) <= config.center_max_offset_px) & valid
    if not allowed.any():
        return prep, dict(changed=False, reason='no_valid_central_pixels')
    py, px = np.unravel_index(np.argmax(np.where(allowed, score, -np.inf)), score.shape)
    local = (np.hypot(xx-px, yy-py) <= 2) & allowed
    w = np.maximum(snr, 0) * p * local
    if w.sum() <= 0:
        return prep, dict(changed=False, reason='no_positive_light_support')
    cx, cy = float((w*xx).sum()/w.sum()), float((w*yy).sum()/w.sum())
    old = prep.center_selection['selected_centroid_xy']
    shift = float(np.hypot(cx-old[0], cy-old[1]))
    selection = dict(prep.center_selection)
    selection['before_learned_center_repair'] = list(old)
    selection.update(selected_centroid_xy=[cx, cy], selected_xy=[px, py],
                     selected_sep_label=int(prep.segmentation[py, px]),
                     selection_basis='raw_positive_light_times_learned_support_within_original_central_prior')
    region = np.hypot(xx-cx, yy-cy) < config.near_core_radius_px
    wt = np.where(valid, np.maximum(data, 0), 0) * p * region
    normal = max(wt.sum(), 1e-12)
    dx, dy = xx-cx, yy-cy
    cov = np.array([[(wt*dx*dx).sum(), (wt*dx*dy).sum()],
                    [(wt*dx*dy).sum(), (wt*dy*dy).sum()]]) / normal
    values, vectors = np.linalg.eigh(cov)
    axis = float(np.sqrt(max(values[1], 1e-9)/max(values[0], 1e-9)))
    pa = float(np.degrees(np.arctan2(vectors[1,1], vectors[0,1])) % 180)
    audit = dict(changed=True, original_xy=old, proposed_xy=[cx, cy], shift_px=shift,
                 human_geometry_used=False, target_identity_certified=False,
                 large_target_shift=shift > config.near_core_radius_px,
                 policy='consistent_light_support_prior')
    selection['learned_center_refinement'] = audit
    return replace(prep, center_selection=selection, nucleus_yx=(py, px),
                   foreground_axis_ratio=axis, foreground_ellipticity=float(np.clip(1-1/axis, .05, .7)),
                   foreground_position_angle_deg=pa), audit
