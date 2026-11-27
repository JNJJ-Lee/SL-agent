"""Describe coverage and signed residuals, including fit-excluded pixels.

These are measurement diagnostics, NOT pixel truth, lens evidence, automatic
mask edits, scientific acceptance or grade vetoes. All arms use the caller's
fixed centre and same analysis aperture when compared.
"""
from __future__ import annotations
import numpy as np


def audit_foreground_regions(prep, *, center_xy, inner_px=6.5, outer_px=25.0):
    from scipy import ndimage
    yy, xx = np.indices(prep.image.data.shape)
    radius = np.hypot(xx - float(center_xy[0]), yy - float(center_xy[1]))
    finite = np.isfinite(prep.residual) & np.isfinite(prep.image.rms) & (prep.image.rms > 0)
    annulus = finite & (radius > inner_px) & (radius <= outer_px)
    protection = (np.ones_like(prep.residual) if prep.source_protection_weight is None
                  else np.asarray(prep.source_protection_weight))
    source_mask = np.asarray(prep.source_mask, bool); fit_mask = np.asarray(prep.fit_mask, bool)
    normalized = np.divide(prep.residual, prep.image.rms, out=np.zeros_like(prep.residual), where=finite)
    regions = {'full_annulus': annulus, 'detectable_annulus': annulus & ~source_mask,
               'fit_excluded_annulus': annulus & (fit_mask | (protection <= 0)),
               'source_protected_annulus': annulus & (protection <= 0),
               'detection_vetoed_annulus': annulus & source_mask}
    result = {}
    for name, mask in regions.items():
        values = normalized[mask]; negative = mask & (normalized < -3.)
        labels, count = ndimage.label(negative); sizes = np.bincount(labels.ravel())[1:]
        result[name] = {'pixels': int(mask.sum()), 'median_input_rms': float(np.median(values)) if values.size else None,
            'negative_below_3_rms': int(negative.sum()), 'positive_above_3_rms': int(np.count_nonzero(values > 3.)),
            'largest_negative_3_rms_component': int(sizes.max()) if count else 0}
    return {'center_xy': list(map(float, center_xy)), 'inner_px': float(inner_px), 'outer_px': float(outer_px),
            'regions': result, 'includes_fit_excluded_pixels': True,
            'does_not_certify_arc_flux_or_foreground_identity': True, 'changes_masks_or_grades': False}
