"""Offline comparison of global and local contrast boundaries.

No training, annotation access, source merging, or lens classification occurs here.
The original support is partitioned into body and uncertain wings, never deleted.
"""
from __future__ import annotations

import heapq
import numpy as np
from scipy import ndimage as ndi

CONNECTIVITY = np.ones((3, 3), np.uint8)
NEIGHBOURS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def unmerged_peak_basins(signal, support, psf):
    """Deterministic maximin flood from PSF separated maxima; no saddle union."""
    radius = max(1, int(np.ceil(.75 * psf)))
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    # Peak suppression must not cross disconnected support components: a bright
    # neighbour across a gap cannot take the only seed from a faint component.
    parents, _ = ndi.label(support, CONNECTIVITY)
    maxima = np.zeros_like(support)
    for label, cut in enumerate(ndi.find_objects(parents), 1):
        component = parents[cut] == label
        inside = np.where(component, signal[cut], -np.inf)
        maxima[cut] |= component & (inside == ndi.maximum_filter(
            inside, footprint=x*x+y*y <= radius*radius, mode='constant', cval=-np.inf))
    plateaus, count = ndi.label(maxima, CONNECTIVITY)
    seeds = []
    for label in range(1, count+1):
        yy, xx = np.where(plateaus == label)
        index = np.argmax(signal[yy, xx])
        seeds.append((float(signal[yy[index], xx[index]]), int(yy[index]), int(xx[index])))
    seeds.sort(key=lambda row: (-row[0], row[1], row[2]))
    owner = np.zeros(support.shape, np.int32)
    capacity = np.full(support.shape, -np.inf)
    distance = np.full(support.shape, np.iinfo(np.int32).max, np.int32)
    fixed = np.zeros(support.shape, bool)
    queue = []
    for label, (peak, y, x) in enumerate(seeds, 1):
        owner[y, x] = label
        capacity[y, x] = peak
        distance[y, x] = 0
        fixed[y, x] = True
        heapq.heappush(queue, (-peak, 0, label, y, x))
    height, width = support.shape
    while queue:
        neg, dist, label, y, x = heapq.heappop(queue)
        cap = -neg
        if owner[y, x] != label or capacity[y, x] != cap or distance[y, x] != dist:
            continue
        for dy, dx in NEIGHBOURS:
            ny, nx = y+dy, x+dx
            if not (0 <= ny < height and 0 <= nx < width and support[ny, nx]) or fixed[ny, nx]:
                continue
            value, steps = min(cap, float(signal[ny, nx])), dist+1
            better_tie = steps < distance[ny, nx] or (steps == distance[ny, nx] and label < owner[ny, nx])
            if value > capacity[ny, nx] or (value == capacity[ny, nx] and better_tie):
                owner[ny, nx], capacity[ny, nx], distance[ny, nx] = label, value, steps
                heapq.heappush(queue, (-value, steps, label, ny, nx))
    if not np.array_equal(owner > 0, support):
        raise RuntimeError('Every support component must receive a peak basin')
    return owner, seeds


def _background(values):
    values = np.asarray(values)
    if len(values) < 20:
        return dict(status='unavailable', count=int(len(values)), median=None, robust_sigma=None)
    median = float(np.median(values))
    return dict(status='measured', count=int(len(values)), median=median,
                robust_sigma=float(1.4826*np.median(np.abs(values-median))))


def relative_boundaries(residual, rms, support, psf_fwhm, fractions=(.1, .2, .35)):
    """Compare B+f(P-B) using shared or peak-local references on identical input.

    Smooth residual/RMS on the full scientific frame before any display crop.
    RMS normalizes heteroscedastic noise; smoothed values are not calibrated SNR.
    Global P is the 90th percentile of local robust peak references, avoiding
    dependence on the amount of faint support surrounding a source.
    """
    residual, rms, raw = np.asarray(residual, float), np.asarray(rms, float), np.asarray(support)
    if residual.ndim != 2 or rms.shape != residual.shape or raw.shape != residual.shape:
        raise ValueError('Matching two-dimensional arrays required')
    if not np.isfinite(residual).all() or not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError('Finite residual and positive RMS required')
    if not np.isin(raw, (0, 1)).all() or not np.isfinite(psf_fwhm) or psf_fwhm <= 0:
        raise ValueError('Binary support and positive PSF required')
    fractions = tuple(float(f) for f in fractions)
    if not fractions or not all(np.isfinite(f) and 0 < f < 1 for f in fractions):
        raise ValueError('Relative fractions must lie between zero and one')
    support = raw.astype(bool)
    sigma = max(.5, .5*psf_fwhm/2.355)
    signal = ndi.gaussian_filter(residual/rms, sigma=sigma, mode='reflect')
    basins, seeds = unmerged_peak_basins(signal, support, psf_fwhm)
    distance_to_support = ndi.distance_transform_edt(~support)
    controls = (~support) & (distance_to_support >= psf_fwhm)
    global_background = _background(signal[controls])
    rows = []
    for label, (_, y, x) in enumerate(seeds, 1):
        basin = basins == label
        radius = max(1., .5*psf_fwhm)
        y0, y1 = max(0, int(y-radius)), min(signal.shape[0], int(y+radius)+2)
        x0, x1 = max(0, int(x-radius)), min(signal.shape[1], int(x+radius)+2)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        near_peak = basin[y0:y1, x0:x1] & ((yy-y)**2+(xx-x)**2 <= radius**2)
        peak = float(np.quantile(signal[y0:y1, x0:x1][near_peak], .9))
        distance = ndi.distance_transform_edt(~basin)
        local = _background(signal[controls & (distance <= 3*psf_fwhm)])
        if local['status'] == 'unavailable' and global_background['status'] == 'measured':
            local = dict(global_background, status='fallback_global', local_control_count=local['count'])
        rows.append(dict(label=label, seed_xy=[x, y], peak_reference=peak, background=local))
    global_peak = float(np.quantile([row['peak_reference'] for row in rows], .9)) if rows else None
    levels = {}
    for fraction in fractions:
        global_body, local_body = np.zeros_like(support), np.zeros_like(support)
        global_level = None
        if global_peak is not None and global_background['median'] is not None and global_peak > global_background['median']:
            background = global_background['median']
            global_level = background+fraction*(global_peak-background)
            global_body = support & (signal > global_level)
        local_levels = []
        for row in rows:
            background, peak = row['background']['median'], row['peak_reference']
            level = None
            if background is not None and peak > background:
                level = background+fraction*(peak-background)
                local_body |= (basins == row['label']) & (signal > level)
            local_levels.append(dict(label=row['label'], level=level))
        levels[str(fraction)] = dict(global_body=global_body, local_body=local_body,
            global_uncertain=support & ~global_body, local_uncertain=support & ~local_body,
            global_level=global_level, local_levels=local_levels)
    return dict(schema='relative_structure_boundaries_trial_v1', signal=signal, basins=basins,
                peaks=rows, global_background=global_background, global_peak_reference=global_peak,
                smoothing_sigma_px=sigma, levels=levels, inference_reads_human_masks=False,
                physical_identity='unresolved', merges_enabled=False)
