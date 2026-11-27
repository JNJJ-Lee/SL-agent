"""Read-only, PSF-scale alternative partitions and same-exposure angular profiles."""
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
from scipy import ndimage

from .algorithms import mask_sha, publish_union


def _partition(support, smooth, psf):
    """Flood a measured connected component from PSF-separated smoothed maxima."""
    surface = np.where(support, smooth, -np.inf)
    peaks = support & (surface == ndimage.maximum_filter(surface, size=3, mode='constant', cval=-np.inf))
    plateaus, count = ndimage.label(peaks, structure=np.ones((3, 3)))
    seeds = []
    for index in range(1, count + 1):
        plateau = np.argwhere(plateaus == index)
        middle = plateau.mean(axis=0)
        y, x = plateau[np.argmin(((plateau - middle)**2).sum(axis=1))]
        seeds.append((float(smooth[y, x]), int(y), int(x)))
    accepted = []
    for height, y, x in sorted(seeds, key=lambda point: (-point[0], point[1], point[2])):
        if all((x-sx)**2 + (y-sy)**2 >= psf**2 for _, sy, sx in accepted):
            accepted.append((height, y, x))
    labels = np.zeros(support.shape, dtype=int)
    queue = []
    for number, (height, y, x) in enumerate(accepted, 1):
        labels[y, x] = number
        heappush(queue, (-height, 0, number, y, x))
    h, w = support.shape
    while queue:
        level, distance, number, y, x = heappop(queue)
        if labels[y, x] not in (0, number):
            continue
        labels[y, x] = number
        for dy, dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            yy, xx = y+dy, x+dx
            if 0 <= yy < h and 0 <= xx < w and support[yy, xx] and not labels[yy, xx]:
                heappush(queue, (max(level, -smooth[yy, xx]), distance + 1, number, yy, xx))
        # Each assigned pixel must expand just once, even when several paths tie.
        labels[y, x] = -number
    return [(abs(labels) == i, [x, y]) for i, (_, y, x) in enumerate(accepted, 1)]


def _annular(context, union, valid, planes):
    y, x = np.indices(union.shape)
    cx, cy = context['center']
    radius = np.hypot(x-cx, y-cy)
    angle = np.mod(np.arctan2(y-cy, x-cx), 2*np.pi)
    r0 = float(np.median(radius[union]))
    half = float(context['psf']) / 2
    annulus = abs(radius-r0) <= half
    inner, outer = (radius >= max(0, r0-3*half)) & (radius < r0-half), (radius > r0+half) & (radius <= r0+3*half)
    sectors = []
    for i in range(8):
        wedge = (angle >= i*np.pi/4) & (angle < (i+1)*np.pi/4)
        bands = {}
        for key, band in [('inner', inner), ('on', annulus), ('outer', outer)]:
            area = band & wedge
            measured = area & valid
            bands[key] = dict(valid_pixels=int(measured.sum()), grid_pixels=int(area.sum()),
                              atom_pixels=int((measured & union).sum()),
                              means={k: float(p[measured].mean()) if measured.any() else None for k, p in planes.items()})
        sectors.append(dict(angle_deg=[45*i, 45*(i+1)], bands=bands))
    return dict(center_xy=[float(cx),float(cy)], radius_px=r0, half_width_px=half, sectors=sectors,
                method='Full-angle radial bands at median selected pixel radius. Inner/on/outer bands use all valid pixels including other light. Position angle measured from +x toward +y.')


def measure_regional_morphology(context, atom_ids, directory):
    if not atom_ids or len(set(atom_ids)) != len(atom_ids) or any(a not in context['masks'] for a in atom_ids):
        raise ValueError('Distinct registered atoms required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    psf = float(context['psf'])
    if not np.isfinite(psf) or psf <= 0:
        raise ValueError('Valid positive native PSF scale required')
    arrays = context['arrays']
    planes = {name: np.asarray(arrays[key], dtype=float) for name, key in
              [('raw','data'),('residual','residual'),('foreground','model'),('rms','rms')]}
    valid = context['domain'] & (planes['rms'] > 0)
    for p in planes.values():
        valid &= np.isfinite(p)
    sigma = psf / np.sqrt(8*np.log(2))
    weight = ndimage.gaussian_filter(valid.astype(float), sigma, mode='constant')
    smooth = {key: np.divide(ndimage.gaussian_filter(np.where(valid, planes[key], 0.), sigma, mode='constant'),
                             weight, out=np.zeros_like(weight), where=weight>0) for key in ('raw','residual')}
    members = []
    for atom in atom_ids:
        support = context['masks'][atom]
        components, count = ndimage.label(support & valid, structure=np.ones((3,3)))
        partitions = {}
        for key in smooth:
            parts = []
            for component in range(1, count+1):
                component_mask = components == component
                # Rounding only suppresses machine-epsilon variations on flat plateaus.
                local_scale = max(float(abs(smooth[key][component_mask]).max()), np.finfo(float).tiny)
                flat_stable = np.round(smooth[key]/local_scale, decimals=13)
                for pixels, peak in _partition(component_mask, flat_stable, psf):
                    identifier = mask_sha(pixels)
                    path = directory / (identifier+'.npz')
                    if not path.exists():
                        try:
                            publish_union(path, pixels)
                        except FileExistsError:
                            pass
                    with np.load(path, allow_pickle=False) as saved:
                        if not np.array_equal(saved['mask'], pixels):
                            raise ValueError('Recorded child mask does not match native support')
                    parts.append(dict(mask_sha256=identifier, pixels=int(pixels.sum()), peak_xy=peak,
                                      plane_means={k:float(p[pixels].mean()) for k,p in planes.items()}))
            partitions[key] = dict(parts=parts, measured_pixels=sum(p['pixels'] for p in parts))
        members.append(dict(atom_id=atom, parent_pixels=int(support.sum()), missing_pixels=int((support & ~valid).sum()),
                            partitions=partitions))
    union = np.logical_or.reduce([context['masks'][a] for a in atom_ids])
    status = 'measured' if all(m['missing_pixels'] == 0 for m in members) else 'partial' if (union & valid).any() else 'unavailable'
    return dict(status=status, atom_ids=list(atom_ids), members=members, parent_geometry_modified=False,
                annular_comparison=_annular(context, union, valid, planes), psf_fwhm_px=psf,
                method='Gaussian smoothing at recorded PSF scale, eight-connected flooding per parent with maxima at least one FWHM apart in each connected component. Raw and residual give separate candidate partitions.',
                limitations=['Same exposure. Partition maxima may reflect foreground gradients, noise, boundary clipping or knots in one image.',
                             'These child masks are alternative pixel measurements; the original parent remains in the system registry. Angular profiles use one foreground center and one radial scale.'])
