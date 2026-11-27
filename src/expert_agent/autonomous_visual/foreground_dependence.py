"""Matched VIS measurements for checking dependence on a saved subtraction."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def measure_foreground_dependence(context, atom_ids, union):
    arrays = context['arrays']
    planes = {name: np.asarray(arrays[key], dtype=float) for name, key in (
        ('raw', 'data'), ('foreground', 'model'), ('residual', 'residual'),
    )}
    rms = np.asarray(arrays['rms'], dtype=float)
    valid = context['domain'] & np.isfinite(rms) & (rms > 0)
    for plane in planes.values():
        valid &= np.isfinite(plane)
    psf = float(context['psf'])
    if not np.isfinite(psf) or psf <= 0:
        raise ValueError('Positive measured PSF required')

    # The independent variable is the control band. The support and the weights
    # within each band stay identical across the three dependent planes.
    def measure(support):
        distance = distance_transform_edt(~support) / psf
        usable = support & valid
        support_pixels = int(support.sum())
        usable_pixels = int(usable.sum())
        controls = []
        for lower, upper in ((1, 2), (2, 3)):
            band = (distance >= lower) & (distance < upper)
            control = band & valid & ~context['full']
            count = int(control.sum())
            comparison = dict(
                distance_psf=[lower, upper], grid_control_pixels=int(band.sum()),
                valid_control_pixels=count, contrasts=None,
                nominal_diagonal_noise=None, subtraction_closure=None,
            )
            if usable_pixels == 0 or count < 10:
                reason = 'no_valid_support' if usable_pixels == 0 else 'insufficient_control_pixels'
                comparison.update(status='unavailable', reason=reason)
            else:
                contrasts = {name: float(plane[usable].mean() - plane[control].mean())
                             for name, plane in planes.items()}
                nominal_noise = np.sqrt(np.sum((rms[usable] / usable_pixels) ** 2)
                                        + np.sum((rms[control] / count) ** 2))
                comparison.update(status='measured', contrasts=contrasts,
                                  nominal_diagonal_noise=float(nominal_noise),
                                  subtraction_closure=contrasts['raw'] - contrasts['foreground'] - contrasts['residual'])
            controls.append(comparison)
        return dict(support_pixels=support_pixels, valid_support_pixels=usable_pixels,
                    controls=controls)

    members = [dict(atom_id=atom_id, **measure(context['masks'][atom_id])) for atom_id in atom_ids]
    pooled = members[0].copy() if len(members) == 1 else measure(union)
    pooled.pop('atom_id', None)
    records = [pooled, *members]
    measured = [control['status'] == 'measured' for row in records for control in row['controls']]
    complete = all(measured) and all(row['support_pixels'] == row['valid_support_pixels'] for row in records)
    status = 'measured' if complete else 'partial' if any(measured) else 'unavailable'
    return dict(
        status=status, union=pooled, members=members, psf_fwhm_px=psf,
        method='Exact support mean minus local control mean on matched valid VIS pixels',
        control_definition='Two PSF-scaled distance bands outside all observed atom masks. At least 10 valid control pixels per band.',
        contrast_unit='input VIS array units', foreground_systematic_error='not_calibrated',
        pixel_covariance_included=False, independent_evidence_count=1,
        not_negative_evidence=status != 'measured',
        limitations=[
            'Raw, saved foreground and residual use the same exposure. Compare signs and sensitivity by member and by control band.',
            'The controls can contain unsegmented emission or foreground gradients. A residual contrast does not establish source identity.',
            'Nominal diagonal noise omits pixel covariance and foreground-fit uncertainty. No foreground or lens model is refit.',
        ],
    )
