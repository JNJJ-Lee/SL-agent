"""Raw-image fit-support inference. No annotation or catalogue readers live here."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import expit

FEATURES = (
    'log_snr', 'smooth1_snr', 'smooth2_snr', 'smooth4_snr', 'smooth8_snr',
    'detail1_4', 'detail2_8', 'radial_log', 'radial_squared', 'absolute_dx',
    'absolute_dy', 'centrosymmetric_snr', 'asymmetry_snr', 'selected_SEP',
    'pre_fit_excluded',
)


def features(data, rms, center, segmentation, selected_label, fit_mask):
    yy, xx = np.indices(data.shape)
    cx, cy = center
    smooth = {s: ndimage.gaussian_filter(data, float(s)) for s in (1, 2, 4, 8)}
    def snr(v):
        return np.arcsinh(np.clip(v / np.maximum(rms, 1e-12), -100, 100) / 3)
    radius = np.hypot(xx - cx, yy - cy)
    reflected = ndimage.map_coordinates(data, [2 * cy - yy, 2 * cx - xx], order=1, mode='nearest')
    values = [snr(data), *(snr(smooth[s]) for s in (1, 2, 4, 8)),
              snr(smooth[1] - smooth[4]), snr(smooth[2] - smooth[8]),
              np.log1p(radius / 3), np.minimum((radius / 20) ** 2, 25),
              np.minimum(np.abs(xx - cx) / 20, 5), np.minimum(np.abs(yy - cy) / 20, 5),
              snr(reflected), snr(data - reflected),
              (segmentation == selected_label).astype(float), np.asarray(fit_mask, float)]
    return np.stack(values, axis=-1).astype(np.float32)


def predict(model, x):
    if tuple(model['feature_names']) != FEATURES:
        raise ValueError('Foreground model feature order mismatch')
    x = np.clip((np.asarray(x, float) - np.asarray(model['mean'])) / np.asarray(model['scale']),
                -model['standardized_clip'], model['standardized_clip'])
    p = model['parameters']
    if model['kind'] == 'balanced_linear':
        return expit(np.asarray(p['beta'])[0] + x @ np.asarray(p['beta'])[1:])
    if model['kind'] != 'balanced_mlp16':
        raise ValueError('Unsupported foreground model kind')
    return expit(np.tanh(x @ np.asarray(p['hidden_weights']) + p['hidden_bias'])
                 @ np.asarray(p['output_weights']) + p['output_bias'])


def load_model(path):
    payload = Path(path).read_bytes()
    model = json.loads(payload.decode('utf-8-sig'))
    if model.get('inference_uses_human_masks', True):
        raise ValueError('Model does not declare annotation-free inference')
    if not 0 < model['threshold'] < 1:
        raise ValueError('Invalid foreground support threshold')
    return model, hashlib.sha256(payload).hexdigest()


def probability_map(model, data, rms, center, segmentation, selected_label, fit_mask, return_audit=False):
    if model.get('kind') in ('display_conditioned_residual', 'display_conditioned_support'):
        from .display_support import probability_map as display_probability
        return display_probability(model, data, rms, center, segmentation, selected_label, fit_mask,return_audit=return_audit)
    x = features(data, rms, center, segmentation, selected_label, fit_mask)
    probability=predict(model, x.reshape(-1, len(FEATURES))).reshape(data.shape)
    return (probability,{}) if return_audit else probability


def apply_support(prep, config, model, base, audit, model_sha256=None):
    if prep.human_foreground_seed is not None or 'human_foreground_override' in prep.flags:
        raise ValueError('Autonomous learned support must not consume a human override')
    for field in ('band', 'input_format'):
        if field in model and getattr(prep.image, field, None) != model[field]:
            raise ValueError('Foreground model input domain mismatch: ' + field)
    prob, display_audit = probability_map(model, prep.image.data, prep.image.rms,
                 prep.center_selection['selected_centroid_xy'], prep.segmentation,
                 prep.center_selection.get('selected_sep_label'), prep.fit_mask,return_audit=True)
    yy, xx = np.indices(prob.shape)
    cx, cy = prep.center_selection['selected_centroid_xy']
    local = np.hypot(xx - cx, yy - cy) < config.ring_outer_px * config.source_boundary_sky_start_scale
    selected = prob >= model['threshold']
    calibrated = np.clip(.5 + (prob - model['threshold']) / (2 * (1 - model['threshold'])), .5, 1)
    weight = base.copy()
    weight[local] = np.where(selected[local], calibrated[local], 0.)
    # The old segmentation is an input feature, not an irrevocable veto. In a
    # blend it can assign true foreground light to a different SEP label.
    finite = np.isfinite(prep.image.data) & np.isfinite(prep.image.rms) & (prep.image.rms > 0)
    released = local & finite & (prob >= min(.95, model['threshold'] + .2)) & prep.fit_mask
    fitmask = prep.fit_mask.copy()
    fitmask[released] = False
    info = dict(audit, automatic_learned_support=True, human_masks_used=False,
                fit_support_changed_after_initial_fit=True, model_sha256=model_sha256,
                selected_threshold=model['threshold'],
                restored_old_zero_weight_pixels=int((local & (base == 0) & selected).sum()),
                newly_excluded_weight_pixels=int((local & (base > 0) & ~selected).sum()),
                restored_central_fit_mask_pixels=int(released.sum()),
                source_identity_is_not_certified=True)
    info.update(display_audit)
    return replace(prep, fit_mask=fitmask), weight, info, prob
