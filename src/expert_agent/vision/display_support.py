"""Numerical display-conditioned support prediction; physical pixels stay unchanged."""
import numpy as np
from scipy import ndimage
from scipy.special import expit, logit

from .learned_foreground import FEATURES, features, predict

VIEW_FEATURES = FEATURES + ('display_value', 'display_detail2', 'display_asymmetry',
    'display_linear', 'display_asinh', 'display_log', 'display_sqrt',
    'display_low_percentile', 'display_high_percentile', 'display_gamma')

SELECTOR_FEATURES = ('linear','asinh','log','sqrt','gamma','low','high') + tuple(
    region+'_'+stat for region in ('core','outer') for stat in
    ('p_mean','p_std','p_uncertain','p_prior_change','intensity_mean','intensity_std','detail_std','saturated','floor'))


def selector_statistics(data, rms, center, value, probability, prior, spec):
    yy,xx=np.indices(data.shape);radius=np.hypot(xx-center[0],yy-center[1])
    valid=np.isfinite(data)&np.isfinite(rms)&(rms>0)
    stats=[float(spec['stretch']==k) for k in ('linear','asinh','log','sqrt')]
    stats += [spec['gamma'],spec['percentiles'][0]/100,spec['percentiles'][1]/100]
    detail=value-ndimage.gaussian_filter(value,1)
    for mask in [valid&(radius<=6.5),valid&(radius>6.5)&(radius<=25)]:
        if not mask.any():stats.extend([0.]*9);continue
        p=probability[mask];v=value[mask]
        stats.extend([float(p.mean()),float(p.std()),float(((p>.25)&(p<.75)).mean()),
            float(np.mean(abs(p-prior[mask]))),float(v.mean()),float(v.std()),
            float(detail[mask].std()),float((v>=1).mean()),float((v<=0).mean())])
    return np.asarray(stats)


def choose_view(selector, statistics):
    if tuple(selector['feature_names']) != SELECTOR_FEATURES:
        raise ValueError('Display selector feature order mismatch')
    centered=statistics-statistics.mean(axis=0)
    scores=(centered/selector['scale'])@np.asarray(selector['coefficients'])
    return int(np.argmax(scores)),scores


def view_features(data, center, base, spec):
    kind = spec['stretch']
    if kind not in ('linear', 'asinh', 'log', 'sqrt'):
        raise ValueError('Unknown display stretch')
    lo, hi = spec['percentiles']
    gamma = float(spec['gamma'])
    if not (0 <= lo < hi <= 100 and .2 <= gamma <= 3):
        raise ValueError('Invalid display parameters')
    finite = np.isfinite(data)
    limits = np.percentile(data[finite], [lo, hi]) if finite.any() else [0.,1.]
    value = np.clip((np.nan_to_num(data, nan=limits[0]) - limits[0]) /
        max(limits[1] - limits[0], np.finfo(float).eps), 0, 1)
    if kind == 'asinh': value = np.arcsinh(20*value)/np.arcsinh(20.)
    elif kind == 'log': value = np.log1p(100*value)/np.log1p(100.)
    elif kind == 'sqrt': value = np.sqrt(value)
    value = value**gamma
    yy, xx = np.indices(data.shape)
    reflected = ndimage.map_coordinates(value, [2*center[1]-yy, 2*center[0]-xx], order=1, mode='nearest')
    planes = [value, value-ndimage.gaussian_filter(value, 2), value-reflected]
    planes += [np.full(data.shape, float(kind==k)) for k in ('linear','asinh','log','sqrt')]
    planes += [np.full(data.shape, lo/100), np.full(data.shape, hi/100), np.full(data.shape, gamma)]
    return np.concatenate([base, np.stack(planes, axis=-1)], axis=-1).astype(np.float32)


def predict_view(model, x, prior_probability=None):
    if tuple(model['feature_names']) != VIEW_FEATURES:
        raise ValueError('Display support feature order mismatch')
    if prior_probability is None:
        prior_probability = predict(model['base_model'], x[..., :len(FEATURES)])
    if model.get('raw_feature_control'):
        x = np.array(x, copy=True)
        x[..., len(FEATURES):] = 0
    if model['adapter_kind'] == 'identity':
        return prior_probability
    z = np.clip((np.asarray(x, float)-model['mean'])/model['scale'], -12, 12)
    p = model['parameters']
    if model['adapter_kind'] == 'linear':
        correction = p['bias'] + z @ np.asarray(p['weights'])
    elif model['adapter_kind'] in ('mlp8', 'mlp16'):
        correction = np.tanh(z @ np.asarray(p['hidden_weights']) + p['hidden_bias']) @ np.asarray(p['output_weights']) + p['bias']
    else:
        raise ValueError('Unknown display support adapter')
    probability = expit(correction if model.get('direct_prediction') else
        logit(np.clip(prior_probability, 1e-8, 1-1e-8)) + correction)
    blend = model.get('adapter_blend', 1.)
    return (1-blend)*prior_probability + blend*probability


def probability_map(model, data, rms, center, segmentation, selected_label, fit_mask,
                    return_views=False, return_audit=False):
    base = features(data, rms, center, segmentation, selected_label, fit_mask)
    prior = predict(model['base_model'], base.reshape(-1, len(FEATURES))).reshape(data.shape)
    views = [];statistics=[]
    specs = model['display_specs'][:1] if model.get('raw_feature_control') else model['display_specs']
    for spec in specs:
        x = view_features(data, center, base, spec)
        p=predict_view(model, x.reshape(-1, len(VIEW_FEATURES)), prior.ravel()).reshape(data.shape)
        views.append(p)
        if return_audit or model.get('display_selector'):
            statistics.append(selector_statistics(data,rms,center,x[...,15],p,prior,spec))
    if not views:
        raise ValueError('Display support requires at least one numerical view')
    # One common learned adapter, applied to each representation; no object-ID lookup.
    selected=None;scores=None
    if model.get('display_selector'):
        selected,scores=choose_view(model['display_selector'],np.asarray(statistics))
        probability=views[selected]
    else:probability = np.mean(views, axis=0)
    if return_audit:
        audit=dict(display_view_selection=selected,
            display_view_scores=scores.tolist() if scores is not None else None,
            display_selected_spec=specs[selected] if selected is not None else None,
            display_selector_statistics=np.asarray(statistics).tolist(),
            display_selection_uses_human_labels=False)
        return (probability,np.asarray(views),audit) if return_views else (probability,audit)
    return (probability, np.asarray(views)) if return_views else probability
