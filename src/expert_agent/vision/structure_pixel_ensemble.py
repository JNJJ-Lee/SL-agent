"""Continuous pixel-score combination, with one final selection threshold."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit
from .structure_pixels import FEATURE_NAMES,features,predict,crop_slices
from .structure_pixel_context import CONTEXT_NAMES,context_features
from .structure_measurement import _psf_width

def validate_model(model):
    if model.get('schema')!='structure_pixel_ensemble_v1' or model.get('kind')!='context_blend':raise ValueError('Unknown pixel ensemble')
    if not 0<float(model['context_weight'])<1 or not 0<float(model['threshold'])<1 or model['half_width_px']!=64 or not model.get('optimizer_success'):raise ValueError('Invalid pixel ensemble parameters')
    feature_sha=hashlib.sha256(Path(__file__).with_name('structure_pixels.py').read_bytes()).hexdigest()
    context_sha=hashlib.sha256(Path(__file__).with_name('structure_pixel_context.py').read_bytes()).hexdigest()
    for item in [model,model['base_model'],model['context_model']]:
        if any(item.get(k,True) for k in ['inference_reads_human_masks','reads_sep_masks','uses_arc_ids','reference_grades_read']):raise ValueError('Pixel ensemble depends on forbidden labels or identities')
        if item.get('band')!=model['band'] or item.get('input_format')!=model['input_format'] or item.get('half_width_px')!=64:raise ValueError('Pixel ensemble child domain mismatch')
    for child,wide in [(model['base_model'],False),(model['context_model'],True)]:
        names=FEATURE_NAMES+(CONTEXT_NAMES if wide else ());d=len(names)
        if child.get('schema')!='structure_pixel_selector_v1' or child.get('kind')!='mlp16' or tuple(child['feature_names'])!=names or not child.get('optimizer_success'):raise ValueError('Invalid pixel ensemble child')
        if child.get('feature_sha256')!=feature_sha or (wide and child.get('context_source_sha256')!=context_sha):raise ValueError('Pixel ensemble source hash mismatch')
        if np.shape(child['mean'])!=(d,) or np.shape(child['scale'])!=(d,) or not np.isfinite(child['mean']).all() or not np.isfinite(child['scale']).all() or np.any(np.asarray(child['scale'])<=0):raise ValueError('Invalid pixel ensemble normalization')
        p=child['parameters']
        if np.shape(p['a'])!=(d,16) or np.shape(p['b'])!=(16,) or np.shape(p['c'])!=(16,) or np.shape(p['bias'])!=() or not all(np.isfinite(p[k]).all() for k in ['a','b','c','bias']):raise ValueError('Invalid pixel ensemble weights')

def select_pixels(model,arrays,center):
    data=arrays['data'];cut=crop_slices(data.shape,center,half=64);domain=np.zeros(data.shape,bool);domain[cut]=True
    width=_psf_width(arrays['psf']) if 'psf' in arrays else 3.
    x=features(data,arrays['rms'],arrays['model'],arrays['residual'],center,arrays['source_protection_weight'],psf_fwhm=width)
    extra=context_features(data,arrays['rms'],arrays['residual'],center,psf_fwhm=width)
    base=predict(model['base_model'],x[cut]).astype(np.float32);context=model['context_model']
    z=np.clip((np.concatenate([x[cut],extra[cut]],axis=-1).astype(float)-context['mean'])/context['scale'],-12,12);p=context['parameters']
    other=expit(np.tanh(z@np.asarray(p['a'])+p['b'])@np.asarray(p['c'])+p['bias']).astype(np.float32)
    weight=np.float32(model['context_weight']);probability=np.full(data.shape,np.nan,np.float32)
    probability[cut]=np.float32(1-model['context_weight'])*base+weight*other
    return probability,domain&(probability>=model['threshold']),domain
