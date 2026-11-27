"""Optional observed pixel context; it supplies neither labels nor a seed veto."""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from .structure_pixels import FEATURE_NAMES

PRIOR_FEATURE_NAMES=FEATURE_NAMES+('previous_pixel_selection','previous_pixel_neighbourhood','previous_pixel_distance')

def extend_features(x,previous_mask,psf_fwhm=3.):
    previous_mask=np.asarray(previous_mask,bool)
    if x.shape[:2]!=previous_mask.shape:raise ValueError('Previous pixel context shape mismatch')
    radius=np.clip(float(psf_fwhm or 3.)/2,1,3)
    distance=np.minimum(ndi.distance_transform_edt(~previous_mask),12)/12 if previous_mask.any() else np.ones(previous_mask.shape)
    context=np.stack([previous_mask.astype(float),ndi.gaussian_filter(previous_mask.astype(float),radius),distance],axis=-1)
    return np.concatenate([x,context],axis=-1)

def predict_prior(model,x):
    if not model.get('uses_legacy_pixel_prior') or tuple(model['feature_names'])!=PRIOR_FEATURE_NAMES:raise ValueError('Previous pixel context contract mismatch')
    z=np.clip((np.asarray(x,float)-model['mean'])/model['scale'],-12,12)
    if model['kind']=='linear':return expit(model['weights'][0]+z@np.asarray(model['weights'][1:]))
    if model['kind']!='mlp16':raise ValueError('Unknown pixel prior model')
    p=model['parameters'];return expit(np.tanh(z@np.asarray(p['a'])+p['b'])@np.asarray(p['c'])+p['bias'])
