"""Explicit experimental application, separate from the production selector."""
from __future__ import annotations
import numpy as np
from scipy.special import logit,expit
from .structure_pixels import FEATURE_NAMES,features,crop_slices
from .structure_measurement import _psf_width
from .structure_bridge_fields import measure_fields,matched_band_fields,color_features,MORPH_NAMES,FOREGROUND_NAMES,COLOR_NAMES

BASE_NAMES=('base_logit','model_snr','residual_fraction','radius_log')
NAMES=BASE_NAMES+MORPH_NAMES+FOREGROUND_NAMES+COLOR_NAMES

def build_features(arrays,center_xy,calibrated_bands=None,band_report=None):
    data=arrays['data'];rms=arrays['rms'];model=arrays['model'];res=arrays['residual'];support=np.asarray(arrays['structure_pixel_mask'],bool)
    psf=_psf_width(arrays['psf']) if 'psf' in arrays else None;assumed=psf is None or psf<=0
    if assumed:psf=3.
    cut=crop_slices(data.shape,center_xy,half=64)
    fields=measure_fields(data,rms,model,res,support,center_xy,psf)
    if calibrated_bands is not None and band_report is not None and 'VIS' in calibrated_bands:
        scale=band_report['VIS']['scale_to_zp25'];color,meta=matched_band_fields(calibrated_bands,model*scale,support,center_xy,psf)
    else:color={};meta=dict(status='unavailable_no_aligned_bands_supplied')
    cf=color_features(color,data.shape)
    bx=features(data,rms,model,res,center_xy,arrays.get('source_protection_weight',np.zeros_like(data)),psf_fwhm=psf)[cut]
    base=logit(np.clip(arrays['structure_pixel_probability'][cut].astype(float),1e-5,1-1e-5))[...,None]
    idx=[FEATURE_NAMES.index(k) for k in BASE_NAMES[1:]]
    matrix=np.concatenate([base,bx[...,idx],fields['features'][cut],cf[cut]],axis=-1).astype(np.float32)
    if not np.isfinite(matrix).all():raise ValueError('Nonfinite experimental measurements')
    return dict(x=matrix,feature_names=NAMES,cut=cut,image_shape=data.shape,psf_fwhm=psf,psf_assumed=assumed,
        fields=fields,multiband=meta,color_measurements=color,inference_reads_human_masks=False)

def apply_shadow(measurements,model,strength,score_threshold):
    if model.get('fixed_base_logit_offset') is not True or not np.isfinite([strength,score_threshold]).all() or not 0<=strength<=1:raise ValueError('Invalid experimental application contract')
    names=measurements['feature_names'];ids=[names.index(k) for k in model['feature_names']];x=measurements['x'];z=np.clip((x[...,ids]-model['mean'])/model['scale'],-12,12);p=model['parameters']
    delta=np.tanh(z@np.asarray(p['a'])+p['b'])@np.asarray(p['c'])+p['bias'];score=x[...,0].astype(float)+strength*delta.astype(np.float32)
    mask=np.zeros(measurements['image_shape'],bool);mask[measurements['cut']]=score>=score_threshold
    probability=np.full(mask.shape,np.nan,np.float32);probability[measurements['cut']]=expit(score)
    return dict(mask=mask,probability=probability,delta=delta,score=score,inference_reads_human_masks=False,grade_changed=False,
        experimental_only=True,score_is_lens_probability=False,psf_assumed=measurements['psf_assumed'])
