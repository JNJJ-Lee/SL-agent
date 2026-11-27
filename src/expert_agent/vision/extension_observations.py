"""Local 2D extension proposals with whole-search noise controls.

The statistic maximizes a finite bank of local compensated line filters. It is
not a calibrated source SNR, source width, ring probability or lens classifier.
No old support mask, annotation, target radius or foreground identity is used.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

PARAMETERS = dict(angles_deg=list(range(0, 180, 15)), widths_psf=[.5, 1.],
                  lengths_psf=[1.5, 3.], side_offset_widths=1.5,
                  part_spacing_psf=1.5, maximum_parts=256, frame_quantile=.95,
                  correlation_sigmas_px=[0., .7, 1.2],
                  background_normalization='median_mad_of_searched_field_with_white_noise_floor_v1')


@lru_cache(maxsize=16)
def filter_bank(psf, profile='linear_sides'):
    if not np.isfinite(psf) or psf <= 0:
        raise ValueError('Positive finite PSF required')
    if profile not in ('linear_sides','quadratic_ridge'):raise ValueError('Unknown extension profile')
    bank=[]
    for width in PARAMETERS['widths_psf']:
        for length in PARAMETERS['lengths_psf']:
            sw, sl = width*psf/2.355, length*psf/2.355
            offset = PARAMETERS['side_offset_widths']*width*psf
            half = int(np.ceil(3*sl+offset+3*sw))
            y,x=np.mgrid[-half:half+1,-half:half+1]
            for angle in PARAMETERS['angles_deg']:
                a=np.radians(angle);u=x*np.cos(a)+y*np.sin(a);v=-x*np.sin(a)+y*np.cos(a)
                core=np.exp(-.5*((u/sl)**2+(v/sw)**2));core/=core.sum()
                sides=np.exp(-.5*((u/sl)**2+((v-offset)/sw)**2))+np.exp(-.5*((u/sl)**2+((v+offset)/sw)**2))
                sides/=sides.sum();kernel=core-sides
                if profile=='quadratic_ridge':
                    basis=np.stack([np.ones_like(x),x/psf,y/psf,(x/psf)**2,(y/psf)**2,x*y/psf**2],axis=-1).reshape(-1,6)
                    window=np.exp(-.5*((u/(1.25*sl))**2+(v/(3*sw))**2)).ravel()
                    gram=basis.T@(window[:,None]*basis)
                    correction=window*(basis@np.linalg.solve(gram,basis.T@core.ravel()))
                    kernel=core-correction.reshape(core.shape)
                kernel.setflags(write=False)
                bank.append((kernel,dict(direction_deg=angle,width_psf=width,length_psf=length)))
    return tuple(bank)


def extension_field(residual, rms, psf_fwhm, domain, profile='linear_sides'):
    residual=np.asarray(residual,float);rms=np.asarray(rms,float);domain=np.asarray(domain)
    if residual.ndim!=2 or rms.shape!=residual.shape or domain.shape!=residual.shape:
        raise ValueError('Matching 2D science, RMS and domain required')
    if not np.isfinite(residual).all() or not np.isfinite(rms).all() or (rms<=0).any() or not np.isin(domain,(0,1)).all():
        raise ValueError('Finite science, positive RMS and binary domain required')
    bank=filter_bank(float(psf_fwhm),profile);half=max(len(k)//2 for k,_ in bank)
    yy,xx=np.indices(residual.shape)
    valid=domain.astype(bool)&(yy>=half)&(xx>=half)&(yy<residual.shape[0]-half)&(xx<residual.shape[1]-half)
    best=np.full(residual.shape,-np.inf);choice=np.zeros(residual.shape,np.int16)
    squared_rms=rms*rms
    if not np.isfinite(squared_rms).all():raise ValueError('RMS cannot be represented as a finite variance')
    # Masked scientific pixels may carry RMS=1e16 beside normal RMS~0.004.
    # FFT roundoff then overwhelms the small local positive variance, even far
    # outside the masked pixel's finite kernel. Never clip that error to tiny.
    direct_variance=bool(rms.max()/rms.min()>1e3)
    fallback_kernels=0
    for i,(kernel,_) in enumerate(bank):
        values=fftconvolve(residual,kernel,mode='same')
        variance=(ndi.convolve(squared_rms,kernel*kernel,mode='constant',cval=0.) if direct_variance
                  else fftconvolve(squared_rms,kernel*kernel,mode='same'))
        if not direct_variance and np.any(variance[valid]<=0):
            variance=ndi.convolve(squared_rms,kernel*kernel,mode='constant',cval=0.);fallback_kernels+=1
        if np.any(variance[valid]<=0) or not np.isfinite(variance[valid]).all():
            raise FloatingPointError('Nonpositive or nonfinite local variance')
        noise=np.sqrt(np.maximum(variance,np.finfo(float).tiny))
        score=values/noise;use=score>best;best[use]=score[use];choice[use]=i
    best[~valid]=0
    angles=np.array([meta['direction_deg'] for _,meta in bank],float)[choice]
    search_support=valid.copy()
    if profile=='quadratic_ridge':
        angle=np.radians(angles);dx=-np.sin(angle)*.5*psf_fwhm;dy=np.cos(angle)*.5*psf_fwhm
        left=ndi.map_coordinates(best,[yy+dy,xx+dx],order=1,mode='nearest')
        right=ndi.map_coordinates(best,[yy-dy,xx-dx],order=1,mode='nearest')
        search_support&=(best>=left)&(best>=right)
    return dict(search_statistic=best,direction_deg=angles,filter_index=choice,valid=valid,
                search_support=search_support,kernel_half_extent_px=half,score_is_source_snr=False,
                direct_variance_used=direct_variance,nonpositive_fft_fallback_kernels=fallback_kernels)


def correlated_noise(rng, shape, sigma):
    noise=rng.normal(size=shape)
    if sigma:
        impulse=np.zeros((21,21));impulse[10,10]=1.
        normalization=np.sqrt(np.square(ndi.gaussian_filter(impulse,sigma)).sum())
        noise=ndi.gaussian_filter(noise,sigma,mode='reflect')/normalization
    return noise


def bank_digest(psf,profile='linear_sides'):
    h=hashlib.sha256()
    for kernel,_ in filter_bank(float(psf),profile):h.update(kernel.tobytes())
    return h.hexdigest()


def background_summary(field):
    values=field['search_statistic'][field['valid']]
    if len(values)<100:raise ValueError('Insufficient valid background search area')
    median=float(np.median(values));scale=float(1.4826*np.median(abs(values-median)))
    return dict(median=median,robust_scale=scale,pixels=len(values),
                source_free_background_established=False,
                limitation='Whole valid search-field robust distribution; foreground/source occupancy can bias it.')


def standardized_field(field, floor):
    background=background_summary(field);scale=max(background['robust_scale'],floor)
    score=(field['search_statistic']-background['median'])/scale
    score[~field['valid']]=0
    return score,dict(**background,effective_scale=scale,white_noise_floor=floor,
                      score_is_calibrated_source_snr=False)


@lru_cache(maxsize=16)
def _calibrate(psf, shape, seed, draws, profile):
    rng=np.random.default_rng(seed);summaries={str(s):[] for s in PARAMETERS['correlation_sigmas_px']}
    for sigma in PARAMETERS['correlation_sigmas_px']:
        for _ in range(draws):
            noise=correlated_noise(rng,shape,sigma)
            field=extension_field(noise,np.ones(shape),psf,np.ones(shape,bool),profile)
            if not field['valid'].any():raise ValueError('Image too small for calibrated search')
            summaries[str(sigma)].append(dict(**background_summary(field),
                maximum=float(field['search_statistic'][field['search_support']].max())))
    floor=float(np.quantile([v['robust_scale'] for v in summaries['0.0']],.05))
    maxima={k:[(v['maximum']-v['median'])/max(v['robust_scale'],floor) for v in values] for k,values in summaries.items()}
    threshold=max(float(np.quantile(values,PARAMETERS['frame_quantile'],method='higher')) for values in maxima.values())
    return dict(schema='extension_search_calibration_v1',shape=list(shape),psf_fwhm=psf,seed=seed,draws_per_style=draws,
                bank_sha256=bank_digest(psf,profile),profile=profile,threshold=threshold,null_frame_maxima=maxima,
                background_scale_floor=floor,null_background_summaries=summaries,
                parameters=PARAMETERS,calibrated_for_simulated_noise_only=True,
                foreground_error_included=False,real_false_positive_rate_established=False)


def calibrate_search(psf_fwhm, shape, seed=281028, draws=64, profile='linear_sides'):
    if len(shape)!=2 or min(shape)<1 or draws<8:raise ValueError('Invalid calibration size or draws')
    # Round-trip avoids a caller mutating the cached calibration or PARAMETERS.
    import copy
    return copy.deepcopy(_calibrate(float(psf_fwhm),tuple(shape),int(seed),int(draws),profile))


def local_parts(mask, score, psf):
    """Separate local measurements even when proposal pixels form one component."""
    remaining=np.asarray(mask,bool).copy();markers=np.zeros(mask.shape,np.int32);points=[]
    yy,xx=np.indices(mask.shape)
    while remaining.any() and len(points)<PARAMETERS['maximum_parts']:
        y,x=np.unravel_index(np.argmax(np.where(remaining,score,-np.inf)),mask.shape)
        points.append((int(x),int(y)));markers[y,x]=len(points)
        remaining&=(xx-x)**2+(yy-y)**2>(PARAMETERS['part_spacing_psf']*psf)**2
    labels=np.zeros(mask.shape,np.int32)
    if points:
        distance,indices=ndi.distance_transform_edt(markers==0,return_indices=True)
        owned=mask&(distance<=PARAMETERS['part_spacing_psf']*psf)
        labels[owned]=markers[indices[0][owned],indices[1][owned]]
    return labels,points,bool(remaining.any())


def discover_extensions(raw, rms, model, residual, domain, psf_fwhm, calibration):
    raw=np.asarray(raw,float);model=np.asarray(model,float);residual=np.asarray(residual,float)
    if raw.shape!=residual.shape or model.shape!=raw.shape or not np.isfinite(raw).all() or not np.isfinite(model).all():
        raise ValueError('Matching finite science planes required')
    scale=max(float(np.max(abs(raw))),float(np.max(abs(model))),np.finfo(float).tiny)
    if not np.allclose(raw-model,residual,rtol=1e-7,atol=scale*1e-10):raise ValueError('Inconsistent residual')
    profile=calibration.get('profile','linear_sides')
    if calibration['shape']!=list(raw.shape) or calibration['psf_fwhm']!=float(psf_fwhm) or calibration['bank_sha256']!=bank_digest(psf_fwhm,profile):
        raise ValueError('Search calibration does not match shape/PSF/filter bank')
    field=extension_field(residual,rms,psf_fwhm,domain,profile)
    score,background=standardized_field(field,calibration['background_scale_floor'])
    mask=field['search_support']&(score>calibration['threshold'])
    labels,points,exceeded=local_parts(mask,field['search_statistic'],psf_fwhm)
    parts=[]
    for i,(x,y) in enumerate(points,1):
        parts.append(dict(id=f'E{i:03d}',xy=[x,y],processing_pixels=int((labels==i).sum()),
                          direction_deg=float(field['direction_deg'][y,x]),
                          selected_search_statistic=float(field['search_statistic'][y,x]),
                          source_width_established=False,physical_identity='unresolved'))
    return dict(schema='extension_observations_v1',parts=parts,candidate_pixels=int(mask.sum()),
                budget_exceeded=exceeded,unassigned_pixels=int((mask&(labels==0)).sum()),
                physical_connection_established=False,source_identity_established=False,
                threshold=calibration['threshold'],profile=profile,background=background,inference_reads_human_masks=False,
                limit='Search statistic includes direction/scale selection. Proposal footprint is not source width or physical connection; foreground/noise remain possible.',
                arrays=dict(**field,relative_search_statistic=score,candidate_mask=mask,part_labels=labels))
