"""Read-only local observations. Sampling patches are never physical images.

Profiles are observed data with a linear endpoint baseline, not isolated source
profiles. Widths do not include PSF deconvolution or foreground uncertainty.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from .numeric_scene_measurements import _validate, _point, aperture_probe


def covering_points(support, initial_xy, psf_fwhm):
    """Deterministic farthest-point cover at 0.75 PSF; no brightness cut."""
    mask=np.asarray(support)
    if mask.ndim!=2 or not np.isin(mask,(0,1)).all():raise ValueError('Binary 2D support required')
    if not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Positive PSF required')
    initial=np.asarray(initial_xy,float).reshape(-1,2)
    if not np.isfinite(initial).all():raise ValueError('Finite points required')
    yy,xx=np.where(mask);pixels=np.stack([xx,yy],axis=1)
    if not len(pixels):return []
    points=[p.tolist() for p in initial]
    if not points:points=[pixels[np.argmin(np.sum((pixels-pixels.mean(axis=0))**2,axis=1))].tolist()]
    distance=np.full(len(pixels),np.inf)
    for point in points:distance=np.minimum(distance,np.sum((pixels-point)**2,axis=1))
    while distance.max()>(.75*psf_fwhm)**2+1e-12:
        point=pixels[int(distance.argmax())];points.append(point.tolist())
        distance=np.minimum(distance,np.sum((pixels-point)**2,axis=1))
    return points


def _shape(offsets, values, noise, psf, endpoint_count=2, covariance=None):
    t=np.asarray(offsets);v=np.asarray(values);n=np.asarray(noise)
    ends=np.r_[np.arange(endpoint_count),np.arange(len(t)-endpoint_count,len(t))]
    slope,intercept=np.polyfit(t[ends],v[ends],1);corrected=v-(slope*t+intercept)
    central=np.flatnonzero(abs(t)<=.5*psf+1e-10);peak=int(central[np.argmax(corrected[central])]);height=float(corrected[peak])
    design=np.stack([t,np.ones_like(t)],axis=1)
    baseline_weights=design[peak]@np.linalg.pinv(design[ends])
    effective=np.zeros(len(t));effective[peak]=1;effective[ends]-=baseline_weights
    covariance=np.diag(n*n) if covariance is None else covariance
    peak_noise=float(np.sqrt(max(0,effective@covariance@effective)))
    epsilon=max(1.,float(np.max(abs(v))))*1e-10
    result=dict(fwhm_px=None,reason='no_bracketed_positive_peak',peak_above_endpoint_baseline=height,
        peak_offset_px=float(t[peak]),peak_nominal_snr=float(height/max(peak_noise,1e-30)),
        baseline_subtracted_nominal_noise=peak_noise,
        endpoint_slope=float(slope),endpoint_intercept=float(intercept),intrinsic_width=False,
        source_only_profile=False,width_error='not_calibrated')
    if height<=epsilon:return result
    if not corrected[peak]>=max(corrected[peak-1],corrected[peak+1]):return result
    half=height/2;left=peak;right=peak
    while left>0 and corrected[left]>half:left-=1
    while right<len(t)-1 and corrected[right]>half:right+=1
    if corrected[left]>half or corrected[right]>half:return result
    lo=t[left]+(half-corrected[left])*(t[left+1]-t[left])/(corrected[left+1]-corrected[left])
    hi=t[right-1]+(half-corrected[right-1])*(t[right]-t[right-1])/(corrected[right]-corrected[right-1])
    if hi-lo<=2*np.max(np.diff(t))+1e-10:
        result['reason']='below_profile_sampling_resolution'
        return result
    result.update(fwhm_px=float(hi-lo),reason='observed_half_height_crossings')
    return result


def directional_profile(data,rms,model,residual,xy,direction,psf_fwhm,*,noise_trials=32):
    """25 bilinear samples, -3..3 PSF. No mirror/zero padding at an edge."""
    if type(noise_trials) is not int or noise_trials<0:raise ValueError('Nonnegative noise-trial count required')
    data,rms,model,residual=_validate(data,rms,model,residual,psf_fwhm)
    origin=_point(xy);vector=_point(direction);norm=np.linalg.norm(vector)
    if norm<=0:raise ValueError('Nonzero direction required')
    vector=vector/norm;offsets=np.linspace(-3,3,25)*psf_fwhm;coords=origin+offsets[:,None]*vector
    if (coords<0).any() or (coords[:,0]>=data.shape[1]-1).any() or (coords[:,1]>=data.shape[0]-1).any():
        return dict(status='unavailable',reason='profile_crosses_image_edge',not_negative_evidence=True)
    x,y=coords.T;ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);fx=x-ix;fy=y-iy
    weights=[(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy];indices=[(iy,ix),(iy,ix+1),(iy+1,ix),(iy+1,ix+1)]
    sample=lambda a:sum(w*a[index] for w,index in zip(weights,indices))
    noise=np.sqrt(sum((w*rms[index])**2 for w,index in zip(weights,indices)))
    planes={k:sample(a).tolist() for k,a in [('raw',data),('foreground',model),('residual',residual)]}
    native_ids=np.concatenate([a*data.shape[1]+b for a,b in indices]);unique=np.unique(native_ids)
    operator=np.zeros((len(offsets),len(unique)))
    for w,(a,b) in zip(weights,indices):
        operator[np.arange(len(offsets)),np.searchsorted(unique,a*data.shape[1]+b)]+=w
    native_noise=rms.ravel()[unique];noise_operator=operator*native_noise[None,:]
    covariance=noise_operator@noise_operator.T
    shapes={k:_shape(offsets,v,noise,psf_fwhm,covariance=covariance) for k,v in planes.items()}
    for k,v in planes.items():
        alternate=_shape(offsets,v,noise,psf_fwhm,4,covariance)
        shapes[k]['alternate_endpoint_fwhm_px']=alternate['fwhm_px']
        shapes[k]['alternate_endpoint_peak']=alternate['peak_above_endpoint_baseline']
        shapes[k]['alternate_endpoint_reason']=alternate['reason']
    # Reuse each native pixel's noise across all line samples. This retains
    # interpolation covariance; the native RMS itself remains diagonal-only.
    draws=np.random.default_rng(271027).normal(size=(noise_trials,len(unique)))*native_noise
    width_draws=[_shape(offsets,np.array(planes['residual'])+operator@draw,noise,psf_fwhm,covariance=covariance)['fwhm_px'] for draw in draws]
    valid=[v for v in width_draws if v is not None]
    shapes['residual']['noise_width_measurable_fraction']=len(valid)/len(width_draws) if width_draws else None
    shapes['residual']['conditional_noise_width_16_84_px']=np.quantile(valid,[.16,.84]).tolist() if valid else None
    shapes['residual']['noise_trials']=noise_trials
    return dict(status='measured',offsets_px=offsets.tolist(),direction_xy=vector.tolist(),
        **planes,nominal_noise=noise.tolist(),shape=shapes,samples_are_independent=False,
        limitation='Endpoint baseline can contain source/foreground/neighbours. Noise excludes foreground and native covariance; widths are observed, not intrinsic.')


def build_local_observations(data,rms,model,residual,support,center_xy,psf_fwhm,initial_xy=()):
    data,rms,model,residual=_validate(data,rms,model,residual,psf_fwhm);center=_point(center_xy)
    points=covering_points(support,initial_xy,psf_fwhm);sigma=max(.5,psf_fwhm/2.355)
    signal=residual/rms
    hxx=ndi.gaussian_filter(signal,sigma,order=(0,2));hyy=ndi.gaussian_filter(signal,sigma,order=(2,0));hxy=ndi.gaussian_filter(signal,sigma,order=(1,1))
    observations={};yy,xx=np.where(support)
    for i,point in enumerate(points,1):
        x,y=np.rint(point).astype(int)
        eigenvalues,vectors=np.linalg.eigh([[hxx[y,x],hxy[y,x]],[hxy[y,x],hyy[y,x]]]);normal=vectors[:,0];tangent=np.array([-normal[1],normal[0]])
        observations[f'L{i:03d}']=dict(relative_xy=(np.array(point)-center).tolist(),
            origin='initial_peak' if i<=len(initial_xy) else 'geometric_coverage',
            local_curvatures=eigenvalues.tolist(),orientation_is_source_identity=False,
            aperture=aperture_probe(data,rms,model,residual,point,psf_fwhm,support),
            normal=directional_profile(data,rms,model,residual,point,normal,psf_fwhm),
            tangent=directional_profile(data,rms,model,residual,point,tangent,psf_fwhm))
    if len(points):
        distances=np.min(np.sum((np.stack([xx,yy],axis=1)[:,None]-np.asarray(points)[None])**2,axis=2),axis=1)
        remaining=int(np.sum(distances>(.75*psf_fwhm)**2+1e-12))
    else:remaining=0
    measured=[np.array(o['relative_xy'])+center for o in observations.values() if o['aperture']['status']=='measured']
    successful_remaining=int(np.sum(support))
    if measured and len(xx):
        d=np.min(np.sum((np.stack([xx,yy],axis=1)[:,None]-np.asarray(measured)[None])**2,axis=2),axis=1)
        successful_remaining=int(np.sum(d>(.75*psf_fwhm)**2+1e-12))
    return dict(observations=observations,coverage=dict(support_pixels=int(np.sum(support)),remaining_support_pixels=remaining,
        successful_apertures=len(measured),uncovered_by_successful_apertures_pixels=successful_remaining,
        radius_px=.75*psf_fwhm,brightness_threshold_used=False,source_recall_established=False),
        physical_decomposition_established=False,formal_mask_changed=False,
        limitation='Local sub-observations permit separate measurements; their number is not image count. No claims about unproposed pool-exterior structures.')
