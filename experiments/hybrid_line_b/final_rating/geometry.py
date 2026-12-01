"""Exploratory, scale-aware pixel descriptions; no detection or ABC."""
import numpy as np


def describe(mask,center,psf,arrays=None):
    mask=np.asarray(mask,bool)
    if mask.ndim!=2 or not mask.any() or not np.isfinite(psf) or psf<=0:raise ValueError('Invalid mask/PSF')
    y,x=np.where(mask);dx=x-center[0];dy=y-center[1];r=np.hypot(dx,dy)
    angles=np.degrees(np.arctan2(dy,dx))%360;radius=float(np.median(r))
    radial_width=float(np.percentile(r,90)-np.percentile(r,10));locals=[]
    # Select sector size by sampling/resolution before measuring alignment.
    # Small fixed wedges can measure radial thickness rather than arc length.
    for direction in range(0,360,30):
        da=(angles-direction+180)%360-180
        for half in (15,22.5,30,45):
            use=abs(da)<=half
            if use.sum()<8:continue
            rr=r[use];span=np.radians(np.percentile(da[use],95)-np.percentile(da[use],5))
            length=float(np.median(rr)*span);width=float(np.percentile(rr,90)-np.percentile(rr,10))
            if length<max(psf,1.5*width):continue
            xy=np.column_stack((dx[use],dy[use]));mean=xy.mean(axis=0)
            eig,vec=np.linalg.eigh(np.cov(xy,rowvar=False,bias=True))
            if eig[-1]<=0 or np.linalg.norm(mean)<=0:continue
            elong=float(np.sqrt(eig[-1]/max(eig[0],1e-9)))
            if elong<1.3:continue
            tangent=np.array([-mean[1],mean[0]])/np.linalg.norm(mean)
            error=float(np.degrees(np.arccos(np.clip(abs(vec[:,-1]@tangent),0,1))))
            locals.append(dict(direction_deg=direction,sector_width_deg=half*2,pixels=int(use.sum()),
                tangent_span_psf=length/psf,radial_width_psf=width/psf,error_deg=error))
            break
    reliable=len(locals)>=3
    result=dict(occupied_deg=int(len(np.unique(np.floor(angles/5)))*5),median_radius_psf=radius/psf,
        radial_width_psf=radial_width/psf,radial_fractional_width=radial_width/radius if radius>0 else None,
        reliable_local_sectors=len(locals),local_tangent_fraction=float(np.mean([q['error_deg']<=35 for q in locals])) if reliable else None,
        local_direction_status='available' if reliable else 'insufficient_resolved_sectors',local_sectors=locals,
        caveat='Overlapping sectors are correlated descriptors; neither votes nor probabilities. Mask width is not intrinsic source width.')
    if arrays is not None:
        res=np.asarray(arrays['residual'])[mask];model=np.asarray(arrays['model'])[mask];rms=np.asarray(arrays['rms'])[mask]
        positive=np.maximum(res,0);host=np.maximum(model,0);denom=host+positive;good=np.isfinite(denom)&(denom>0)
        result.update(fitted_foreground_fraction=float(np.median(host[good]/denom[good])) if good.any() else None,
            residual_snr=float(res.sum()/np.sqrt(np.sum(rms*rms))),
            foreground_fraction_status='conditional_on_saved_fit_not_model_uncertainty')
    return result
