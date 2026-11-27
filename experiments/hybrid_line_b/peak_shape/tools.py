import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

def _fit(plane,rms,point,psf):
    yy,xx=np.indices(plane.shape);dx=xx-point[0];dy=yy-point[1]
    valid=np.isfinite(plane)&np.isfinite(rms)&(rms>0)
    roi=valid&(abs(dx)<=2*psf)&(abs(dy)<=2*psf)
    ann=roi&(np.hypot(dx,dy)>1.4*psf)
    near=roi&(np.hypot(dx,dy)<=psf)
    if roi.sum()<25 or ann.sum()<8 or not near.any():return None
    noise=float(np.median(rms[roi]));base=float(np.median(plane[ann]));amp=float(plane[near].max()-base)/noise
    if amp<3:return None
    def parts(p):
        a,cx,cy,sx,sy,theta,b,bx,by=p
        u=(dx-cx)*np.cos(theta)+(dy-cy)*np.sin(theta)
        v=-(dx-cx)*np.sin(theta)+(dy-cy)*np.cos(theta)
        radius=(u/sx)**2+(v/sy)**2
        comp=a*np.exp(-.5*radius)
        return comp,b+bx*dx+by*dy,radius
    initial=[amp,0,0,max(.6,psf/2.355),max(.6,psf/2.355),0,0,0,0]
    lower=[0,-psf/2,-psf/2,.5,.5,-np.pi,-np.inf,-np.inf,-np.inf]
    upper=[amp*20+10,psf/2,psf/2,1.5*psf,1.5*psf,np.pi,np.inf,np.inf,np.inf]
    target=(plane-base)/noise
    def fun(p):
        c,b,_=parts(p)
        return (c[roi]+b[roi]-target[roi])*noise/rms[roi]
    fit=least_squares(fun,initial,bounds=(lower,upper),loss='soft_l1',max_nfev=250)
    c,b,radius=parts(fit.x)
    bound_hits=[name for j,name in ((1,'center_x'),(2,'center_y'),(3,'sigma_x'),(4,'sigma_y')) if min(abs(fit.x[j]-lower[j]),abs(fit.x[j]-upper[j]))<1e-3]
    return dict(component=c*noise,elliptical_radius_squared=radius,background=base+b*noise,
        measurement=dict(success=bool(fit.success),parameters=fit.x.tolist(),center_xy=[float(point[0]+fit.x[1]),float(point[1]+fit.x[2])],
            sigma_xy_px=fit.x[3:5].tolist(),axis_ratio=float(min(fit.x[3:5])/max(fit.x[3:5])),
            parameters_at_bounds=bound_hits,shape_reliability='limited_by_bounds' if bound_hits else 'unvalidated_local_fit',
            roi_pixels=int(roi.sum()),nominal_residual_RMS=float(np.sqrt(np.mean(fun(fit.x)**2))),
            roi_bounds=[int(xx[roi].min()),int(yy[roi].min()),int(xx[roi].max()+1),int(yy[roi].max()+1)],
            uncertainty='Conditional local Gaussian plus affine background; not source identity or independent evidence'))

def analyse(arrays,target,point,psf,*,distance_map=None,extrapolated=False,blocked=None):
    target=np.asarray(target,bool);point=np.asarray(point,float)
    if target.ndim!=2 or not target.any() or point.shape!=(2,) or not np.isfinite(point).all() or not np.isfinite(psf) or psf<=0:raise ValueError('Finite nonempty scene and PSF required')
    h,w=target.shape
    if not (0<=point[0]<w and 0<=point[1]<h):raise ValueError('Point outside raw image')
    for key in ('data','residual','rms'):
        if np.asarray(arrays[key]).shape!=target.shape:raise ValueError('Plane shape mismatch')
    valid=np.isfinite(arrays['data'])&np.isfinite(arrays['residual'])&np.isfinite(arrays['rms'])&(arrays['rms']>0)
    if not valid[target].all():raise ValueError('Target contains invalid pixels')
    blocked=np.zeros(target.shape,bool) if blocked is None else np.asarray(blocked,bool)
    if blocked.shape!=target.shape or (blocked&target).any():raise ValueError('Other supports must be disjoint')
    fits={key:_fit(np.asarray(arrays[key],float),arrays['rms'],point,psf) for key in ('data','residual')}
    result=dict(status='measured' if fits['residual'] is not None else 'no_local_positive_peak',extrapolated=bool(extrapolated),
        fits=fits,candidates=[],contamination_confirmed=False,old_mask_changed=False,
        interpretation='Partition hypotheses keep both parts. New/overlap pixels are conditional on local component subtraction, not confirmed recovered arc.')
    fit=fits['residual']
    if fit is None:return result
    if not fit['measurement']['success'] or not np.isfinite(fit['component']).all():
        result['status']='local_fit_failed';return result
    if distance_map is not None and (np.asarray(distance_map).shape!=target.shape or not np.isfinite(distance_map).all()):raise ValueError('Finite native track map required')
    search=ndi.binary_dilation(target,iterations=max(1,int(np.ceil(psf))))&valid&~blocked
    corridor=np.ones(target.shape,bool) if distance_map is None else np.asarray(distance_map)<=psf
    remaining=np.asarray(arrays['residual'])-fit['component']
    snr=np.divide(remaining,arrays['rms'],out=np.zeros(target.shape),where=valid)
    rawfit=fits['data']
    if rawfit is not None and (not rawfit['measurement']['success'] or not np.isfinite(rawfit['component']).all()):rawfit=None
    raw_remaining=np.zeros(target.shape) if rawfit is None else np.asarray(arrays['data'])-rawfit['background']-rawfit['component']
    raw_snr=np.divide(raw_remaining,arrays['rms'],out=np.zeros(target.shape),where=valid)
    fit_roi=np.zeros(target.shape,bool)
    if rawfit is not None:
        x0,y0,x1,y1=rawfit['measurement']['roi_bounds'];fit_roi[y0:y1,x0:x1]=True
    # All fixed variants are retained; no expert-reference tuning or automatic winner.
    for k in (1.,1.5,2.):
        compact=target&(fit['elliptical_radius_squared']<=k*k);arc=target&~compact
        if compact.sum()<2 or arc.sum()<3:continue
        recovery={};overlap={}
        for threshold in (2.,3.,4.):
            signal=search&corridor&fit_roi&(snr>=threshold)&(raw_snr>=threshold)&(fit['elliptical_radius_squared']>k*k)
            labels,_=ndi.label(signal,np.ones((3,3)))
            touched=np.unique(labels[ndi.binary_dilation(arc)&signal]);touched=touched[touched>0]
            recovery[str(threshold)]=np.isin(labels,touched)&~target
            overlap[str(threshold)]=compact&corridor&fit_roi&(snr>=threshold)&(raw_snr>=threshold)
        amplitude={}
        for factor in (.8,1.,1.2):
            rsnr=np.divide(np.asarray(arrays['residual'])-factor*fit['component'],arrays['rms'],out=np.zeros(target.shape),where=valid)
            rraw=np.zeros(target.shape) if rawfit is None else np.asarray(arrays['data'])-rawfit['background']-factor*rawfit['component']
            rawcheck=np.divide(rraw,arrays['rms'],out=np.zeros(target.shape),where=valid)
            sig=search&corridor&fit_roi&(rsnr>=3)&(rawcheck>=3)&(fit['elliptical_radius_squared']>k*k)
            labels,_=ndi.label(sig,np.ones((3,3)));touched=np.unique(labels[ndi.binary_dilation(arc)&sig]);touched=touched[touched>0]
            amplitude[str(factor)]=np.isin(labels,touched)&~target
        result['candidates'].append(dict(id='shape_'+str(k),contour_sigma=k,compact=compact,arc=arc,
            recovery=recovery['3.0'],recovery_sensitivity=recovery,ambiguous_overlap=overlap,
            recovery_amplitude_sensitivity=amplitude,
            contamination_confirmed=False,subtracted_residual=remaining,
            counts=dict(compact=int(compact.sum()),arc=int(arc.sum()),recovery={t:int(m.sum()) for t,m in recovery.items()},
                ambiguous_overlap={t:int(m.sum()) for t,m in overlap.items()})))
        result['candidates'][-1]['counts']['amplitude_sensitivity']={t:int(m.sum()) for t,m in amplitude.items()}
    if not result['candidates']:result['status']='shape_cannot_partition_target'
    return result
