"""Bounded PSF-aware MGE refinement on unprotected pixels; opt-in experiment."""
from dataclasses import replace
import numpy as np
from scipy.optimize import least_squares,lsq_linear
from scipy.signal import fftconvolve

SIGMAS=np.array([.7,1.1,1.7,2.6,4.,6.2,9.5,14.5,22.,34.])


def components(shape,center,q,pa,psf,offset=(0,0)):
    yy,xx=np.indices(shape,dtype=float);dx=xx+offset[0]-center[0];dy=yy+offset[1]-center[1]
    u=dx*np.cos(pa)+dy*np.sin(pa);v=-dx*np.sin(pa)+dy*np.cos(pa)
    r2=u*u+(v/q)**2
    cube=np.exp(-.5*r2[None]/SIGMAS[:,None,None]**2)
    return fftconvolve(cube,psf[None],mode='same',axes=(-2,-1))


def fit_refined(prep,config):
    from .foreground_models import ForegroundModelComparison,_normalized_psf,_background_bounds
    from .preprocess import robust_rms
    def failed(reason):return ForegroundModelComparison('bounded_center_shape_psf_mge_v1',False,flags=[reason])
    psf=_normalized_psf(prep.image.psf)
    if psf is None:return failed('invalid_psf')
    image=np.asarray(prep.image.data,float);rms=np.asarray(prep.image.rms,float)
    cx,cy=map(float,prep.center_selection['selected_centroid_xy'])
    q0=float(np.clip(1/max(float(prep.foreground_axis_ratio or 1),1),.26,.99))
    pa0=float(np.radians(prep.foreground_position_angle_deg or 0))
    x0=max(0,int(np.floor(cx))-62);x1=min(image.shape[1],int(np.ceil(cx))+63)
    y0=max(0,int(np.floor(cy))-62);y1=min(image.shape[0],int(np.ceil(cy))+63)
    sl=np.s_[y0:y1,x0:x1];data=image[sl];noise=rms[sl]
    yy,xx=np.indices(data.shape);xx=xx+x0;yy=yy+y0;radius=np.hypot(xx-cx,yy-cy)
    weight=np.ones_like(data) if prep.source_protection_weight is None else np.asarray(prep.source_protection_weight)[sl]
    valid=np.isfinite(data)&np.isfinite(noise)&(noise>0)&~prep.fit_mask[sl]&(radius<=50)&(weight>0)
    sectors=np.floor(np.mod(np.arctan2(yy-cy,xx-cx),2*np.pi)/(2*np.pi)*20).astype(int)
    train=valid&(sectors%5!=0);validation=valid&(sectors%5==0)&(radius<30)
    if int(train.sum())<80 or int(validation.sum())<8:return failed('insufficient_unprotected_train_or_validation_support')
    wt=np.sqrt(weight[train])/noise[train];target=data[train]
    low_sky,high_sky=_background_bounds(prep,cx,cy,37.5)
    cache={}
    def design(geometry):
        key=tuple(geometry)
        if cache.get('key')!=key:
            cube=components(data.shape,geometry[:2],geometry[2],geometry[3],psf,(x0,y0))
            value=np.column_stack([cube[:,train].T,np.ones(int(train.sum()))])
            cache.update(key=key,design=value)
        return cache['design']
    geometry=np.array([cx,cy,q0,pa0])
    initial=lsq_linear(design(geometry)*wt[:,None],target*wt,
                       bounds=(np.r_[np.zeros(10),low_sky],np.r_[np.full(10,np.inf),high_sky]),max_iter=100)
    if not initial.success:return failed('initial_linear_fit_failed')
    start=np.r_[geometry,initial.x]
    low=np.r_[cx-1.5,cy-1.5,.25,pa0-np.pi/4,np.zeros(10),low_sky]
    high=np.r_[cx+1.5,cy+1.5,1.,pa0+np.pi/4,np.full(10,np.inf),high_sky]
    prior_scales=np.array([1.5,1.5,.5,np.pi/4])
    def residual(params):
        return np.r_[(design(params[:4])@params[4:]-target)*wt,(params[:4]-geometry)/prior_scales]
    def jacobian(params):
        d=design(params[:4]).copy();jac=np.zeros((int(train.sum())+4,len(params)))
        jac[:-4,4:]=d*wt[:,None]
        steps=(.005,.005,.001,.001)
        for k,h in enumerate(steps):
            minus=params[:4].copy();plus=minus.copy();minus[k]-=h;plus[k]+=h
            jac[:-4,k]=((design(plus)-design(minus))@params[4:])/(2*h)*wt
            jac[-4+k,k]=1/prior_scales[k]
        return jac
    result=least_squares(residual,start,jac=jacobian,bounds=(low,high),loss='soft_l1',f_scale=2.5,
                         x_scale='jac',max_nfev=70,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    if not result.success or not np.isfinite(result.x).all():return failed('nonlinear_optimizer_failed')
    x,y,q,pa=result.x[:4];coefs=result.x[4:]
    model=np.einsum('i,ijk->jk',coefs[:10],components(image.shape,(x,y),q,pa,psf))+coefs[-1]
    residual_image=image-model
    predicted=design(result.x[:4])@coefs
    err=float(np.max(np.abs(predicted-model[sl][train])))
    if err>1e-6*max(float(np.max(np.abs(predicted))),1):return failed('crop_full_model_inconsistency')
    return ForegroundModelComparison('bounded_center_shape_psf_mge_v1',True,model=model,residual=residual_image,
        residual_robust_rms=float(robust_rms(residual_image[sl][train])),coefficients=coefs.tolist(),
        gaussian_sigmas_px=SIGMAS.tolist(),psf_applied=True,
        flags=['bounded_subpixel_geometry','same_exposure_not_independent','protected_training_exclusion'],
        fit_diagnostics=dict(center_xy=[float(x),float(y)],initial_center_xy=[cx,cy],axis_ratio_q=float(q),
            position_angle_deg=float(np.degrees(pa)%180),center_shift_px=float(np.hypot(x-cx,y-cy)),
            optimizer_evaluations=int(result.nfev),train_pixels=int(train.sum()),validation_pixels=int(validation.sum()),
            withheld_sector_policy='20 angle bins, bins modulo 5 equal 0 withheld from parameter fitting',
            crop_full_model_max_difference=err,reference_grades_used=False,PSF_changed=False))

