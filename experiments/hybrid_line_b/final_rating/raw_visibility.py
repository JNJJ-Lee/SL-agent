"""Exploratory original-image prominence and PSF-scale radial sharpness.

No foreground model, residual, pixel filling, source identity, or ABC labels.
Radial shoulders are a local observational reference, not an exact foreground
model; foreground curvature, nearby light and the selected mask can affect it.
"""
import math
import numpy as np


def smooth_valid(data,valid,psf):
    sigma=.5*psf/2.355
    extent=max(1,int(math.ceil(3*sigma)))
    x=np.arange(-extent,extent+1);kernel=np.exp(-.5*(x/sigma)**2);kernel/=kernel.sum()
    def conv(z,axis):
        pad=[(0,0)]*2;pad[axis]=(extent,extent)
        padded=np.pad(z,pad,mode='constant')
        return np.apply_along_axis(lambda row:np.convolve(row,kernel,mode='valid'),axis,padded)
    weight=conv(conv(valid.astype(float),0),1)
    surface=conv(conv(np.where(valid,data,0.),0),1)
    return np.divide(surface,weight,out=np.full_like(surface,np.nan),where=weight>.99)


def sample(surface,x,y):
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int)
    h,w=surface.shape;inside=(x0>=0)&(y0>=0)&(x0+1<w)&(y0+1<h)
    xx=np.clip(x0,0,w-2);yy=np.clip(y0,0,h-2)
    u=x-x0;v=y-y0
    z=(1-u)*(1-v)*surface[yy,xx]+u*(1-v)*surface[yy,xx+1]+(1-u)*v*surface[yy+1,xx]+u*v*surface[yy+1,xx+1]
    return np.where(inside,z,np.nan)


def measure_raw(arrays,mask,center,psf,exclude=None):
    data=np.asarray(arrays['data'],float);rms=np.asarray(arrays['rms'],float);mask=np.asarray(mask,bool)
    if data.ndim!=2 or mask.shape!=data.shape or rms.shape!=data.shape or not mask.any() or not np.isfinite(psf) or psf<=0:
        raise ValueError('Invalid raw image/mask/PSF')
    valid=np.isfinite(data)&np.isfinite(rms)&(rms>0)
    if exclude is not None:valid&=~np.asarray(exclude,bool)
    yy,xx=np.indices(mask.shape);rr=np.hypot(xx-center[0],yy-center[1])
    background=valid&~mask&(rr>max(5*psf,float(np.percentile(rr[mask],90))+2*psf))
    if not background.any():background=valid&~mask
    sky=float(np.median(data[background])) if background.any() else 0.
    smoothed=smooth_valid(data-sky,valid,psf)
    y,x=np.where(mask);dx=x-center[0];dy=y-center[1];r=np.hypot(dx,dy)
    ux=np.divide(dx,r,out=np.zeros_like(dx,dtype=float),where=r>0)
    uy=np.divide(dy,r,out=np.zeros_like(dy,dtype=float),where=r>0)
    on=smoothed[y,x];native_noise=rms[y,x]
    shoulders=[]
    for offset in (.5*psf,1.5*psf):
        shoulders.append(.5*(sample(smoothed,x-offset*ux,y-offset*uy)+sample(smoothed,x+offset*ux,y+offset*uy)))
    finite=np.isfinite(on)&np.isfinite(shoulders[0])&np.isfinite(shoulders[1])&np.isfinite(native_noise)&(native_noise>0)&(r>=2*psf)
    coverage=float(finite.sum()/len(x))
    result=dict(status='available',mask_pixels=len(x),control_pixels=int(finite.sum()),control_coverage=coverage,
        raw_prominence=None,raw_contrast_per_pixel_rms=None,raw_sharpness=None,raw_positive_fraction=None,ridge_pixels=0,
        method='Raw only, half-FWHM Gaussian smoothing; radial shoulders at0.5/1.5 FWHM; top40% long-shoulder prominence ridge.',
        caveat='Same exposure; native-RMS normalization is descriptive, not calibrated significance. Radial shoulders include foreground curvature; mask-selected ridge is not an unbiased source profile.')
    if finite.sum()<8 or coverage<.5:
        result['status']='insufficient_radial_controls';return result
    delta_long=on[finite]-shoulders[1][finite];delta_short=on[finite]-shoulders[0][finite]
    noise=native_noise[finite];base=shoulders[1][finite]
    ridge=delta_long>=np.quantile(delta_long,.6)
    result.update(raw_positive_fraction=float(np.mean(delta_long>noise)),ridge_pixels=int(ridge.sum()))
    if ridge.sum()<8:
        result['status']='insufficient_ridge_samples';return result
    result['raw_prominence']=float(np.median(delta_long[ridge]/(np.abs(base[ridge])+3*noise[ridge])))
    result['raw_contrast_per_pixel_rms']=float(np.median(delta_long[ridge]/noise[ridge]))
    positive=ridge&(delta_long>.5*noise)
    if positive.sum()>=8:result['raw_sharpness']=float(np.median(delta_short[positive]/delta_long[positive]))
    return result
