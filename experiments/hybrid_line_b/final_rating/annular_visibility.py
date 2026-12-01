"""Raw same-radius prominence and two-scale response, no fitted foreground."""
import numpy as np
from .raw_visibility import smooth_valid


def measure_annular(arrays,mask,center,psf,exclude=None):
    data=np.asarray(arrays['data'],float);rms=np.asarray(arrays['rms'],float);mask=np.asarray(mask,bool)
    if data.ndim!=2 or data.shape!=mask.shape or rms.shape!=mask.shape or not mask.any() or not np.isfinite(psf) or psf<=0:
        raise ValueError('Invalid annular image/mask/PSF')
    finite=np.isfinite(data)&np.isfinite(rms)&(rms>0)
    if exclude is None:exclude=np.zeros_like(mask)
    else:exclude=np.asarray(exclude,bool)
    y,x=np.indices(mask.shape);radius=np.hypot(x-center[0],y-center[1]);dr=.5*psf
    bins=np.floor(radius/dr).astype(int)
    background=finite&~mask&~exclude&(radius>max(5*psf,float(np.percentile(radius[mask],90))+2*psf))
    if not background.any():background=finite&~mask&~exclude
    sky=float(np.median(data[background])) if background.any() else 0.
    small=smooth_valid(data-sky,finite&~exclude,psf)
    large=smooth_valid(data-sky,finite&~exclude,3*psf)
    onsmall=[];onlarge=[];noise=[];base=[];control_fractions=[]
    for b in np.unique(bins[mask]):
        ring=(bins==b)&finite
        control=ring&~mask&~exclude&np.isfinite(small)&np.isfinite(large)
        area=ring&mask&np.isfinite(small)&np.isfinite(large)
        fraction=float(control.sum()/max(1,ring.sum()))
        if control.sum()<8 or fraction<.5 or not area.any():continue
        bs=float(np.median(small[control]));bl=float(np.median(large[control]))
        onsmall.extend((small[area]-bs).tolist());onlarge.extend((large[area]-bl).tolist())
        noise.extend(rms[area].tolist());base.extend([bs]*int(area.sum()));control_fractions.append(fraction)
    coverage=len(onsmall)/int(mask.sum())
    result=dict(status='available',mask_pixels=int(mask.sum()),control_pixels=len(onsmall),control_coverage=coverage,
        raw_prominence=None,raw_sharpness=None,raw_contrast_per_pixel_rms=None,raw_positive_fraction=None,ridge_pixels=0,
        method='Raw-only same-radius0.5FWHM bins, unmasked median controls; half/1.5FWHM Gaussian scale-response; top40% small-scale ridge.',
        caveat='Same-exposure descriptive comparison, not sigma/probability. Elliptical foreground and nearby light affect angular contrast. Broad full rings may lack controls; two-scale response is not intrinsic source width.')
    if len(onsmall)<8 or coverage<.5:
        result['status']='insufficient_annular_controls';return result
    ds=np.asarray(onsmall);dl=np.asarray(onlarge);noise=np.asarray(noise);base=np.asarray(base)
    ridge=ds>=np.quantile(ds,.6);result['ridge_pixels']=int(ridge.sum())
    result['raw_positive_fraction']=float(np.mean(ds>noise))
    if ridge.sum()<8:
        result['status']='insufficient_ridge_samples';return result
    result['raw_prominence']=float(np.median(ds[ridge]/(np.abs(base[ridge])+3*noise[ridge])))
    result['raw_contrast_per_pixel_rms']=float(np.median(ds[ridge]/noise[ridge]))
    positive=ridge&(ds>.5*noise)
    if positive.sum()>=8:result['raw_sharpness']=float(np.median(1-dl[positive]/ds[positive]))
    return result
