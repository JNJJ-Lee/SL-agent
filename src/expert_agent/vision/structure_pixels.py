"""Direct observable pixel selection. No SEP seeds, labels, IDs or arc groups."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

SCALES=(.7,1.4,2.8,5.6)
OFFSETS=((-2,0),(-1,0),(1,0),(2,0),(0,-2),(0,-1),(0,1),(0,2),(-1,-1),(-1,1),(1,-1),(1,1))
FEATURE_NAMES=('raw_snr','model_snr','residual_snr')+tuple(f'{k}_smooth{s}' for s in SCALES for k in ('raw','residual','model','residual_matched'))+(
    'raw_radial_excess','residual_radial_excess','radius_log','radius_squared','residual_fraction','fit_support','fit_support_smooth')+tuple(
    f'{k}_gradient{s}_{direction}' for s in (1.,2.) for k in ('raw','residual') for direction in ('radial','tangential'))+tuple(
    f'{k}_context_r{dr}_t{dt}' for k in ('raw','residual') for dr,dt in OFFSETS)

def crop_slices(shape,center,half=64):
    cx,cy=center
    return (slice(max(0,int(cy)-half),min(shape[0],int(cy)+half+1)),slice(max(0,int(cx)-half),min(shape[1],int(cx)+half+1)))

def training_targets(protection,foreground,ignore):
    p=np.asarray(protection,bool)&~np.asarray(ignore,bool);fg=np.asarray(foreground,bool)&~np.asarray(ignore,bool)
    negative=(ndi.distance_transform_edt(fg)>2)&(ndi.distance_transform_edt(~p)>2)
    y=np.full(p.shape,-1,np.int8);y[negative]=0;y[p]=1
    return y

def null_observation(model,rms,*,seed,correlated=False):
    """Explicit synthetic no-source control, never a label on real blank sky."""
    rng=np.random.default_rng(seed);white=rng.normal(size=np.shape(model))
    if correlated:
        s=.65;t=np.arange(-int(4*s+.5),int(4*s+.5)+1);k=np.exp(-t*t/(2*s*s));k/=k.sum()
        smooth=ndi.convolve1d(ndi.convolve1d(white,k,axis=0,mode='reflect'),k,axis=1,mode='reflect')/np.square(k).sum()
        white=(white+smooth)/np.sqrt(2+2*k[len(k)//2]**2/np.square(k).sum())
    residual=np.asarray(rms)*white
    return np.asarray(model)+residual,residual

def features(data,rms,model,residual,center,fit_support,*,psf_fwhm=3.):
    data,rms,model,residual=[np.asarray(a,float) for a in (data,rms,model,residual)]
    if not (data.shape==rms.shape==model.shape==residual.shape==np.shape(fit_support)) or data.ndim!=2:raise ValueError('Pixel selector science shapes disagree')
    if not np.isfinite([data,rms,model,residual]).all() or not (rms>0).all():raise ValueError('Pixel selector requires finite science and positive RMS')
    yy,xx=np.indices(data.shape);cx,cy=center;dx=xx-cx;dy=yy-cy;radius=np.hypot(dx,dy);cos=dx/np.maximum(radius,1e-8);sin=dy/np.maximum(radius,1e-8)
    scaled=lambda v:np.arcsinh(np.clip(v,-1000,1000)/3)
    values=[scaled(data/rms),scaled(model/rms),scaled(residual/rms)];smooth={}
    for s in SCALES:
        raw=ndi.gaussian_filter(data,s);res=ndi.gaussian_filter(residual,s);fore=ndi.gaussian_filter(model,s);smooth[s]=(raw,res)
        t=np.arange(-int(4*s+.5),int(4*s+.5)+1);k=np.exp(-t*t/(2*s*s));k/=k.sum()
        variance=ndi.convolve1d(ndi.convolve1d(rms*rms,k*k,axis=0,mode='reflect'),k*k,axis=1,mode='reflect')
        values.extend([scaled(raw/rms),scaled(res/rms),scaled(fore/rms),scaled(res/np.sqrt(np.maximum(variance,1e-24)))])
    indices=np.floor(radius).astype(int)
    for a in (data,residual):
        med=np.zeros(indices.max()+1)
        for i in range(len(med)):
            use=indices==i
            if use.any():med[i]=np.median(a[use])
        values.append(scaled((a-med[indices])/rms))
    values.extend([np.log1p(radius/3),np.minimum((radius/30)**2,100),np.clip(residual/(abs(data)+rms),-3,3),np.asarray(fit_support),ndi.gaussian_filter(np.asarray(fit_support,float),2)])
    for s in (1.,2.):
        for a in (data,residual):
            gx=ndi.gaussian_filter(a,s,order=(0,1));gy=ndi.gaussian_filter(a,s,order=(1,0))
            values.extend([scaled((gx*cos+gy*sin)/rms),scaled((gx*sin-gy*cos)/rms)])
    step=np.clip(float(psf_fwhm or 3.)/2,1,3)
    for a in smooth[1.4]:
        a=scaled(a/rms)
        for dr,dt in OFFSETS:
            values.append(ndi.map_coordinates(a,[yy+step*(dr*sin+dt*cos),xx+step*(dr*cos-dt*sin)],order=1,mode='reflect'))
    result=np.stack(values,axis=-1).astype(np.float32)
    if result.shape[-1]!=len(FEATURE_NAMES):raise ValueError('Pixel feature implementation mismatch')
    return result

def predict(model,x):
    if model.get('schema')!='structure_pixel_selector_v1' or tuple(model['feature_names'])!=FEATURE_NAMES:raise ValueError('Pixel feature contract mismatch')
    x=np.asarray(x,float)
    if x.shape[-1]!=len(FEATURE_NAMES):raise ValueError('Pixel feature width mismatch')
    z=np.clip((x-model['mean'])/model['scale'],-12,12)
    if model['kind']=='linear':return expit(model['weights'][0]+z@np.asarray(model['weights'][1:]))
    if model['kind']!='mlp16':raise ValueError('Unknown pixel model kind')
    p=model['parameters'];return expit(np.tanh(z@np.asarray(p['a'])+p['b'])@np.asarray(p['c'])+p['bias'])
