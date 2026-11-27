"""Larger observable neighbourhood for a single direct pixel selector."""
import numpy as np
from scipy import ndimage as ndi
OFFSETS=((-8,0),(-4,0),(4,0),(8,0),(0,-8),(0,-4),(0,4),(0,8))
CONTEXT_NAMES=tuple(f'{k}_wide_r{dr}_t{dt}' for k in ('raw','residual') for dr,dt in OFFSETS)

def context_features(data,rms,residual,center,*,psf_fwhm=3.):
    data,rms,residual=[np.asarray(a,float) for a in (data,rms,residual)]
    if data.ndim!=2 or not data.shape==rms.shape==residual.shape or not np.isfinite([data,rms,residual]).all() or np.any(rms<=0):raise ValueError('Wide context requires finite matching science and positive RMS')
    yy,xx=np.indices(data.shape);dx=xx-center[0];dy=yy-center[1];radius=np.maximum(np.hypot(dx,dy),1e-8);cos=dx/radius;sin=dy/radius
    step=np.clip(float(psf_fwhm or 3.)/2,1,3);values=[]
    for a in (data,residual):
        smooth=np.arcsinh(np.clip(ndi.gaussian_filter(a,1.4)/rms,-1000,1000)/3)
        for dr,dt in OFFSETS:values.append(ndi.map_coordinates(smooth,[yy+step*(dr*sin+dt*cos),xx+step*(dr*cos-dt*sin)],order=1,mode='reflect'))
    return np.stack(values,axis=-1).astype(np.float32)
