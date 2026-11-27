"""Read-only finite-frame light profile of the already chosen foreground.

These are descriptors of a saved PSF-convolved model, not intrinsic Re,
stellar mass, foreground reselection, or evidence that an object is a lens.
"""
import numpy as np

VERSION='saved_deflector_light_context_v2_numerical_plane'


def measure_context(model,center,psf_width):
    a=np.asarray(model,float);yy,xx=np.indices(a.shape);dx=xx-center[0];dy=yy-center[1];radius=np.hypot(dx,dy)
    edge=np.zeros(a.shape,bool);edge[[0,-1],:]=True;edge[:,[0,-1]]=True
    basis=np.stack((np.ones(a.shape),dx,dy),axis=-1);coefficient=np.linalg.lstsq(basis[edge],a[edge],rcond=None)[0]
    level=np.einsum('...j,j->...',basis,coefficient);light=np.maximum(a-level,0.);total=float(light.sum())
    if not np.isfinite(a).all() or not total>0 or np.linalg.norm(light)<=np.finfo(float).eps*max(a.shape)*np.linalg.norm(a):return dict(status='unavailable',reason='No positive saved-model light resolved above numerical edge-plane roundoff')
    order=np.argsort(radius.ravel(),kind='stable');r=radius.ravel()[order];cum=np.cumsum(light.ravel()[order]);fractions=(.2,.5,.8)
    measured={f'r{int(q*100)}_px':float(r[min(np.searchsorted(cum,total*q),len(r)-1)]) for q in fractions}
    concentration=measured['r80_px']/measured['r20_px'] if measured['r20_px']>0 else None
    return dict(version=VERSION,status='measured',**measured,r50_psf=measured['r50_px']/psf_width,concentration=concentration,
        edge_plane_coefficients=coefficient.tolist(),edge_model_residual_rms=float(np.sqrt(np.mean((a[edge]-level[edge])**2))),positive_light_sum=total,
        scope='Circular cumulative light of saved PSF-convolved model after boundary-plane reference, within the saved frame. Not intrinsic effective radius or a mass measurement. No original image/model/mask changed.')
