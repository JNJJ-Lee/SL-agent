"""Research-only 2D patch attention; never a foreground fit or lens grade."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

FEATURE_COUNT=296


def patch_features(raw,rms,model,residual,center_xy,psf_fwhm,points_xy):
    arrays=[np.asarray(a,float) for a in (raw,rms,model,residual)]
    if arrays[0].ndim!=2 or any(a.shape!=arrays[0].shape or not np.isfinite(a).all() for a in arrays) or (arrays[1]<=0).any():
        raise ValueError('Finite matching science and positive RMS required')
    if not np.allclose(arrays[0]-arrays[2],arrays[3],rtol=1e-9,atol=1e-12):raise ValueError('Unbound science planes')
    points=np.asarray(points_xy,float).reshape(-1,2);center=np.asarray(center_xy,float)
    if not np.isfinite(points).all() or center.shape!=(2,) or not np.isfinite(center).all() or not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Finite coordinates and PSF required')
    y,x=np.mgrid[-3:4,-3:4];offset=np.column_stack([x.ravel(),y.ravel()]);columns=[]
    planes=[np.arcsinh(np.clip(a/arrays[1],-1000,1000)/3) for a in (arrays[0],arrays[2],arrays[3])]
    for step in (.5,1.):
        coords=points[:,None,:]+offset[None,:,:]*(step*psf_fwhm)
        if (coords<0).any() or (coords[:,:,0]>raw.shape[1]-1).any() or (coords[:,:,1]>raw.shape[0]-1).any():raise ValueError('Patch crosses native image edge')
        for plane in planes:columns.append(ndi.map_coordinates(plane,[coords[:,:,1],coords[:,:,0]],order=1,mode='nearest'))
    radius=np.linalg.norm(points-center,axis=1)
    columns.extend([np.log1p(radius/3)[:,None],np.minimum((radius/30)**2,100)[:,None]])
    return np.concatenate(columns,axis=1).astype(np.float32)


def initial_parameters(features,hidden,seed=281030):
    rng=np.random.default_rng(seed)
    return np.r_[rng.normal(0,.05,features*hidden),np.zeros(hidden),rng.normal(0,.1,hidden),0.]


def decode(v,d,hidden):
    return v[:d*hidden].reshape(d,hidden),v[d*hidden:d*hidden+hidden],v[d*hidden+hidden:-1],v[-1]


def loss_gradient(v,x,y,w,hidden,regularization):
    a,b,c,bias=decode(v,x.shape[1],hidden);features=np.tanh(x@a+b);logits=features@c+bias
    error=w*(expit(logits)-y);upstream=error[:,None]*c*(1-features*features)
    loss=float(np.sum(w*(np.logaddexp(0,logits)-y*logits))+.5*regularization*(np.square(a).sum()+np.square(c).sum()))
    gradient=np.r_[(x.T@upstream+regularization*a).ravel(),upstream.sum(axis=0),features.T@error+regularization*c,error.sum()]
    return loss,gradient


def predict_focus(model,x):
    x=np.asarray(x,float);mean=np.asarray(model['mean']);scale=np.asarray(model['scale'])
    if x.ndim!=2 or x.shape[1]!=len(mean) or not np.isfinite(x).all() or np.any(scale<=0):raise ValueError('Focus model feature contract mismatch')
    z=np.clip((x-mean)/scale,-12,12);a,b,c,bias=decode(np.asarray(model['parameters']),x.shape[1],model['hidden'])
    return expit(np.tanh(z@a+b)@c+bias)


def augment_patches(x,rng):
    """D4 transforms of training patch channels; radius scalars stay fixed."""
    result=x.copy();patch=result[:,:294].reshape(-1,2,3,7,7)
    transforms=rng.integers(0,8,len(result))
    for t in range(8):
        indices=np.flatnonzero(transforms==t)
        if not len(indices):continue
        value=np.rot90(patch[indices],t%4,axes=(-2,-1))
        if t>=4:value=value[...,::-1]
        patch[indices]=value
    return result
