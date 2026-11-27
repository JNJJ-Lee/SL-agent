"""Sampling-coverage diagnostic, not a source detector or lens rule."""
import hashlib
import numpy as np
from scipy import ndimage as ndi


def next_coverage_probe(support,points_xy,psf_fwhm,center_xy):
    raw=np.asarray(support);points=np.asarray(points_xy,float).reshape(-1,2);center=np.asarray(center_xy,float)
    if raw.ndim!=2 or not np.isin(raw,(0,1)).all() or center.shape!=(2,) or not np.isfinite(center).all():raise ValueError('Invalid support or centre')
    if not np.isfinite(points).all() or not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Invalid points or PSF')
    support=raw.astype(bool);y,x=np.indices(support.shape);covered=np.zeros_like(support)
    for point in points:covered|=np.hypot(x-point[0],y-point[1])<=psf_fwhm
    missing=support&~covered;labels,count=ndi.label(missing,np.ones((3,3)));point=None;size=0;digest=None
    if count:
        sizes=np.bincount(labels.ravel());sizes[0]=0;label=int(sizes.argmax());component=labels==label
        yy,xx=np.where(component);distance=(xx-xx.mean())**2+(yy-yy.mean())**2;index=int(np.argmin(distance))
        point=[int(xx[index]),int(yy[index])];size=int(sizes[label]);digest=hashlib.sha256(component.astype(np.uint8).tobytes()).hexdigest()
    return dict(unmeasured_support_pixels=int(missing.sum()),largest_unmeasured_component_pixels=size,
        component_hash=digest,point_xy=point,relative_xy=(np.array(point)-center).tolist() if point else None,
        geometry_only=True,source_or_arc_established=False,
        limitation='A geometric sampling gap is not necessarily a real source or the most important missing feature.')
