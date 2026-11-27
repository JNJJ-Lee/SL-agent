"""Measurement context and geometric coverage, not source detection."""
import numpy as np
from .numeric_scene_measurements import _validate,_point,aperture_probe
from .local_observation_measurements import covering_points


def probe_neighbourhood(raw,rms,model,residual,pool,xy,psf_fwhm,reference_center=None):
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm);origin=_point(xy)
    if np.shape(pool)!=raw.shape or not np.isin(pool,(0,1)).all():raise ValueError('Matching binary pool required')
    reference=_point(reference_center) if reference_center is not None else None
    samples=[]
    for dy in (-.5,0.,.5):
        for dx in (-.5,0.,.5):
            position=origin+psf_fwhm*np.array([dx,dy])
            if reference is not None and np.linalg.norm(position-reference)>60:
                answer=dict(status='unavailable',reason='outside_bounded_query_domain',not_negative_evidence=True)
            else:answer=aperture_probe(raw,rms,model,residual,position,psf_fwhm,pool)
            samples.append(dict(offset_psf=[dx,dy],xy=position.tolist(),aperture=answer))
    return dict(samples=samples,automatically_relocated=False,source_identity_established=False,
        mask_changed=False,foreground_changed=False,
        limits=['All fixed offsets retained, including negative and unavailable measurements.',
            'No maximum is selected as source or as a new centre. Same-exposure samples are correlated.',
            'Contrast variation can arise from source, foreground gradients or noise; this is query-context information only.'])


def plan_coverage(pool,center_xy,psf_fwhm,existing_xy):
    mask=np.asarray(pool);center=_point(center_xy)
    if mask.ndim!=2 or not np.isin(mask,(0,1)).all() or not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Binary pool and positive PSF required')
    if not (0<=center[0]<mask.shape[1] and 0<=center[1]<mask.shape[0]):raise ValueError('Reference centre outside frame')
    initial=np.asarray(existing_xy,float).reshape(-1,2)
    if not np.isfinite(initial).all():raise ValueError('Finite existing centres required')
    yy,xx=np.where(mask);outer=float(np.max(np.hypot(xx-center[0],yy-center[1]))) if len(xx) else 0.
    radius=min(60.,max(3.*psf_fwhm,outer+psf_fwhm));Y,X=np.indices(mask.shape)
    domain=np.hypot(X-center[0],Y-center[1])<=radius
    points=covering_points(domain,initial,psf_fwhm);added=points[len(initial):]
    return dict(domain_mask=domain,domain_radius_px=radius,initial_positions=len(initial),new_positions_xy=added,
        geometric_covering_radius_px=.75*psf_fwhm,source_recall_established=False,
        full_image_coverage_established=False,
        limits=['Finite disk is a query budget from existing support extent, not an Einstein-radius or ring model.',
            'Geometric centre coverage does not establish signal detection, successful apertures or source recall.',
            'Regions outside the domain remain unexamined by this plan; no negative evidence follows.'])
