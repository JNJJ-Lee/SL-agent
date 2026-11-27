"""Independent numerical scene measurements; no grades or annotation readers.

Sampling footprints are not source boundaries. Contrast errors exclude fitted
foreground uncertainty and pixel covariance. All physical identities stay open.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np
from scipy import ndimage as ndi
from .relative_structure_boundaries import unmerged_peak_basins,CONNECTIVITY


def _validate(data,rms,model,residual,psf):
    arrays=[np.asarray(v,float) for v in (data,rms,model,residual)]
    shape=arrays[0].shape
    if len(shape)!=2 or any(a.shape!=shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Matching finite 2D arrays required')
    if (arrays[1]<=0).any() or not np.isfinite(psf) or psf<=0:
        raise ValueError('Positive RMS and PSF required')
    if not np.allclose(arrays[0]-arrays[2],arrays[3],rtol=1e-9,atol=1e-12):
        raise ValueError('Data, model and residual are not bound to one subtraction')
    return arrays


def _point(xy):
    value=np.asarray(xy,float)
    if value.shape!=(2,) or not np.isfinite(value).all():raise ValueError('Finite XY point required')
    return value


def aperture_probe(data,rms,model,residual,xy,psf_fwhm,exclude_mask=None):
    data,rms,model,residual=_validate(data,rms,model,residual,psf_fwhm)
    x,y=_point(xy);margin=2.5*psf_fwhm
    unavailable=dict(status='unavailable',not_negative_evidence=True,physical_identity='unresolved')
    if x-margin<0 or y-margin<0 or x+margin>=data.shape[1] or y+margin>=data.shape[0]:
        return dict(unavailable,reason='control_annulus_crosses_image_edge')
    yy,xx=np.indices(data.shape);distance=np.hypot(xx-x,yy-y)
    sigma=max(.5,.65*psf_fwhm/2.355)
    core=np.exp(-.5*(distance/sigma)**2)*(distance<=psf_fwhm)
    annulus=(distance>=1.5*psf_fwhm)&(distance<=margin)
    original=int(annulus.sum())
    if exclude_mask is not None:
        exclude=np.asarray(exclude_mask)
        if exclude.shape!=data.shape or not np.isin(exclude,(0,1)).all():raise ValueError('Invalid control exclusion')
        annulus&=~exclude.astype(bool)
    if annulus.sum()<10:return dict(unavailable,reason='insufficient_control_pixels')
    weight=core/core.sum()-annulus/annulus.sum()
    error=float(np.sqrt(np.sum((weight*rms)**2)))
    values={name:float(np.sum(weight*a)) for name,a in [('raw_contrast',data),('foreground_contrast',model),('residual_contrast',residual)]}
    return dict(status='measured',**values,nominal_diagonal_noise=error,nominal_residual_snr=values['residual_contrast']/error,
        control_pixels=int(annulus.sum()),control_retained_fraction=float(annulus.sum()/max(1,original)),
        aperture_sigma_px=sigma,physical_identity='unresolved',source_only_flux=False,
        foreground_systematic_error='not_calibrated',pixel_covariance_included=False,
        weight_definition='unit Gaussian peak aperture minus unit flat 1.5-2.5 PSF annulus; same weights for data/model/residual')


def polar_probe(data,rms,model,residual,center_xy,radius_px,psf_fwhm,angles=None,exclude_mask=None):
    _validate(data,rms,model,residual,psf_fwhm)
    center=_point(center_xy)
    if not np.isfinite(radius_px) or radius_px<=0:raise ValueError('Positive finite radius required')
    if angles is None:angles=list(range(0,360,15))
    if len(angles)>72 or not len(angles) or not np.isfinite(angles).all():raise ValueError('Invalid angle list')
    samples=[]
    for angle in angles:
        radians=np.radians(float(angle));xy=center+radius_px*np.array([np.cos(radians),np.sin(radians)])
        samples.append(dict(angle_deg=float(angle),**aperture_probe(data,rms,model,residual,xy,psf_fwhm,exclude_mask)))
    return dict(status='measured',radius_px=float(radius_px),samples=samples,physical_identity='unresolved',
        samples_are_independent=False,ring_or_arc_established=False,
        interpretation='sampling directions, not detected arc members; a positive sample is local contrast, not lens evidence')


def _hash(mask):return hashlib.sha256(np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def build_scene(data,rms,model,residual,support,center_xy,psf_fwhm):
    data,rms,model,residual=_validate(data,rms,model,residual,psf_fwhm)
    center=_point(center_xy);support=np.asarray(support)
    if support.shape!=data.shape or not np.isin(support,(0,1)).all():raise ValueError('Binary support required')
    support=support.astype(bool)
    signal=ndi.gaussian_filter(residual/rms,max(.5,.5*psf_fwhm/2.355),mode='reflect')
    basins,seeds=unmerged_peak_basins(signal,support,psf_fwhm)
    parents,_=ndi.label(support,CONNECTIVITY);units=[];registry={}
    for label,(peak,y,x) in enumerate(seeds,1):
        uid=f'U{label:02d}';mask=basins==label;registry[uid]=mask
        yy,xx=np.where(mask);relative=np.array([x,y])-center
        units.append(dict(id=uid,shared_support_parent=int(parents[y,x]),sampling_pixels=int(mask.sum()),
            relative_peak_xy=relative.tolist(),radius_px=float(np.hypot(*relative)),polar_angle_deg=float(np.degrees(np.arctan2(relative[1],relative[0]))%360),
            sampling_bbox_relative_xyxy=[float(xx.min()-center[0]),float(yy.min()-center[1]),float(xx.max()+1-center[0]),float(yy.max()+1-center[1])],
            sampling_mask_hash=_hash(mask),smoothed_peak_coordinate=peak,
            aperture=aperture_probe(data,rms,model,residual,[x,y],psf_fwhm,support),
            colour=dict(status='unavailable',reason='no_exact_aperture_multiband_measurement',not_negative_evidence=True),
            intrinsic_width=dict(status='unavailable',reason='sampling_footprint_is_not_source_width',not_negative_evidence=True),
            physical_identity='unresolved'))
    contacts={}
    for y,x in zip(*np.where(support)):
        for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
            ny,nx=y+dy,x+dx
            if not (0<=ny<support.shape[0] and 0<=nx<support.shape[1] and support[ny,nx]):continue
            a,b=sorted((int(basins[y,x]),int(basins[ny,nx])))
            if a==b:continue
            saddle=min(signal[y,x],signal[ny,nx]);key=(a,b)
            if key not in contacts or saddle>contacts[key][0]:contacts[key]=(float(saddle),[(x+nx)/2,(y+ny)/2])
    relations=[]
    for (a,b),(saddle,xy) in sorted(contacts.items()):
        relations.append(dict(id=f'R{len(relations)+1:02d}',members=[f'U{a:02d}',f'U{b:02d}'],
            relation='adjacent_sampling_basins',saddle_coordinate=saddle,relative_saddle_xy=(np.asarray(xy)-center).tolist(),
            physical_connection='unresolved',same_image_not_established=True))
    return dict(schema='numeric_scene_pilot_v1',psf_fwhm_px=float(psf_fwhm),units=units,relations=relations,
        sampling_support_pixels=int(support.sum()),unit_count_is_physical_image_count=False,
        measurement_limits=['Foreground model and residual derive from the same exposure; not independent evidence.',
            'Aperture contrast is not source-only flux; foreground curvature and neighbours can contaminate it.',
            'Nominal noise omits correlated noise, search trials and foreground-fit uncertainty.',
            'Sampling bounds are not measured source shape or a demonstrated ring.',
            'Colour and intrinsic width are not measured by this pilot aperture tool.'],grade=None),registry


def execute_request(request,data,rms,model,residual,support,center_xy,psf_fwhm):
    """Bounded read-only supplemental measurements; support is NOT a search wall."""
    if set(request)-{'id','scene_id','tool','arguments','question'}:raise ValueError('Unknown request fields')
    arguments=request.get('arguments',{});tool=request.get('tool');center=_point(center_xy)
    if tool=='polar_profile':
        if set(arguments)!={'radius_px'}:raise ValueError('Invalid polar arguments')
        radius=float(arguments['radius_px'])
        if not .5*psf_fwhm<=radius<=50:raise ValueError('Requested radius outside pilot measurement domain')
        return polar_probe(data,rms,model,residual,center,radius,psf_fwhm,exclude_mask=support)
    if tool=='aperture_contrast':
        if set(arguments)!={'relative_xy'}:raise ValueError('Invalid aperture arguments')
        relative=_point(arguments['relative_xy'])
        if np.hypot(*relative)>60:raise ValueError('Requested location outside pilot measurement domain')
        return aperture_probe(data,rms,model,residual,center+relative,psf_fwhm,exclude_mask=support)
    if tool=='colour_measurement':
        return dict(status='unavailable',reason='exact_unit_multiband_photometry_not_implemented',not_negative_evidence=True)
    if tool=='local_profile':
        if set(arguments)!={'relative_xy','direction_xy'}:raise ValueError('Invalid local profile arguments')
        relative=_point(arguments['relative_xy'])
        if np.hypot(*relative)>60:raise ValueError('Requested location outside pilot measurement domain')
        from .local_observation_measurements import directional_profile
        profile=directional_profile(data,rms,model,residual,center+relative,arguments['direction_xy'],psf_fwhm)
        def numeric_keys(value):
            if isinstance(value,dict):
                return {('plane_'+k if k in ('raw','foreground','residual') else k):numeric_keys(v) for k,v in value.items()}
            if isinstance(value,list):return [numeric_keys(v) for v in value]
            return value
        return numeric_keys(profile)
    raise ValueError('Unknown supplemental tool')
