"""Local transported intensity moments and observed orientation coherence.

Inspired by Seidel & Bartelmann (astro-ph/0607547), not a reproduction of its
catalogue or physical-object merging. No per-pixel detection threshold, lens
centre, hand mask or grade is an input. Cell groups remain sampling hypotheses.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import copy
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PARAMETERS=dict(side_psf=[1.5,2.5],spacing_psf=.75,transport_iterations=3,
    step_limit_psf=.5,total_shift_psf=1.,minimum_coherence=.5,edge_correlation=.6,
    minimum_cells=3,minimum_separation_spacing=.25)


def _sample(white, valid, positions, offsets, psf):
    coords=positions[:,None,:]+offsets[None,:,:]
    coverage=ndi.map_coordinates(valid.astype(float),[coords[:,:,1],coords[:,:,0]],order=1,mode='constant',cval=0.)
    values=ndi.map_coordinates(white,[coords[:,:,1],coords[:,:,0]],order=1,mode='constant',cval=0.)
    values=np.divide(values,coverage,out=np.zeros_like(values),where=coverage>1e-12)
    sigma=max(1.,float(np.max(abs(offsets)))*.75)
    spatial=np.exp(-np.sum(offsets**2,axis=1)/(2*sigma*sigma))
    weights=coverage*spatial[None,:]
    design=np.column_stack([np.ones(len(offsets)),offsets/psf])
    gram=np.einsum('ni,ij,ik->njk',weights,design,design)
    rhs=np.einsum('ni,ij,ni->nj',weights,design,values)
    coefficients=np.einsum('nij,nj->ni',np.linalg.pinv(gram),rhs)
    contrast=values-coefficients@design.T
    positive=np.maximum(contrast,0)*weights
    mass=positive.sum(axis=1)
    tolerance=np.maximum(np.max(abs(values),axis=1),1.)*weights.sum(axis=1)*1e-11
    good=(coverage.mean(axis=1)>=.9)&(mass>tolerance)
    centroid=np.divide(positive@offsets,mass[:,None],out=np.zeros((len(mass),2)),where=mass[:,None]>0)
    return positive,mass,centroid,good


def _one_scale(residual, rms, psf, domain, side_psf):
    half=int(np.ceil(side_psf*psf/2));margin=int(np.ceil(2.5*psf/2+psf+1))
    spacing=PARAMETERS['spacing_psf']*psf
    xs=np.arange(margin,residual.shape[1]-margin,spacing);ys=np.arange(margin,residual.shape[0]-margin,spacing)
    X,Y=np.meshgrid(xs,ys);initial=np.column_stack([X.ravel(),Y.ravel()]);positions=initial.copy()
    oy,ox=np.mgrid[-half:half+1,-half:half+1];offsets=np.column_stack([ox.ravel(),oy.ravel()])
    valid=domain&(rms<=np.median(rms)*1e6);white=np.where(valid,residual/rms,0.)
    for _ in range(PARAMETERS['transport_iterations']):
        _,_,shift,good=_sample(white,valid,positions,offsets,psf)
        length=np.linalg.norm(shift,axis=1);shift*=np.minimum(1.,PARAMETERS['step_limit_psf']*psf/np.maximum(length,1e-30))[:,None]
        trial=positions+np.where(good[:,None],shift,0.)
        delta=trial-initial;length=np.linalg.norm(delta,axis=1)
        positions=initial+delta*np.minimum(1.,PARAMETERS['total_shift_psf']*psf/np.maximum(length,1e-30))[:,None]
    positive,mass,centroid,good=_sample(white,valid,positions,offsets,psf)
    dx=offsets[None,:,0]-centroid[:,None,0];dy=offsets[None,:,1]-centroid[:,None,1]
    mxx=np.divide((positive*dx*dx).sum(axis=1),mass,out=np.zeros_like(mass),where=mass>0)
    myy=np.divide((positive*dy*dy).sum(axis=1),mass,out=np.zeros_like(mass),where=mass>0)
    mxy=np.divide((positive*dx*dy).sum(axis=1),mass,out=np.zeros_like(mass),where=mass>0)
    chi=np.hypot(mxx-myy,2*mxy)/np.maximum(mxx+myy,1e-30)
    angle=(.5*np.degrees(np.arctan2(2*mxy,mxx-myy)))%180
    good&=chi>1e-3
    e=np.column_stack([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    ids=np.arange(len(initial)).reshape(X.shape);a=[];b=[]
    for sy,sx in [(0,1),(1,-1),(1,0),(1,1)]:
        lo_y=slice(0,len(ys)-sy);hi_y=slice(sy,len(ys))
        lo_x=slice(max(0,-sx),len(xs)-max(0,sx));hi_x=slice(max(0,sx),len(xs)-max(0,-sx))
        a.extend(ids[lo_y,lo_x].ravel());b.extend(ids[hi_y,hi_x].ravel())
    a=np.asarray(a,int);b=np.asarray(b,int);delta=positions[b]-positions[a];distance=np.linalg.norm(delta,axis=1)
    pair_valid=good[a]&good[b]&(distance>=PARAMETERS['minimum_separation_spacing']*spacing)&(distance<=2.5*spacing)
    agreement=abs(np.sum(e[a]*e[b],axis=1))
    perpendicular_a=abs(e[a,0]*delta[:,1]-e[a,1]*delta[:,0])
    perpendicular_b=abs(e[b,0]*delta[:,1]-e[b,1]*delta[:,0])
    spatial=np.maximum(0,1-np.maximum(perpendicular_a,perpendicular_b)/spacing)
    scores=np.where(pair_valid,agreement*spatial,0.)
    coherence=np.zeros(len(initial));np.add.at(coherence,a,scores);np.add.at(coherence,b,scores);coherence/=8.
    eligible=good&(coherence>=PARAMETERS['minimum_coherence'])
    chosen=eligible[a]&eligible[b]&(scores>=PARAMETERS['edge_correlation'])
    graph=coo_matrix((np.ones(2*chosen.sum()),(np.r_[a[chosen],b[chosen]],np.r_[b[chosen],a[chosen]])),shape=(len(initial),len(initial))).tocsr()
    count,labels=connected_components(graph,directed=False);components=[]
    for label in np.unique(labels[eligible]):
        members=np.flatnonzero((labels==label)&eligible)
        if len(members)<PARAMETERS['minimum_cells']:continue
        extent=float(np.linalg.norm(np.ptp(positions[members],axis=0))/psf)
        statistic=float(np.sum(coherence[members]**2)*min(1.,extent/2))
        components.append(dict(members=members.tolist(),statistic=statistic,processing_span_psf=extent,
            physical_identity='unresolved',joint_shape_is_source_evidence=False))
    return dict(positions_xy=positions,initial_xy=initial,direction_deg=angle,ellipticity=chi,
                direction_valid=good,coherence=coherence,spacing_px=spacing,components=components,
                edges=[(int(i),int(j),float(s)) for i,j,s,v in zip(a,b,scores,pair_valid) if v],
                side_psf=side_psf)


def cell_field(residual,rms,psf_fwhm,domain=None):
    residual=np.asarray(residual,float);rms=np.asarray(rms,float)
    if residual.ndim!=2 or rms.shape!=residual.shape or not np.isfinite(residual).all() or not np.isfinite(rms).all() or (rms<=0).any():raise ValueError('Finite residual and positive RMS required')
    if not np.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Positive finite PSF required')
    domain=np.ones(residual.shape,bool) if domain is None else np.asarray(domain)
    if domain.shape!=residual.shape or not np.isin(domain,(0,1)).all():raise ValueError('Binary matching domain required')
    if min(residual.shape)<8*psf_fwhm:raise ValueError('Frame too small for transported local cells')
    fields=[_one_scale(residual,rms,float(psf_fwhm),domain.astype(bool),s) for s in PARAMETERS['side_psf']]
    output={k:np.concatenate([f[k] for f in fields],axis=0) for k in ('positions_xy','initial_xy','direction_deg','ellipticity','direction_valid','coherence')}
    components=[];edges=[];offset=0
    for f in fields:
        for c in f['components']:components.append(dict(c,members=[i+offset for i in c['members']],side_psf=f['side_psf']))
        edges.extend((a+offset,b+offset,s) for a,b,s in f['edges']);offset+=len(f['positions_xy'])
    return dict(**output,components=components,edges=edges,spacing_px=fields[0]['spacing_px'],
        physical_connection_established=False,unit_count_is_image_count=False,
        source_boundary_established=False,observations_are_independent=False)


def parameter_digest():
    return hashlib.sha256(json.dumps(PARAMETERS,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=8)
def _calibrate(psf,shape,seed,draws):
    from .extension_observations import correlated_noise
    rng=np.random.default_rng(seed);maxima={}
    for sigma in (0.,.7,1.2):
        values=[]
        for _ in range(draws):
            noise=correlated_noise(rng,shape,sigma)
            field=cell_field(noise,np.ones(shape),psf)
            values.append(max((c['statistic'] for c in field['components']),default=0.))
        maxima[str(sigma)]=values
    threshold=max(float(np.quantile(v,.95,method='higher')) for v in maxima.values())
    return dict(schema='coherent_cells_calibration_v1',psf_fwhm_px=psf,shape=list(shape),seed=seed,draws_per_style=draws,
        maxima=maxima,threshold=threshold,parameters=copy.deepcopy(PARAMETERS),parameter_sha256=parameter_digest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        calibration_scope='full_search_simulated_noise_only',source_identity_established=False)


def calibrate_cells(psf_fwhm,shape,seed=281029,draws=64):
    if draws<8:raise ValueError('At least 8 calibration draws required')
    return copy.deepcopy(_calibrate(float(psf_fwhm),tuple(shape),int(seed),int(draws)))


def discover_cells(residual,rms,psf_fwhm,calibration,domain=None):
    if calibration['shape']!=list(np.shape(residual)) or calibration['psf_fwhm_px']!=float(psf_fwhm) or calibration['parameter_sha256']!=parameter_digest():
        raise ValueError('Cell calibration shape/PSF/parameters mismatch')
    if calibration['source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('Cell calibration code changed')
    field=cell_field(residual,rms,psf_fwhm,domain)
    groups=[c for c in field['components'] if c['statistic']>calibration['threshold']]
    selected=sorted({i for c in groups for i in c['members']});cells=[]
    for i in selected:
        cells.append(dict(id=f'C{i:05d}',xy=field['positions_xy'][i].tolist(),initial_xy=field['initial_xy'][i].tolist(),
            direction_deg=float(field['direction_deg'][i]),coherence=float(field['coherence'][i]),
            observed_pattern_ellipticity=float(field['ellipticity'][i]),physical_identity='unresolved'))
    output_groups=[dict(id=f'G{i:03d}',members=[f'C{j:05d}' for j in c['members']],statistic=c['statistic'],
        processing_span_psf=c['processing_span_psf'],side_psf=c['side_psf'],physical_connection='unresolved',
        joint_shape_is_source_evidence=False) for i,c in enumerate(groups,1)]
    return dict(schema='coherent_cells_observation_v1',cells=cells,groups=output_groups,
        threshold=calibration['threshold'],calibration_scope=calibration['calibration_scope'],
        physical_connection_established=False,source_boundary_established=False,observations_are_independent=False,
        limit='Groups are correlated local-pattern hypotheses, not arcs, rings or physical image counts. No gap pixels are filled.',
        arrays={k:field[k] for k in ('positions_xy','initial_xy','direction_deg','ellipticity','direction_valid','coherence')})
