"""Independent weak-peak proposals inside retained support, never lens grades.

The body mask stays fixed. Weak proposals remain uncertain; no source outside
the frozen pool is recovered. Skeletons describe candidate masks, not source
arc lengths. Repeated smoothing and apertures are correlated observations.
"""
from __future__ import annotations
import heapq
import hashlib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import local_maxima,skeletonize
from .numeric_scene_measurements import _validate,_point,aperture_probe
CONNECTIVITY=np.ones((3,3),np.uint8)
NEIGHBOURS=tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)
PARAMETERS=dict(fine_sigma_psf=.5,coarse_sigma_psf=.8,peak_distance_psf=.5,body_gap_psf=.75)


def sample_spine(path_xy,spacing):
    if not path_xy:return []
    positions=np.array([[p['x'],p['y']] for p in path_xy],float)
    distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(positions,axis=0),axis=1))];selected=[0];next_distance=float(spacing)
    for i,distance in enumerate(distances[1:],1):
        if distance>=next_distance:selected.append(i);next_distance=distance+spacing
    if selected[-1]!=len(positions)-1:selected.append(len(positions)-1)
    return [dict(x=int(positions[i,0]),y=int(positions[i,1]),path_index=int(i)) for i in selected]


def maximin_ownership(signal,support,markers):
    signal=np.asarray(signal,float);support=np.asarray(support);markers=np.asarray(markers)
    if signal.ndim!=2 or signal.shape!=support.shape or markers.shape!=signal.shape or not np.isfinite(signal).all():raise ValueError('Matching finite 2D fields required')
    if not np.isin(support,(0,1)).all() or np.any(markers<0) or not np.equal(markers,np.rint(markers)).all():raise ValueError('Binary support and nonnegative integer markers required')
    support=support.astype(bool);fixed=markers>0
    if np.any(fixed&~support):raise ValueError('Markers must be inside support')
    owner=markers.astype(np.int32).copy();capacity=np.full(signal.shape,-np.inf);distance=np.full(signal.shape,np.inf);queue=[]
    for y,x in zip(*np.where(fixed)):
        capacity[y,x]=signal[y,x];distance[y,x]=0;heapq.heappush(queue,(-signal[y,x],0,int(owner[y,x]),int(y),int(x)))
    h,w=signal.shape
    while queue:
        neg,d,label,y,x=heapq.heappop(queue);cap=-neg
        if capacity[y,x]!=cap or distance[y,x]!=d or owner[y,x]!=label:continue
        for dy,dx in NEIGHBOURS:
            ny,nx=y+dy,x+dx
            if not (0<=ny<h and 0<=nx<w and support[ny,nx]) or fixed[ny,nx]:continue
            candidate=min(cap,signal[ny,nx]);steps=d+float(np.hypot(dy,dx))
            better=steps<distance[ny,nx] or (steps==distance[ny,nx] and label<owner[ny,nx])
            if candidate>capacity[ny,nx] or (candidate==capacity[ny,nx] and better):
                owner[ny,nx]=label;capacity[ny,nx]=candidate;distance[ny,nx]=steps;heapq.heappush(queue,(-candidate,steps,label,ny,nx))
    return owner


def mask_spine(mask):
    mask=np.asarray(mask)
    if mask.ndim!=2 or not np.isin(mask,(0,1)).all():raise ValueError('Binary 2D mask required')
    skeleton=skeletonize(mask.astype(bool));labels,n=ndi.label(skeleton,CONNECTIVITY)
    if not n:return dict(path_xy=[],length_px=0.,source_arc_length_established=False,skeleton_components=0)
    sizes=np.bincount(labels.ravel());sizes[0]=0;selected=labels==int(sizes.argmax());points=set(zip(*np.where(selected)))
    def walk(start):
        distances={start:0.};parents={};queue=[(0.,start)]
        while queue:
            distance,point=heapq.heappop(queue)
            if distance!=distances[point]:continue
            y,x=point
            for dy,dx in NEIGHBOURS:
                neighbour=(y+dy,x+dx)
                if neighbour not in points:continue
                value=distance+float(np.hypot(dy,dx))
                if value<distances.get(neighbour,np.inf):distances[neighbour]=value;parents[neighbour]=point;heapq.heappush(queue,(value,neighbour))
        end=max(distances,key=lambda p:(distances[p],p))
        return end,distances,parents
    first,_,_=walk(min(points));end,distances,parents=walk(first);path=[end]
    while path[-1]!=first:path.append(parents[path[-1]])
    path.reverse();endpoints=sum(sum((y+dy,x+dx) in points for dy,dx in NEIGHBOURS)==1 for y,x in points)
    return dict(path_xy=[dict(x=int(x),y=int(y)) for y,x in path],length_px=float(distances[end]),
        source_arc_length_established=False,skeleton_components=int(n),skeleton_pixels=int(skeleton.sum()),
        main_path_covers_all_branches=len(path)==len(points),no_graph_endpoints=endpoints==0,
        describes='principal_path_of_candidate_mask_skeleton_not_intrinsic_arc_or_ring')


def _peaks(score,pool,eligible,psf):
    regional=local_maxima(score,connectivity=2,allow_borders=True)&pool&eligible&(score>0)
    plateaus,n=ndi.label(regional,CONNECTIVITY);parents,_=ndi.label(pool,CONNECTIVITY);candidates=[]
    for label in range(1,n+1):
        yy,xx=np.where(plateaus==label);best=score[yy,xx].max();use=score[yy,xx]==best;yy=yy[use];xx=xx[use]
        i=int(np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2));y=int(yy[i]);x=int(xx[i]);candidates.append((float(best),y,x,int(parents[y,x])))
    candidates.sort(key=lambda p:(-p[0],p[1],p[2]));accepted=[]
    for item in candidates:
        _,y,x,parent=item
        if any(other[3]==parent and np.hypot(y-other[1],x-other[2])<PARAMETERS['peak_distance_psf']*psf for other in accepted):continue
        accepted.append(item)
    return accepted


def propose_weak_structures(raw,rms,model,residual,support,body,center_xy,psf_fwhm):
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm);center=_point(center_xy)
    for mask in (support,body):
        if np.shape(mask)!=raw.shape or not np.isin(mask,(0,1)).all():raise ValueError('Matching binary masks required')
    pool=np.asarray(support,bool);body=np.asarray(body,bool)
    if np.any(body&~pool):raise ValueError('Body outside retained support')
    distance=ndi.distance_transform_edt(~body) if body.any() else np.full(body.shape,np.inf)
    eligible=pool&~body&(distance>=PARAMETERS['body_gap_psf']*psf_fwhm)
    fine=ndi.gaussian_filter(residual/rms,max(.5,PARAMETERS['fine_sigma_psf']*psf_fwhm/2.355),mode='reflect')
    coarse=ndi.gaussian_filter(residual/rms,max(.5,PARAMETERS['coarse_sigma_psf']*psf_fwhm/2.355),mode='reflect')
    fine_peaks=_peaks(fine,pool,eligible,psf_fwhm);coarse_peaks=_peaks(coarse,pool,eligible,psf_fwhm)
    markers,count=ndi.label(body,CONNECTIVITY);seeds=[];rejected=[]
    for height,y,x,parent in fine_peaks:
        aperture=aperture_probe(raw,rms,model,residual,[x,y],psf_fwhm,pool)
        reference_scale=max(abs(float(residual[y,x])),aperture.get('nominal_diagonal_noise',float(rms[y,x])),np.finfo(float).tiny)
        tolerance=np.finfo(float).eps*100*reference_scale
        if aperture['status']=='measured' and aperture['residual_contrast']<=tolerance:
            rejected.append(dict(relative_xy=([x,y]-center).tolist(),reason='nonpositive_local_contrast_retained_as_unresolved'));continue
        matches=[float(np.hypot(y-p[1],x-p[2])/psf_fwhm) for p in coarse_peaks if p[3]==parent]
        label=count+len(seeds)+1;markers[y,x]=label
        seeds.append(dict(id=f'K{len(seeds)+1:03d}',marker=label,xy=[x,y],relative_xy=([x,y]-center).tolist(),
            fine_signal_coordinate=height,coarse_match_distance_psf=min(matches) if matches else None,
            cross_scale_match=bool(matches and min(matches)<=1.),aperture=aperture,
            physical_identity='unresolved',repeated_scales_are_independent=False))
    owner=maximin_ownership(fine,pool,markers);labels=np.zeros_like(owner);proposals=[]
    for seed in seeds:
        pieces,n=ndi.label((owner==seed['marker'])&~body,CONNECTIVITY)
        # Only the connected domain containing its marker is a W proposal.
        # Any detached numerical island remains unresolved T, never deleted.
        piece=int(pieces[seed['xy'][1],seed['xy'][0]])
        if not piece:continue
        mask=pieces==piece;label=len(proposals)+1;labels[mask]=label
        proposals.append(dict(id=f'W{label:02d}',label=label,pixels=int(mask.sum()),seed_ids=[seed['id']],
            spine=mask_spine(mask),physical_identity='unresolved',physical_connection='unresolved',
            is_main_body=False,source_shape_established=False))
    assert not np.any((labels>0)&body) and not np.any((labels>0)&~pool)
    return dict(schema='weak_structure_proposals_v1',parameters=dict(PARAMETERS),seeds=seeds,rejected_seeds=rejected,
        proposals=proposals,main_body_unchanged=True,pool_expanded=False,
        limitation='Independent weak peaks inside the old pool only. Noise/foreground can generate proposals; monotonic or pool-exterior faint signals can remain unproposed.',
        arrays=dict(weak_proposal_labels=labels.astype(np.int32)))


def build_body_weak_support_expression(raw,rms,model,residual,support,body,center_xy,psf_fwhm,weak_result,legacy_masks=None):
    from .body_support_expression import build_body_support_expression,_record
    pool=np.asarray(support,bool);labels=np.asarray(weak_result['arrays']['weak_proposal_labels']);center=_point(center_xy)
    if labels.shape!=pool.shape or np.any((labels>0)&(~pool|np.asarray(body,bool))):raise ValueError('Weak proposals must partition retained non-body support')
    result=build_body_support_expression(raw,rms,model,residual,pool&(labels==0),body,center,psf_fwhm,legacy_masks,
        body_definition='frozen_global19_display_rule_v20261026')
    result['support_pixels']=int(pool.sum());result['support_sha256']=hashlib.sha256(pool.astype(np.uint8).tobytes()).hexdigest()
    result['arrays']['weak_proposal_labels']=labels.astype(np.int32).copy();result['weak_proposals']=[]
    seeds={s['id']:s for s in weak_result['seeds']};body_labels=result['arrays']['body_labels'];uncertain_labels=result['arrays']['uncertain_labels']
    for proposal in weak_result['proposals']:
        mask=labels==proposal['label'];record=_record(mask,raw,rms,model,residual,center,legacy_masks or {})
        near=ndi.binary_dilation(mask,structure=CONNECTIVITY);adjacent=[int(x) for x in np.unique(body_labels[near]) if x]
        sampled=sample_spine(proposal['spine']['path_xy'],psf_fwhm)
        record.update(id=proposal['id'],label=proposal['label'],node_type='weak_proposal',certainty='unresolved',
            adjacent_bodies=[f'B{x:02d}' for x in adjacent],physical_connection='unresolved',source_shape_established=False,
            seed_evidence=[{k:v for k,v in seeds[sid].items() if k not in ('xy','marker')} for sid in proposal['seed_ids']],
            spine_geometry={k:v for k,v in proposal['spine'].items() if k!='path_xy'},
            relative_spine_samples=[dict(relative_xy=([p['x'],p['y']]-center).tolist()) for p in sampled],
            limitation='A weak peak domain is a candidate, not a confirmed arc/source. Its skeleton is mask geometry; noise/foreground and missing support remain possible.')
        result['weak_proposals'].append(record)
    for node in result['uncertain']:
        mask=uncertain_labels==node['label'];near=ndi.binary_dilation(mask,structure=CONNECTIVITY)
        node['adjacent_weak_proposals']=[f'W{x:02d}' for x in np.unique(labels[near]) if x]
    np.testing.assert_array_equal((body_labels>0).astype(int)+(labels>0)+(uncertain_labels>0),pool.astype(int))
    result['schema']='body_weak_support_expression_v1';result['weak_parameters']=dict(weak_result['parameters'])
    return result
