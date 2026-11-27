"""Separate observed bodies from retained unresolved support, without grading.

A body is a connected part of a supplied, versioned display/measurement mask.
It is not a physical image. An unresolved support patch can mix wings, source
light, foreground and noise; its joint shape must never become ring evidence.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import numpy as np
from scipy import ndimage as ndi
from .numeric_scene_measurements import _validate,_point
CONNECTIVITY=np.ones((3,3),np.uint8)


def _hash(mask):return hashlib.sha256(np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def _record(mask,raw,rms,model,residual,center,legacy_masks):
    yy,xx=np.where(mask);centroid=np.array([xx.mean(),yy.mean()])
    return dict(pixels=int(mask.sum()),mask_sha256=_hash(mask),
        relative_centroid_xy=(centroid-center).tolist(),
        relative_bbox_xyxy=(np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])-np.tile(center,2)).tolist(),
        mask_sum=dict(raw_flux=float(raw[mask].sum()),foreground_flux=float(model[mask].sum()),residual_flux=float(residual[mask].sum()),
            nominal_diagonal_noise=float(np.sqrt(np.square(rms[mask]).sum())),source_only_flux=False,
            masks_and_local_apertures_are_independent=False,foreground_systematic_error='not_calibrated'),
        legacy_peak_units=[uid for uid,old in legacy_masks.items() if np.any(mask&old)],
        local_ids=[],physical_identity='unresolved')


def build_body_support_expression(raw,rms,model,residual,support,body,center_xy,psf_fwhm,legacy_masks=None,body_definition='supplied_body_mask'):
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm);center=_point(center_xy)
    for mask in (support,body):
        if np.shape(mask)!=raw.shape or not np.isin(mask,(0,1)).all():raise ValueError('Matching binary masks required')
    support=np.asarray(support,bool);body=np.asarray(body,bool)
    if np.any(body&~support):raise ValueError('Body must lie within frozen support')
    legacy={}
    for uid,mask in (legacy_masks or {}).items():
        if np.shape(mask)!=raw.shape or not np.isin(mask,(0,1)).all():raise ValueError('Invalid legacy mask')
        legacy[uid]=np.asarray(mask,bool)
    labels,count=ndi.label(body,CONNECTIVITY);bodies=[];body_labels=np.zeros_like(labels)
    order=[]
    for label in range(1,count+1):
        yy,xx=np.where(labels==label);order.append((float(np.hypot(xx.mean()-center[0],yy.mean()-center[1])),label))
    for new,(_,label) in enumerate(sorted(order),1):
        mask=labels==label;body_labels[mask]=new;record=_record(mask,raw,rms,model,residual,center,legacy)
        coords=np.column_stack(np.where(mask)[::-1]);eigen=np.linalg.eigvalsh(np.cov(coords,rowvar=False,bias=True)) if len(coords)>1 else [0,0]
        record.update(id=f'B{new:02d}',label=new,node_type='observed_body',
            mask_geometry=dict(axis_ratio=float(np.sqrt(eigen[1]/eigen[0])) if eigen[0]>1e-8 else None,
                describes='supplied_body_mask_not_intrinsic_source',source_width_established=False),
            physical_connection='unresolved')
        bodies.append(record)
    weak=support&~body;weak_labels,weak_count=ndi.label(weak,CONNECTIVITY);uncertain=[]
    for label in range(1,weak_count+1):
        mask=weak_labels==label;neighbours=sorted(int(x) for x in np.unique(body_labels[ndi.binary_dilation(mask,structure=CONNECTIVITY)]) if x)
        role='independent_weak_support' if not neighbours else ('possible_extension' if len(neighbours)==1 else 'unresolved_between_bodies')
        record=_record(mask,raw,rms,model,residual,center,legacy)
        record.update(id=f'T{label:02d}',label=label,node_type='uncertain_support',
            adjacent_bodies=[f'B{x:02d}' for x in neighbours],spatial_role=role,
            physical_connection='unresolved',joint_shape_is_evidence=False,
            limitation='May mix faint source wings, foreground and noise; adjacency does not establish a connection. Local samples remain separately queryable.')
        uncertain.append(record)
    assert np.array_equal((body_labels>0)|(weak_labels>0),support)
    return dict(schema='body_support_expression_v1',center_xy=center.tolist(),psf_fwhm_px=float(psf_fwhm),
        support_sha256=_hash(support),support_pixels=int(support.sum()),bodies=bodies,uncertain=uncertain,
        body_definition=body_definition,physical_image_count=None,formal_mask_changed=False,
        arrays=dict(body_labels=body_labels.astype(np.int32),uncertain_labels=weak_labels.astype(np.int32)))


def bind_local_observations(expression,observations):
    result=deepcopy(expression);bodies={n['label']:n for n in result['bodies']};weak={n['label']:n for n in result['uncertain']}
    proposals={n['label']:n for n in result.get('weak_proposals',[])}
    for node in list(bodies.values())+list(weak.values())+list(proposals.values()):node['local_ids']=[]
    shape=result['arrays']['body_labels'].shape;center=np.array(result['center_xy'])
    for lid,observation in observations.items():
        x,y=np.rint(center+_point(observation['relative_xy'])).astype(int)
        if not (0<=y<shape[0] and 0<=x<shape[1]):raise ValueError('Local centre outside image')
        a=int(result['arrays']['body_labels'][y,x]);b=int(result['arrays']['uncertain_labels'][y,x])
        w=int(result['arrays']['weak_proposal_labels'][y,x]) if proposals else 0
        node=bodies[a] if a else (proposals[w] if w else weak.get(b))
        if node is None:raise ValueError('Local centre outside body/support expression')
        node['local_ids'].append(lid)
    return result


def _local_summary(observation):
    result={k:deepcopy(observation[k]) for k in ('relative_xy','aperture','colour') if k in observation}
    result['sampling_origin']=observation.get('origin','existing_local_observation')
    if 'colour' not in result:
        result['colour']={band:dict(status='unavailable',reason='no_exact_colour_for_additional_aperture',not_negative_evidence=True) for band in ('NIR_Y','NIR_J','NIR_H')}
    for direction in ('normal','tangent'):
        profile=observation.get(direction,{})
        if profile.get('status')=='measured':
            result[direction]=dict(status='measured',raw_shape=deepcopy(profile['shape']['raw']),
                residual_shape=deepcopy(profile['shape']['residual']),direction_xy=profile.get('direction_xy'))
        else:result[direction]=dict(status='unavailable',reason=profile.get('reason','profile_not_measured_for_this_aperture'),not_negative_evidence=True)
    return result


def numeric_expression(expression,observations):
    """No image arrays, total-pool geometry, identities, or weak-patch shape."""
    units={}
    for node in expression['bodies']+expression.get('weak_proposals',[])+expression['uncertain']:
        value={k:deepcopy(v) for k,v in node.items() if k not in ('id','label','mask_sha256','local_ids')}
        value['local_samples']={lid:_local_summary(observations[lid]) for lid in node['local_ids']}
        units[node['id']]=value
    return dict(units=units,support_pixels=expression['support_pixels'],
        body_definition=expression['body_definition'],physical_image_count=None,
        body_count_is_image_count=False,weak_support_retained=True,
        limitation='Do not infer a ring from full support or uncertain-patch extent. B is an observed connected body, T is unresolved support, not a veto or lens grade.')
