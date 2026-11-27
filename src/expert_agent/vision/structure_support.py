"""Observed structure roles and bounded support, independent of catalogue grades.

Discovery cores stay intact. A separate, hash-bound measurement aperture may
include neighbouring pixels already observed by SEP. The one preparation
consumer uses the same role for old S, complete C and measured chains.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

POLICY='bounded_observed_support_v1'
FEATURE_NAMES=('log_area','radius','log_snr','axis_ratio','extent','misalignment','local_shape_count','local_tangential_fraction',
    'radial_fractional_width','radial_width_psf','input_radial_contrast_snr','input_radial_positive_fraction','input_radial_control_coverage',
    'core_overlap','raw_log_mean','model_log_mean','residual_fraction','pixel_positive_fraction','components','largest_fraction',
    'existing_fit_support_mean','existing_fit_support_fraction','foreground_axis_ratio','foreground_major_alignment','foreground_axial_alignment',
    'foreground_flattened_major_alignment','foreground_flattened_minor_offset')

def mask_sha(mask):return hashlib.sha256(np.asarray(mask,dtype=np.uint8).tobytes()).hexdigest()

ROLE_ARRAY_KEYS=('data','rms','model','residual','source_protection_weight','source_mask','psf','nucleus_yx','sep_raw_consensus_segmentation')

def array_sha(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()

def input_binding(document,arrays):
    galaxy=document.foreground_galaxy
    cores={}
    for c in document.model_candidates:
        key=f'model_candidate_mask_{c.id}'
        if key not in arrays:raise ValueError('Observed role input core unavailable')
        cores[c.id]=mask_sha(arrays[key])
    return dict(input_array_hashes={k:array_sha(np.asarray(arrays[k],np.uint8) if k=='source_mask' else arrays[k]) for k in ROLE_ARRAY_KEYS if k in arrays},
        input_context=dict(center_xy=list(document.nucleus_xy),foreground_axis_ratio=galaxy.axis_ratio if galaxy else None,
            foreground_position_angle_deg=galaxy.position_angle_deg if galaxy else None,core_mask_hashes=cores,
            measurement_parameters=json.loads(json.dumps(document.provenance.parameters))))

def validate_input_binding(document,arrays):
    namespace=document.supplementary_diagnostics.get('observed_structure_support')
    if not namespace:return
    expected=input_binding(document,arrays)
    if any(namespace.get(k)!=v for k,v in expected.items()):raise ValueError('Observed role scientific input binding mismatch')

def records(document):
    payload=document.supplementary_diagnostics.get('observed_structure_support',{})
    if not payload:return {}
    if payload.get('policy')!=POLICY:raise ValueError('Unknown observed structure support policy')
    rows=payload.get('records',[])
    if len({r['candidate_id'] for r in rows})!=len(rows):raise ValueError('Duplicate observed support records')
    return {r['candidate_id']:r for r in rows}

def measurement_key(document,candidate_id):
    row=records(document).get(candidate_id)
    return row['measurement_mask_key'] if row else f'model_candidate_mask_{candidate_id}'

def validate_measurement_mask(document,candidate,arrays):
    row=records(document).get(candidate.id)
    if not row:return f'model_candidate_mask_{candidate.id}',candidate.pixel_count
    key=f'observed_structure_mask_{candidate.id}'
    if row.get('measurement_mask_key')!=key:raise ValueError('Unexpected observed measurement mask key')
    if f'model_candidate_mask_{candidate.id}' not in arrays or key not in arrays:
        raise ValueError('Observed support core or aperture unavailable')
    core=np.asarray(arrays[f'model_candidate_mask_{candidate.id}'])
    if core.shape!=tuple(document.image_shape) or not np.isin(core,[0,1]).all() or int(core.sum())!=candidate.pixel_count or mask_sha(core)!=row['core_mask_sha256']:
        raise ValueError('Observed support core binding mismatch')
    mask=np.asarray(arrays[key])
    if mask.shape!=core.shape or not np.isin(mask,[0,1]).all() or not np.all(mask[core.astype(bool)]) or mask_sha(mask)!=row['measurement_mask_sha256']:
        raise ValueError('Observed support aperture binding mismatch')
    return key,int(row['measurement_pixels'])

def role_features(mask,measurement,arrays,center,galaxy=None):
    m=measurement
    def value(name):
        v=getattr(m,name,None)
        return float(v) if v is not None and np.isfinite(v) else np.nan
    labels,n=ndi.label(mask,structure=np.ones((3,3),int));sizes=np.bincount(labels.ravel())[1:]
    residual=arrays['residual'][mask];rms=arrays['rms'][mask];raw=arrays['data'][mask];model=arrays['model'][mask]
    support=np.asarray(arrays['source_protection_weight'])[mask]
    yy,xx=np.where(mask);dx=float(xx.mean()-center[0]);dy=float(yy.mean()-center[1]);radius=max(np.hypot(dx,dy),1e-6)
    qratio=float(galaxy.axis_ratio or 1) if galaxy else 1.;pa=float(galaxy.position_angle_deg or 0) if galaxy else 0.;angle=np.radians(pa)
    major=abs(dx*np.cos(angle)+dy*np.sin(angle))/radius;minor=abs(-dx*np.sin(angle)+dy*np.cos(angle))/radius
    covariance=np.cov(np.column_stack((xx,yy)),rowvar=False,bias=True);_,vec=np.linalg.eigh(covariance)
    axial=abs(vec[0,-1]*np.cos(angle)+vec[1,-1]*np.sin(angle))
    return np.asarray([np.log1p(mask.sum()),value('median_radius_px'),np.log1p(max(value('integrated_snr'),0)),value('axis_ratio'),value('angular_extent_deg')/180,value('tangential_misalignment_deg')/90,
        value('local_shape_count'),value('local_tangential_fraction'),value('radial_fractional_width'),value('radial_width_psf'),np.arcsinh(value('input_radial_contrast_snr')/3),
        value('input_radial_positive_fraction'),value('input_radial_control_coverage'),value('subtraction_core_overlap_fraction'),
        np.mean(np.arcsinh(raw/rms/3)),np.mean(np.arcsinh(model/rms/3)),np.median(residual/(abs(raw)+rms)),np.mean(residual>0),n,sizes.max()/mask.sum(),support.mean(),np.mean(support>=.5),
        min(qratio,8),major,axial,(min(qratio,8)-1)*major,(min(qratio,8)-1)*minor],float)

def load_model(path):
    payload=Path(path).read_bytes();model=json.loads(payload.decode('utf-8'))
    if model.get('schema')!='observed_structure_support_v1' or tuple(model['feature_names'])!=FEATURE_NAMES:
        raise ValueError('Observed structure model feature contract mismatch')
    if model.get('inference_reads_human_masks',True) or model.get('reference_grades_read',True):raise ValueError('Observed structure model must be annotation/grade free at inference')
    d=len(FEATURE_NAMES)
    if len(model['median'])!=d or len(model['scale'])!=d or len(model['weights'])!=1+2*d or not np.isfinite(model['weights']).all() or not np.isfinite(model['median']).all() or not np.isfinite(model['scale']).all() or np.any(np.asarray(model['scale'])<=0):
        raise ValueError('Invalid observed structure model parameters')
    if not 0<model['foreground_threshold']<model['compatible_threshold']<1:raise ValueError('Invalid observed role measurement boundaries')
    if model['growth_radius_px']!=1 or model['fit_support_limit']!=.5:raise ValueError('Unvalidated observed support extent')
    return model,hashlib.sha256(payload).hexdigest()

def predict(model,x):
    x=np.asarray(x,float)
    if x.shape[-1]!=len(FEATURE_NAMES):raise ValueError('Observed role feature width mismatch')
    missing=~np.isfinite(x);z=np.where(missing,model['median'],x)
    z=np.clip((z-model['median'])/model['scale'],-8,8)
    design=np.column_stack([np.ones(len(x)),z,missing])
    return expit(design@np.asarray(model['weights']))

def grow_owned_support(candidates,arrays,*,radius=1,weight_limit=.5):
    cores={c.id:np.asarray(arrays['model_candidate_mask_'+c.id],bool) for c in candidates};owned={cid:m.copy() for cid,m in cores.items()}
    seg=np.asarray(arrays['sep_raw_consensus_segmentation'])
    if not cores:return owned
    # Every core takes ownership, including another SEP parent and path-only
    # recovery. A rejected role cannot donate its pixels to a nearby target.
    markers=np.zeros(seg.shape,np.int32)
    for i,c in enumerate(candidates,1):markers[cores[c.id]&(markers==0)]=i
    _,nearest=ndi.distance_transform_edt(markers==0,return_indices=True)
    owners=markers[nearest[0],nearest[1]]
    for i,c in enumerate(candidates,1):
        if c.parent_sep_component_id:
            body=seg==int(c.parent_sep_component_id.replace('SEP',''))
            owned[c.id]|=body&(owners==i)
    result={}
    for cid,core in cores.items():
        allowed=core|(owned[cid]&(ndi.distance_transform_edt(~core)<=radius)&(np.asarray(arrays['source_protection_weight'])<weight_limit))
        result[cid]=ndi.binary_propagation(core,structure=np.ones((3,3),bool),mask=allowed)
    return result

def apply_support(document,arrays,model_path):
    """Measure roles on cores, retain them, remeasure exact bounded apertures."""
    from .candidate_handoff import attach_candidate_review
    model,digest=load_model(model_path)
    if document.band!=model['band'] or document.input_format!=model['input_format']:
        raise ValueError('Observed structure model input domain mismatch')
    result=document.model_copy(deep=True);updated=dict(arrays)
    entries={e.candidate_id:e for e in result.candidate_handoff_review.entries}
    candidates=result.model_candidates
    grown=grow_owned_support(candidates,arrays,radius=model['growth_radius_px'],weight_limit=model['fit_support_limit'])
    rows=[]
    for c in candidates:
        e=entries[c.id];core=np.asarray(arrays['model_candidate_mask_'+c.id],bool);mask=grown[c.id]
        score=None;role='unresolved';feature=None
        if e.measurement is not None:
            feature=role_features(core,e.measurement,arrays,result.nucleus_xy,result.foreground_galaxy)
            score=float(predict(model,feature[None,:])[0])
            role='foreground' if score<model['foreground_threshold'] else 'selection_compatible' if score>=model['compatible_threshold'] else 'unresolved'
        key='observed_structure_mask_'+c.id;updated[key]=mask.astype(np.uint8)
        rows.append(dict(candidate_id=c.id,role=role,score=score,score_is_physical_lens_probability=False,
            core_mask_key='model_candidate_mask_'+c.id,core_mask_sha256=mask_sha(core),core_pixels=int(core.sum()),
            measurement_mask_key=key,measurement_mask_sha256=mask_sha(mask),measurement_pixels=int(mask.sum()),
            discovery_core_measurement=e.measurement.model_dump(mode='json') if e.measurement is not None else None,
            role_feature_values=[float(v) if np.isfinite(v) else None for v in feature] if feature is not None else None))
    result.supplementary_diagnostics['observed_structure_support']=dict(policy=POLICY,model_sha256=digest,
        **input_binding(result,arrays),
        foreground_threshold=model['foreground_threshold'],compatible_threshold=model['compatible_threshold'],growth_radius_px=1,fit_support_limit=.5,
        inference_reads_human_masks=False,reference_grades_read=False,records=rows,
        limits=['Role score is a selection/foreground measurement, not physical lens identity.',
                'Unmarked sources can remain unresolved; matched-filter support is correlated with the same exposure.',
                'One-pixel SEP support does not recover weak signals lacking any discovery core.'])
    result=attach_candidate_review(result,updated,source='live_pipeline')
    current={e.candidate_id:e for e in result.candidate_handoff_review.entries}
    # Keep legacy S as an audit view of the same current aperture, never stale
    # core measurements. The canonical preparation remains the sole consumer.
    structures=[]
    for s in result.structures:
        if len(s.source_candidate_ids)==1 and s.source_candidate_ids[0] in current:
            e=current[s.source_candidate_ids[0]]
            if e.measurement is not None:structures.append(e.measurement.model_copy(update={'id':s.id,'flags':list(dict.fromkeys([*s.flags,*e.measurement.flags]))}))
        else:structures.append(s)
    result.structures=structures
    shape=tuple(result.image_shape)
    for role,key in [('foreground','observed_foreground_role_mask'),('other','observed_selection_support_mask')]:
        masks=[updated[r['measurement_mask_key']].astype(bool) for r in rows if (r['role']=='foreground')==(role=='foreground')]
        updated[key]=(np.logical_or.reduce(masks) if masks else np.zeros(shape,bool)).astype(np.uint8)
    return result,updated
