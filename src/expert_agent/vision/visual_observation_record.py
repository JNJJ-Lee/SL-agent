"""One replayable numeric observation record and read-only local tools.

Private arrays stay beside the record, never inside the anonymous packet. Old
processing masks are preserved and local units are not physical images.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .extension_observations import discover_extensions, local_parts
from .numeric_scene_measurements import _validate, _point, aperture_probe
from .local_observation_measurements import directional_profile


def array_hash(a):
    a=np.asarray(a)
    h=hashlib.sha256(str((a.shape,str(a.dtype))).encode());h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _numeric_profile(value):
    if isinstance(value,dict):
        return {('plane_'+k if k in ('raw','foreground','residual') else k):_numeric_profile(v) for k,v in value.items()}
    if isinstance(value,list):return [_numeric_profile(v) for v in value]
    return value


def _json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Unsupported coordinate metadata: {type(value).__name__}')


def observe_arrays(raw, rms, model, residual, support, body, center_xy, psf_fwhm, calibration, domain=None, alternatives=None, coordinate_context=None):
    raw,rms,model,residual=_validate(raw,rms,model,residual,psf_fwhm);center=_point(center_xy)
    expected_kernel_psf=float(np.ceil(2*psf_fwhm)/2)
    if calibration['psf_fwhm']!=expected_kernel_psf:raise ValueError('Actual PSF and calibrated filter PSF violate the declared half-pixel policy')
    support=np.asarray(support);body=np.asarray(body)
    if support.shape!=raw.shape or body.shape!=raw.shape or not np.isin(support,(0,1)).all() or not np.isin(body,(0,1)).all() or np.any(body.astype(bool)&~support.astype(bool)):
        raise ValueError('Binary old masks with body inside support required')
    domain=np.ones(raw.shape,bool) if domain is None else np.asarray(domain,bool)
    ext=discover_extensions(raw,rms,model,residual,domain,calibration['psf_fwhm'],calibration)
    arrays=dict(raw=raw.copy(),rms=rms.copy(),model=model.copy(),residual=residual.copy(),
                legacy_pool=support.astype(bool).copy(),legacy_body=body.astype(bool).copy(),domain=domain.copy(),
                **{k:np.asarray(v).copy() for k,v in ext['arrays'].items()})
    alternative_keys=[]
    for i,alternative in enumerate(alternatives or []):
        value=np.asarray(alternative,float)
        if value.shape!=raw.shape or not np.isfinite(value).all():raise ValueError('Invalid alternative foreground')
        key=f'alternative_foreground_{i}';arrays[key]=value.copy();alternative_keys.append(key)
    labels,body_points,body_budget=local_parts(body.astype(bool),arrays['search_statistic'],psf_fwhm)
    arrays['legacy_local_labels']=labels
    initial=[(xy,['legacy_body']) for xy in body_points]
    for p in ext['parts']:
        point=np.asarray(p['xy'],float)
        near=next((j for j,(xy,_) in enumerate(initial) if np.linalg.norm(np.asarray(xy)-point)<.25*psf_fwhm),None)
        if near is not None:initial[near][1].append('extension_search')
        else:initial.append((p['xy'],['extension_search']))
    uncertain=support.astype(bool)&~body.astype(bool)
    retained_labels,retained_points,retained_budget=local_parts(uncertain,arrays['search_statistic'],psf_fwhm)
    arrays['retained_local_labels']=retained_labels
    for xy in retained_points:
        near=next((j for j,(p,_) in enumerate(initial) if np.linalg.norm(np.asarray(p)-xy)<.25*psf_fwhm),None)
        if near is not None:initial[near][1].append('retained_unresolved_support')
        else:initial.append((xy,['retained_unresolved_support']))
    initial.sort(key=lambda value:0 if 'legacy_body' in value[1] else (1 if 'retained_unresolved_support' in value[1] else 2))
    budget_exceeded=body_budget or retained_budget or ext['budget_exceeded'] or len(initial)>256
    units={}
    for xy,origins in initial[:256]:
        x,y=map(int,xy);sid='O'+hashlib.sha256(f'{x},{y}'.encode()).hexdigest()[:10]
        direction=float(arrays['direction_deg'][y,x]) if arrays['valid'][y,x] else None
        units[sid]=dict(relative_xy=(np.array([x,y])-center).tolist(),discovery_origins=origins,
            aperture=aperture_probe(raw,rms,model,residual,[x,y],psf_fwhm,support),
            orientation=dict(status='measured' if direction is not None else 'unavailable',direction_deg=direction,
                definition='selected_local_compensated_filter_direction_not_source_major_axis',search_selection_included=True),
            processing_footprint_is_source_boundary=False,
            uncertainty=dict(location='located',extent='local_processing_support_only',boundary='source_boundary_not_established',
                width='not_measured',identity='unresolved',connection='unresolved',
                foreground='same_position_subtraction_available_systematic_error_not_calibrated'),
            colour=dict(status='unavailable',reason='common_PSF_photometry_not_attached',not_negative_evidence=True))
    relations={}
    keys=list(units)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            pa=np.asarray(units[a]['relative_xy']);pb=np.asarray(units[b]['relative_xy'])
            if np.linalg.norm(pb-pa)<=3*psf_fwhm:
                rid=f'R{len(relations)+1:04d}'
                relations[rid]=_pair(units[a],units[b],arrays,center,psf_fwhm)
                relations[rid]['members']=[a,b]
    yy,xx=np.indices(raw.shape);referenced=np.zeros(raw.shape,bool)
    for unit in units.values():
        x,y=np.asarray(unit['relative_xy'])+center
        referenced|=(xx-x)**2+(yy-y)**2<=(1.5*psf_fwhm)**2+1e-10
    unreferenced=support.astype(bool)&~referenced
    pending_labels,pending_count=ndi.label(unreferenced,np.ones((3,3)));pending=[]
    for label in range(1,pending_count+1):
        y,x=np.where(pending_labels==label)
        pending.append(dict(id=f'P{label:03d}',pixels=len(x),
            relative_centroid_xy=[float(x.mean()-center[0]),float(y.mean()-center[1])],
            relative_bbox_xyxy=[float(x.min()-center[0]),float(y.min()-center[1]),float(x.max()+1-center[0]),float(y.max()+1-center[1])],
            status='retained_location_pending_local_measurement',not_negative_evidence=True,source_boundary_established=False))
    binding={k:array_hash(v) for k,v in arrays.items()}
    context=coordinate_context or dict(full_science_offset_xy=None,origin='lower',sky_orientation_established=False,scope='array_coordinates_only')
    context=json.loads(json.dumps(context,default=_json_scalar,allow_nan=False))
    record=dict(schema='visual_observation_record_v1',center_xy=center.tolist(),shape=list(raw.shape),psf_fwhm_px=float(psf_fwhm),
        binding=binding,units=units,relations=relations,alternative_foreground_keys=alternative_keys,
        coordinate_context=context,pending_support=pending,
        discovery=dict(profile=ext['profile'],threshold=ext['threshold'],background=ext['background'],kernel_psf_fwhm_px=calibration['psf_fwhm'],
            calibration_sha256=hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest(),
            candidate_pixels=ext['candidate_pixels'],budget_exceeded=budget_exceeded),
        coverage=dict(valid_search_pixels=int(arrays['valid'].sum()),domain_pixels=int(domain.sum()),
            extension_pixels_outside_old_pool=int((arrays['candidate_mask']&~support.astype(bool)).sum()),
            missed_structures_established=False,domain_exterior_is_negative_evidence=False,
            old_pool_pixels_retained=int(support.sum()),old_body_pixels_retained=int(body.sum())),
        old_masks_changed=False,unit_count_is_image_count=False,grade=None,
        limitations=['Local filters and apertures share the same exposure and are correlated.',
            'Proposal pixels, local orientation and adjacency do not establish a physical arc/ring/source.',
            'Aperture nominal noise omits native covariance and fitted foreground error.',
            'Robust search background can be contaminated by foreground and high source occupancy.',
            'Unlocated signal is still a discovery failure, not fuzzy detection.'])
    record['coverage']['unreferenced_old_support_pixels']=int(unreferenced.sum())
    record['support_geometry']=_support_geometry(record,arrays)
    record['binding']={k:array_hash(v) for k,v in arrays.items()}
    record['context_sha256']=context_digest(record)
    return record,arrays


def _support_geometry(record,arrays):
    """Geometry of complete processing support, never an inferred source mask."""
    from scipy.spatial import cKDTree
    units=record['units'];keys=list(units);center=np.asarray(record['center_xy']);psf=record['psf_fwhm_px']
    yy,xx=np.where(arrays['legacy_pool']);xy=np.column_stack([xx,yy]);owners=np.full(len(xy),-1,int)
    if keys and len(xy):
        distance,index=cKDTree([np.asarray(units[k]['relative_xy'])+center for k in keys]).query(xy)
        owners=np.where(distance<=1.5*psf+1e-10,index,-1)
    labels=np.zeros(arrays['legacy_pool'].shape,np.int32);labels[yy,xx]=owners+1
    arrays['complete_support_local_labels']=labels
    for i,k in enumerate(keys):
        points=xy[owners==i]-center;count=len(points)
        descriptor=dict(pixels=count,radial_quantiles_px=None,relative_centroid_xy=None,
            moment_direction_deg=None,moment_anisotropy=None,definition='geometry_of_local_processing_pixels_not_source_shape',
            boundary_established=False)
        if count:
            descriptor['relative_centroid_xy']=points.mean(axis=0).tolist()
            descriptor['radial_quantiles_px']=np.quantile(np.linalg.norm(points,axis=1),[.1,.5,.9]).tolist()
            q=points-points.mean(axis=0);cov=q.T@q/count
            values,vectors=np.linalg.eigh(cov);total=float(values.sum())
            if total>0:
                descriptor['moment_anisotropy']=float((values[1]-values[0])/total)
                if values[1]-values[0]>total*1e-3:
                    descriptor['moment_direction_deg']=float(np.degrees(np.arctan2(vectors[1,1],vectors[0,1]))%180)
        units[k]['support_geometry']=descriptor
    contacts={}
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        ay=slice(0,labels.shape[0]-dy);by=slice(dy,labels.shape[0]);ax=slice(max(0,-dx),labels.shape[1]-max(0,dx));bx=slice(max(0,dx),labels.shape[1]-max(0,-dx))
        a=labels[ay,ax];b=labels[by,bx];valid=(a>0)&(b>0)&(a!=b)
        for lo,hi in zip(np.minimum(a[valid],b[valid]),np.maximum(a[valid],b[valid])):
            key=(int(lo)-1,int(hi)-1);contacts[key]=contacts.get(key,0)+1
    return dict(assigned_pixels=int((owners>=0).sum()),pending_pixels=int((owners<0).sum()),
        local_partition_definition='nearest_retained_measurement_within_1.5_PSF; no source boundary or physical merge',
        adjacency=[dict(members=[keys[a],keys[b]],pixel_contacts=count,kind='processing_pixel_contact',same_source_established=False,
            physical_connection='unresolved') for (a,b),count in sorted(contacts.items())],
        physical_ring_status='not_inferred',physical_image_count=None,
        limits='A continuous processing mask may contain distinct sources, foreground light or noise; local radius quantiles are not an Einstein radius.')


def _pair(a,b,arrays,center,psf):
    pa=np.asarray(a['relative_xy']);pb=np.asarray(b['relative_xy']);gap=(pa+pb)/2
    da=a['orientation']['direction_deg'];db=b['orientation']['direction_deg']
    difference=float(abs((da-db+90)%180-90)) if da is not None and db is not None else None
    return dict(distance_px=float(np.linalg.norm(pb-pa)),direction_difference_deg=difference,
        midpoint_relative_xy=gap.tolist(),midpoint_aperture=aperture_probe(arrays['raw'],arrays['rms'],arrays['model'],arrays['residual'],center+gap,psf,arrays['legacy_pool']),
        kind='local_geometry_and_midpoint_contrast',physical_connection='unresolved',same_source_established=False,
        limitation='Straight midpoint may lie off a curved extension. This is not a continuity test or a filled path.')


def context_digest(record):
    value=dict(center_xy=record['center_xy'],shape=record['shape'],psf=record['psf_fwhm_px'],
               coordinate_context=record['coordinate_context'],
               units={k:dict(relative_xy=v['relative_xy'],orientation=v['orientation']) for k,v in record['units'].items()},
               alternative_foreground_keys=record['alternative_foreground_keys'],support_geometry=record.get('support_geometry'),
               local_support_geometry={k:v.get('support_geometry') for k,v in record['units'].items()})
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def verify_binding(record,arrays):
    if record.get('context_sha256')!=context_digest(record):raise ValueError('Observation context changed or unbound')
    for key,expected in record['binding'].items():
        if key not in arrays or array_hash(arrays[key])!=expected:raise ValueError(f'Observation arrays changed: {key}')


def measure_request(record, arrays, request):
    verify_binding(record,arrays)
    tool=request['tool'];center=np.asarray(record['center_xy']);psf=record['psf_fwhm_px']
    if tool=='measure_path':
        vertices=np.asarray(request['relative_vertices_xy'],float)
        if vertices.ndim!=2 or vertices.shape[1]!=2 or not 2<=len(vertices)<=64 or not np.isfinite(vertices).all():
            raise ValueError('A finite polyline of 2 to 64 relative vertices required')
        if np.linalg.norm(np.diff(vertices,axis=0),axis=1).sum()>256*psf:raise ValueError('Path measurement budget exceeded')
        points=[vertices[0]]
        for a,b in zip(vertices[:-1],vertices[1:]):
            count=max(1,int(np.ceil(np.linalg.norm(b-a)/(.5*psf))))
            points.extend(a+(b-a)*t/count for t in range(1,count+1))
        samples=[]
        for point in points:
            answer=measure_request(record,arrays,dict(tool='measure_region',relative_xy=point.tolist()))
            samples.append(dict(relative_xy=point.tolist(),**{k:v for k,v in answer.items() if k!='relative_xy'}))
        measured=sum(v['status']=='measured' for v in samples)
        status='measured' if measured==len(samples) else ('partial' if measured else 'unavailable')
        return dict(status=status,measured_samples=measured,total_samples=len(samples),samples=samples,physical_connection='unresolved',path_is_detected_curve=False,
            path_definition='requested_polyline; native_apertures_at_actual_positions; no ellipse or pixel restoration',
            independent_evidence_count=None,aggregate_snr=None,mask_changed=False,
            limits='Samples share pixels/exposure and foreground; a requested path is not evidence that the complete curve exists.')
    if tool=='compare_parts':
        a,b=request['members']
        return _pair(record['units'][a],record['units'][b],arrays,center,psf)
    relative=_point(request.get('relative_xy',[0,0]));xy=center+relative;x,y=np.rint(xy).astype(int)
    if not(0<=y<arrays['raw'].shape[0] and 0<=x<arrays['raw'].shape[1]) or not arrays['domain'][y,x]:
        return dict(status='unavailable',reason='outside_declared_domain',not_negative_evidence=True)
    if tool=='measure_region':
        a=aperture_probe(arrays['raw'],arrays['rms'],arrays['model'],arrays['residual'],xy,psf,arrays['legacy_pool'])
        return dict(status=a['status'],relative_xy=relative.tolist(),measurement=a,mask_changed=False)
    if tool=='measure_extension':
        if not arrays['valid'][y,x]:return dict(status='unavailable',reason='insufficient_2D_filter_context',not_negative_evidence=True)
        angle=np.radians(float(arrays['direction_deg'][y,x]));direction=[np.cos(angle),np.sin(angle)]
        tangent=directional_profile(arrays['raw'],arrays['rms'],arrays['model'],arrays['residual'],xy,direction,psf)
        normal=directional_profile(arrays['raw'],arrays['rms'],arrays['model'],arrays['residual'],xy,[-direction[1],direction[0]],psf)
        return dict(status='measured',relative_xy=relative.tolist(),tangent=_numeric_profile(tangent),normal=_numeric_profile(normal),
            measurement_adequacy='local_direction_proposal_only_curvature_and_background_may_limit_profile',physical_connection='unresolved')
    if tool=='compare_foreground':
        keys=record['alternative_foreground_keys']
        if not keys:return dict(status='unavailable',reason='no_alternative_foregrounds_attached',not_negative_evidence=True)
        values=[]
        for key in ['model']+keys:
            alternative=arrays[key]
            values.append(dict(model_key=key,aperture=aperture_probe(arrays['raw'],arrays['rms'],alternative,arrays['raw']-alternative,xy,psf,arrays['legacy_pool'])))
        return dict(status='measured',same_position_model_contrasts=values,models_are_independent=False,source_truth_established=False)
    if tool=='measure_colour':return dict(status='unavailable',reason='common_PSF_colour_not_attached_for_requested_position',not_negative_evidence=True)
    raise ValueError('Unsupported read-only observation tool')


def anonymous_packet(record):
    from ..core.numeric_scene_contract import assert_blind
    packet=copy.deepcopy(record);packet.pop('grade',None)
    packet['binding']={'plane_'+k:v for k,v in packet['binding'].items()}
    assert_blind(packet)
    return packet


def observe_fits(input_path, output_dir, calibration=None):
    """Current scientific pipeline plus the same array observer, no grading."""
    from .pipeline import VisionPipeline
    from .structure_measurement import _psf_width
    from .relative_structure_boundaries import relative_boundaries
    from .extension_observations import calibrate_search
    out=Path(output_dir);doc=VisionPipeline().run(input_path,out/'science')
    with np.load(doc.artifacts['vision_arrays']) as z:planes={k:z[k] for k in z.files}
    psf=_psf_width(planes['psf']);x,y=np.rint(doc.nucleus_xy).astype(int)
    x0=max(0,x-64);y0=max(0,y-64);cut=(slice(y0,min(y0+129,planes['data'].shape[0])),slice(x0,min(x0+129,planes['data'].shape[1])))
    raw,rms,model,res=[planes[k][cut] for k in ('data','rms','model','residual')]
    support=planes['structure_pixel_mask'][cut].astype(bool)
    body=relative_boundaries(res,rms,support,psf,(.19,))['levels']['0.19']['global_body']
    kernel_psf=float(np.ceil(2*psf)/2)
    calibration=calibration or calibrate_search(kernel_psf,raw.shape,profile='quadratic_ridge')
    record,arrays=observe_arrays(raw,rms,model,res,support,body,[doc.nucleus_xy[0]-x0,doc.nucleus_xy[1]-y0],psf,calibration,
        coordinate_context=dict(full_science_offset_xy=[int(x0),int(y0)],origin='lower',sky_orientation_established=False))
    record['baseline_policy']='current_pixel_mask_and_legacy19_display_only'
    out.mkdir(parents=True,exist_ok=True)
    (out/'observations.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(out/'private_arrays.npz',**arrays)
    return record


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='FITS to versioned numeric observations; no ABC or image input to an LLM.')
    parser.add_argument('input_path');parser.add_argument('--output',required=True);parser.add_argument('--calibration')
    args=parser.parse_args()
    calibration=json.loads(Path(args.calibration).read_text(encoding='utf-8')) if args.calibration else None
    result=observe_fits(args.input_path,args.output,calibration)
    print(json.dumps(dict(units=len(result['units']),extension_pixels=result['discovery']['candidate_pixels'],grade=result['grade'])))
