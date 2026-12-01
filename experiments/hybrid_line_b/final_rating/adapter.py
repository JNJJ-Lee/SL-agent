"""Generate frozen-model facts from the user's current saved run, with no author caches."""
from pathlib import Path
import copy,json,math,hashlib
from itertools import combinations
import numpy as np
from ..scoped_rating import predict as select_primary
from ..scoped_rating_data import extract,load_saved
from ..program_rating_data import read,sha
from . import parameters,model
from .geometry import describe
from .reference import pixel_facts as basic_pixels,aggregate_colors
from .pixels import pixel_facts
from .raw_visibility import measure_raw
from .annular_visibility import measure_annular
from expert_agent.core.llm_client import atomic_json

ENGINE='b_final_monotone_20261201'
def select(envelope,arrays,masks,center,psf):
    modified=copy.deepcopy(envelope);geometry={}
    for im in modified['observations']['images']+[u['measurement'] for u in modified['observed_unions']]:
        mask=np.logical_or.reduce([masks[s] for s in im['members']]);g=describe(mask,center,psf,arrays);geometry[im['id']]=g;im['local_tangential_fraction']=g['local_tangent_fraction']
    route=select_primary(modified,profile={'a':.65,'b':.025,'a_snr':0.})
    if not route.get('routes'):raise ValueError('No supported primary interpretation; cannot fabricate grading facts')
    return route,geometry

def facts_for_route(envelope,route,geometry,arrays,masks,center,psf,documents=()):
    ims={im['id']:im for im in envelope['observations']['images']};ims.update({u['id']:u['measurement'] for u in envelope['observed_unions']})
    ids=route['primary_images'];selected=[ims[i] for i in ids];members=sorted({s for im in selected for s in im['members']});mask=np.logical_or.reduce([masks[s] for s in members]);allmask=np.logical_or.reduce(list(masks.values()));exclude=allmask&~mask
    pix=basic_pixels(arrays,mask,center);colors=aggregate_colors(documents,selected);multiple=route['route']=='multiple';cfg='multiple' if multiple else route.get('configuration',route['route'])
    if cfg not in ('arc','segmented_arc','observed_segmented_arc','multiple'):raise ValueError('Uncalibrated observation representation: '+cfg)
    b={k:None for k in model.gm.core.NUMERIC};b['configuration']=cfg
    for k in ('peak_snr','integrated_snr','edge_gradient','core_overlap'):b[k]=pix[k]
    for k in ('color_contrast','color_consistency'):b[k]=colors[k]
    for prefix,fn in [('radial',measure_raw),('annular',measure_annular)]:
        v=fn(arrays,mask,center,psf,exclude=exclude);ready=v.get('status')=='available' and v.get('control_coverage',0)>=.5
        for k in ('prominence','sharpness'):b[prefix+'_'+k]=v.get('raw_'+k) if ready else None
    f=route['facts']
    if multiple:
        values=sorted([min(f['images'][i]['scoped_morphology'],f['images'][i]['resolution']) for i in ids],reverse=True)
        b.update(first_shape=values[0],second_shape=values[1] if len(values)>1 else None,multi_layout=f['layout'],radius_compatibility=max(0.,min(1.,(3-f['radius_ratio'])/1.5)),multi_span=f['span_deg'],multi_separation=f['min_separation_psf'])
    else:
        if len(ids)!=1:raise ValueError('Arc representation must bind one measured image/observed union')
        im=selected[0];ev=f[ids[0]]
        b.update(arc_morphology=min(ev['scoped_morphology'],ev['resolution']),angle=im['angular_occupied_deg'],length=ev['projected_length_psf'],width=im['radial_fractional_width'],
            alignment=math.cos(2*math.radians(im['tangential_misalignment_deg'])) if im['tangential_misalignment_deg'] is not None else None,local_tangential=im['local_tangential_fraction'],foreground_fraction=round(geometry[ids[0]]['fitted_foreground_fraction'],5) if geometry[ids[0]]['fitted_foreground_fraction'] is not None else None,
            raw_contrast=im['input_radial_contrast_snr'] if im.get('input_radial_control_coverage',0)>=.5 else None,raw_positive=im['input_radial_positive_fraction'] if im.get('input_radial_control_coverage',0)>=.5 else None)
    images=[]
    for i in sorted(ids):
        im=ims[i];e=f['images'][i] if multiple else f[i]
        images.append(dict(id=i,members=sorted(im['members']),signal=im['integrated_snr'],shape=min(e['scoped_morphology'],e['resolution']),length=e['projected_length_psf'],angle=im['angular_occupied_deg']))
    edges=[]
    for e in colors['cross_image_relations']:
        if e['status']!='consistent_with_achromatic_scaling':continue
        first=next((im['id'] for im in images if e['first'] in im['members']),None);second=next((im['id'] for im in images if e['second'] in im['members']),None)
        if first and second and first!=second:edges.append(dict(first=first,second=second,status=e['status'],tier='high_confidence',first_members=[e['first']],second_members=[e['second']]))
    pairs=[]
    if multiple:
        def ramp(x,lo,hi):return min(1.,max(0.,(x-lo)/(hi-lo)))
        for a,d in combinations(images,2):
            ia,ib=ims[a['id']],ims[d['id']];ea,eb=f['images'][a['id']],f['images'][d['id']];ratio=max(ia['radius_px'],ib['radius_px'])/min(ia['radius_px'],ib['radius_px']);span=abs((ia['position_angle_deg']-ib['position_angle_deg']+180)%360-180);distance=math.dist(ia['centroid_xy'],ib['centroid_xy'])/max(ia['psf_fwhm'],ib['psf_fwhm']);radial=1-ramp(ratio,1.5,3.)
            wide=min(radial,ramp(span,45.,180.));local=min(radial,ramp(distance,1.,3.),1-ramp(span,60.,120.),ea['alignment'],eb['alignment'])
            pairs.append(dict(first=a['id'],second=d['id'],layout=max(wide,local),min_separation=distance))
    witness=dict(configuration=cfg,images=images,layout=f.get('layout') if multiple else None,min_separation=f.get('min_separation_psf') if multiple else None,span=f.get('span_deg') if multiple else None,radius_ratio=f.get('radius_ratio') if multiple else None,strong_color_edges=edges,critical_facts=[],pair_geometry=pairs)
    dependencies=[q['facts']['before']-q['facts']['without'] for q in route.get('issues',[]) if q.get('kind')=='weak_member_dependency' and q.get('effect')=='limits_primary']
    return dict(base=b,pixels=pixel_facts(arrays,mask,center,psf),witness=witness,dependency_loss=max(dependencies) if dependencies else 0.)

def load_colors(run,original,masks):
    hashes={s:hashlib.sha256(m.astype('uint8').tobytes()).hexdigest() for s,m in masks.items()};documents=[]
    for p in sorted((run/'colour').glob('*.json')):
        v=read(p);binding=v.get('binding',{});bound=binding.get('masks',{})
        if binding.get('raw_sha256')==original['raw_fits_sha256'] and bound and all(hashes.get(s)==h for s,h in bound.items()):documents.append(v)
    return documents

def grade_saved(run,preferred=None):
    run=Path(run).resolve();wf=read(run/'workflow.json');state=read(run/'state.json');ids=state.get('nodes',{}).get('system',{}).get('decision',{}).get('ids',[])
    if not wf.get('workflow_completed') or not ids:return dict(shadow_grade='insufficient',grade_status='not_ready',reason_code='incomplete_workflow',rules_engine=ENGINE,expert_reference_used=False)
    saved=load_saved(run.parent.parent,run.name);_,state,wf,original,arrays,center,psf,masks,archive=saved
    masks={s:masks[s] for s in state['active']};feature=extract(run.parent.parent,run.name);envelope=feature['envelope']
    if preferred is not None:
        if not preferred or not set(preferred)<=set(ids):raise ValueError('Preferred systems must bind current selected systems')
        envelope=copy.deepcopy(envelope);envelope['observations']['hypotheses']=[h for h in envelope['observations']['hypotheses'] if h['id'] in preferred];envelope['observed_unions']=[u for u in envelope['observed_unions'] if u['parent_h'] in preferred]
    route,geometry=select(envelope,arrays,masks,center,psf);facts=facts_for_route(envelope,route,geometry,arrays,masks,center,psf,load_colors(run,original,masks));result=model.infer(facts,parameters())
    out=run/'grading';out.mkdir(exist_ok=True);atomic_json(out/'final_facts.json',facts);atomic_json(out/'final_assessment.json',result)
    selection={k:route[k] for k in ('parent_h','primary_images','primary_members','route','configuration')}
    model_path=Path(__import__('expert_agent').__file__).parent/'models/hybrid_b/final_rating_20261201.json'
    entry=dict(system_id=route['parent_h'],grade=result['grade'],mask_version=state['version'],rationale='Frozen monotone candidate/confidence scores with scoped witness contracts.',rules_engine=ENGINE,evidence_file='grading/final_assessment.json',evidence_sha256=sha(out/'final_assessment.json'),primary_A_blocks=[],document_sha256=sha(out/'final_facts.json'))
    return dict(schema='b_shadow_grade_rule_v1',shadow_grade=result['grade'],grade_status='rule_shadow_calibrated',reason_code='final_monotone_primary_interpretation',reason='对当前实测主解释使用固定单调评级；本批校准非物理确认。',
        rules_engine=ENGINE,selected_systems=list(preferred if preferred is not None else ids),selection=selection,per_hypothesis=[entry],facts=facts,inference=result,mask_version=state['version'],model_sha256=sha(model_path),
        input_bundle_sha256=original['bundle_sha256'],raw_input_sha256=original['raw_fits_sha256'],workflow_completed=True,read_only_post_run=False,same_run=True,errors=[],expert_reference_used=False,calibrated=True,
        calibration=dict(samples=335,correct=274,percent=81.7910447761194,all_samples_used_for_fit=True,independent_accuracy=False),aggregation='fixed_primary_interpretation_not_max_grade',limitations=['Upstream LLM may vary between fresh runs.','Ordinary-origin counterevidence is not automatically established.','No author dataset or saved measurement cache is required.'])
