"""Uncertainty-aware numerical observation graph; no grading or mask edits."""
from copy import deepcopy
import math
from .numeric_scene_contract import assert_blind,leaf

TOOLS=('aperture_contrast','local_profile','polar_profile','cached_colour','foreground_sensitivity')


def compact_graph(graph):
    """Every local position survives; verbose operands remain queryable/cached."""
    result=deepcopy(graph)
    for item in result['uncertainties'].values():item.pop('reason',None)
    for sample in result['measurements'].values():
        for key in ('normal','tangent'):
            p=sample[key]
            keep=('status','reason','direction_xy','raw_observed_width_px','residual_observed_width_px',
                  'raw_width_reason','residual_width_reason','alternate_background_residual_width_px')
            sample[key]={k:p[k] for k in keep if k in p}
        sample['colour']={band:{k:v[k] for k in ('status','reason','raw_local_colour_mag','source_colour_established') if k in v} for band,v in sample['colour'].items()}
    assert_blind(result)
    return result


def _xy(value):
    if not isinstance(value,(list,tuple)) or len(value)!=2 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in value):
        raise ValueError('Finite two-coordinate vector required')
    return list(value)


def _profile(value):
    if value.get('status')!='measured':
        return dict(status='unavailable',reason=value.get('reason','not_measured'),not_negative_evidence=True,
                    raw_observed_width_px=None,residual_observed_width_px=None)
    a=value.get('raw_shape',{});b=value.get('residual_shape',{})
    return dict(status='measured',direction_xy=value.get('direction_xy'),measurement_plane='native_profile_with_endpoint_baseline',
        raw_observed_width_px=a.get('fwhm_px'),raw_width_reason=a.get('reason','not_reported'),
        residual_observed_width_px=b.get('fwhm_px'),residual_width_reason=b.get('reason','not_reported'),
        alternate_background_residual_width_px=b.get('alternate_endpoint_fwhm_px'),
        raw_peak_above_endpoint_baseline=a.get('peak_above_endpoint_baseline'),
        residual_peak_above_endpoint_baseline=b.get('peak_above_endpoint_baseline'),
        conditional_noise_width_measurable_fraction=b.get('noise_width_measurable_fraction'),
        intrinsic_source_width_established=False,boundary_established=False)


def build_observation_graph(scene,psf_fwhm,foreground_context,model_sensitivity=None):
    if not isinstance(psf_fwhm,(int,float)) or not math.isfinite(psf_fwhm) or psf_fwhm<=0:raise ValueError('Positive PSF required')
    units={};measurements={};uncertainties={};relations={};index={};seen=set()
    mapping={key:f'O{i:03d}' for i,key in enumerate(scene['units'],1)}
    sensitivity={}
    for value in (model_sensitivity or {}).get('units',{}).values():
        for lid,sample in value.get('local_samples',{}).items():
            if lid in sensitivity:raise ValueError('Duplicate sensitivity sample')
            sensitivity[lid]=sample
    for number,(old_id,node) in enumerate(scene['units'].items(),1):
        uid=mapping[old_id];unknown_ids=[]
        for aspect in ('boundary','extent','identity','connection'):
            q=f'U{number:03d}_{aspect}';unknown_ids.append(q)
            uncertainties[q]=dict(kind=aspect,unit_id=uid,status='not_validated',
                reason='Processing footprint and local measurements do not establish physical source '+aspect+'.')
        ids=[]
        for local_id,local in node.get('local_samples',{}).items():
            if local_id in seen:raise ValueError('Local sample assigned more than once')
            seen.add(local_id);mid=f'M{len(measurements)+1:03d}';ids.append(mid);position=_xy(local['relative_xy'])
            aperture=local.get('aperture',{})
            keep=('status','reason','raw_contrast','foreground_contrast','residual_contrast','nominal_diagonal_noise','nominal_residual_snr',
                  'control_pixels','control_retained_fraction','aperture_sigma_px','not_negative_evidence')
            colours={}
            for band,value in local.get('colour',{}).items():
                colours[band]={k:deepcopy(value[k]) for k in ('status','reason','raw_local_colour_mag','band_contrast','band_nominal_noise','vis_contrast','vis_nominal_noise') if k in value}
                colours[band]['source_colour_established']=False
            value=dict(unit_id=uid,relative_xy=position,aperture={k:deepcopy(aperture[k]) for k in keep if k in aperture},
                normal=_profile(local.get('normal',{})),tangent=_profile(local.get('tangent',{})),colour=colours,
                full_cached_colour_retrievable=bool(local.get('colour')),physical_source_identity='unresolved')
            if local_id in sensitivity:
                s=sensitivity[local_id]
                if s.get('status')=='measured' and _xy(s['relative_xy'])!=position:raise ValueError('Sensitivity location mismatch')
                value['alternative_model_aperture']=deepcopy(s)
            measurements[mid]=value;index[mid]=dict(source_unit_id=old_id,source_local_id=local_id)
        units[uid]=dict(node_role=node['node_type'],processing_footprint_pixels=node['pixels'],
            processing_mask_centroid_relative_xy=deepcopy(node.get('relative_centroid_xy')),
            measurement_ids=ids,uncertainty_ids=unknown_ids,physical_identity='unresolved',
            processing_footprint_is_source_boundary=False,unit_count_is_image_count=False)
    pairs=set()
    for old_id,node in scene['units'].items():
        for target in node.get('adjacent_bodies',[])+node.get('adjacent_weak_proposals',[]):
            if target not in mapping:raise ValueError('Unknown adjacency target')
            a,b=sorted((mapping[old_id],mapping[target]));pairs.add((a,b))
    for a,b in sorted(pairs):
        relations[f'R{len(relations)+1:03d}']=dict(a=a,b=b,kind='processing_footprint_adjacency',physical_connection='unresolved')
    uncertainties['U_foreground']=dict(kind='foreground_dependence',status='partially_measured' if model_sensitivity else 'not_measured',
        reason='Global quality pass does not validate local source preservation; no calibrated foreground error.')
    uncertainties['U_coverage']=dict(kind='unlocated_signals',status='not_validated',
        reason='The retained pool does not establish all real structures have been located, especially outside it.')
    graph=dict(schema='uncertain_observation_graph_v1',psf_fwhm_px=float(psf_fwhm),units=units,measurements=measurements,
        relations=relations,uncertainties=uncertainties,probes={},foreground_context=deepcopy(foreground_context),
        coverage=dict(processing_support_pixels=scene['support_pixels'],retained_local_measurements=len(measurements),
            pool_exterior_signals_established=False,source_recall_established=False,absence_outside_pool_is_negative_evidence=False),
        tools=dict(available=list(TOOLS),maximum_requests_per_round=1,maximum_rounds=2,maximum_relative_radius_px=60.),
        interpretation_limits=['Local data and same-exposure derivatives are correlated, not independent evidence.',
            'A positive nominal contrast is not source truth; noise omits native covariance and foreground uncertainty.',
            'Observed profile width may be measurable while source boundary and intrinsic width remain unknown.',
            'Colour values are raw local contrasts, not isolated source colours.',
            'Footprint adjacency, extent and mask counts do not establish an arc, physical ring or image count.',
            'Unlocated structures remain a detection gap, not a fuzzy detection; uncertainty does not imply a class.'])
    if model_sensitivity:
        graph['foreground_model_comparison']=dict(observed_topology_by_existing_model=deepcopy(model_sensitivity['observed_topology_by_existing_model']),
            scope='Fixed original processing support and numerical cutoff, not physical ring topology or calibrated posterior.',
            models_are_independent=False)
    assert_blind(graph)
    return graph,index


def validate_query(request,scene):
    if set(request)!={'id','tool','arguments','question','uncertainty_id'}:raise ValueError('Query schema mismatch')
    if not isinstance(request['id'],str) or not request['id'] or '.' in request['id'] or request['id'] in scene['probes']:raise ValueError('Repeated or invalid query ID')
    if request['uncertainty_id'] not in scene['uncertainties']:raise ValueError('Unknown uncertainty target')
    if not isinstance(request['question'],str) or not request['question'].strip():raise ValueError('Question required')
    tool=request['tool'];args=request['arguments']
    if tool not in TOOLS or not isinstance(args,dict):raise ValueError('Unsupported tool')
    if tool in ('aperture_contrast','foreground_sensitivity','local_profile'):
        expected={'relative_xy','direction_xy'} if tool=='local_profile' else {'relative_xy'}
        if set(args)!=expected:raise ValueError('Invalid location arguments')
        xy=_xy(args['relative_xy'])
        if math.hypot(*xy)>60:raise ValueError('Query outside bounded domain')
        if tool=='local_profile' and math.hypot(*_xy(args['direction_xy']))<=0:raise ValueError('Nonzero direction required')
    elif tool=='polar_profile':
        if set(args)!={'radius_px'} or not isinstance(args['radius_px'],(int,float)) or not math.isfinite(args['radius_px']):raise ValueError('Invalid radius')
        if not .5*scene['psf_fwhm_px']<=args['radius_px']<=50:raise ValueError('Radius outside domain')
    elif tool=='cached_colour':
        if set(args)!={'measurement_id'} or args['measurement_id'] not in scene['measurements']:raise ValueError('Unknown cached measurement')
    assert_blind(request)


def attach_probe(scene,request,answer):
    validate_query(request,scene);assert_blind(answer)
    result=deepcopy(scene);result['probes'][request['id']]=dict(tool=request['tool'],arguments=deepcopy(request['arguments']),
        uncertainty_id=request['uncertainty_id'],question=request['question'],answer=deepcopy(answer),
        source_mask_modified=False,foreground_modified=False,independent_evidence=False)
    return result


def validate_graph_review(review,packet,stage='initial',new_probe_ids=None):
    if stage not in ('initial','round1','final'):raise ValueError('Invalid graph stage')
    if set(review)!={'scenes'} or not isinstance(review['scenes'],list):raise ValueError('Review schema mismatch')
    seen=set();refs=0;requests=0
    for scene in review['scenes']:
        required={'scene_id','hypotheses','claims','unknowns','requests','interpretation_update'}
        if set(scene)!=required:raise ValueError('Scene review schema mismatch')
        sid=scene['scene_id']
        if sid not in packet['scenes'] or sid in seen:raise ValueError('Unbound/repeated scene')
        seen.add(sid);facts=packet['scenes'][sid]
        def check(values):
            nonlocal refs
            if not isinstance(values,list):raise ValueError('Reference list required')
            for ref in values:leaf(packet,ref,sid);refs+=1
        if not 1<=len(scene['hypotheses'])<=3:raise ValueError('One to three bounded hypotheses required')
        hids=set()
        for h in scene['hypotheses']:
            if set(h)!={'id','members','interpretation','support_refs','limitations','status','critical_unknowns','boundary_assumption'}:raise ValueError('Hypothesis schema mismatch')
            if h['id'] in hids:raise ValueError('Repeated hypothesis ID')
            hids.add(h['id'])
            if not set(h['members'])<=set(facts['units']):raise ValueError('Unbound observation member')
            if not set(h['critical_unknowns'])<=set(facts['uncertainties']):raise ValueError('Unknown critical uncertainty')
            if h['status'] not in ('plausible','unresolved','not_supported'):raise ValueError('Invalid hypothesis state')
            if h['boundary_assumption'] not in ('local_only','possible_extension','not_applicable'):raise ValueError('Invalid boundary assumption')
            if not h['support_refs']:raise ValueError('Hypothesis must reference observations/unknowns')
            check(h['support_refs'])
        for claim in scene['claims']:
            if set(claim)!={'id','text','status','refs'} or claim['status'] not in ('supported','tentative','unknown') or not claim['refs']:raise ValueError('Invalid factual claim')
            check(claim['refs'])
        for unknown in scene['unknowns']:
            if set(unknown)!={'uncertainty_id','why_it_matters','refs'} or unknown['uncertainty_id'] not in facts['uncertainties']:raise ValueError('Invalid uncertainty description')
            check(unknown['refs'])
        if len(scene['requests'])>(0 if stage=='final' else 1):raise ValueError('Request budget exceeded')
        for request in scene['requests']:validate_query(request,facts);requests+=1
        update=scene['interpretation_update']
        if set(update)!={'summary','changed_from_prior','refs'} or not isinstance(update['changed_from_prior'],bool):raise ValueError('Invalid interpretation update')
        check(update['refs'])
        for qid in (new_probe_ids or {}).get(sid,[]):
            if qid not in facts['probes'] or not any(r.startswith(f'{sid}.probes.{qid}.answer.') for r in update['refs']):
                raise ValueError('New measurement result not acknowledged in interpretation update')
    if seen!=set(packet['scenes']):raise ValueError('Review omitted scenes')
    assert_blind(review)
    return dict(valid=True,scenes=len(seen),scalar_reference_occurrences=refs,requests=requests,scientific_semantics_validated=False)
