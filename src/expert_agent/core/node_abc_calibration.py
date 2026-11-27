"""Explicit training-observed inequalities on a model-selected single witness."""
import math
from .node_rule_library import evaluate_node,fixed_arc_conditions
from .data_derived_rule_calibration import fit_condition
from .measurement_cache import digest

VERSION='node_route_abc_contract_v1'
STRONG_FIELDS={
    'arc':dict(length_psf=1,coverage_percent=1,elongation=1,tangent_median_deg=-1,bend_psf=1,origin_gain=1),
    'ring':dict(coverage_percent=1,source_snr=1,ring_line_gain=1),
    'multiple':dict(scatter_psf=-1,source_snr=1,colour_delta_AIC=-1)}
BASIC_FIELDS={
    'arc':dict(length_psf=1,source_snr=1,origin_gain=1),
    'ring':dict(coverage_percent=1,source_snr=1,ring_line_gain=1),
    'multiple':dict(scatter_psf=-1,source_snr=1),
    'compact':dict(source_snr=1,extension_gain=1)}


def finite(v):return v is not None and math.isfinite(v)


def gain(a,b):
    return (a-b)/max(abs(a),abs(b)) if finite(a) and finite(b) and max(abs(a),abs(b))>0 else None


def route_case(scene,review):
    route=review['route'];ids=review['witness_members'];units={u['id']:u for u in scene['units']};value={};eligible=None;positive=False
    if route in ('arc','ring','compact'):
        if len(ids)!=1:raise ValueError('One measured structure required; do not mix maxima')
        u=units.get(ids[0]);row_id=ids[0]
        if u:
            value.update(u['shape']);value['source_snr']=u.get('native_residual_snr');value['conditional_source_snr']=u.get('conditional_snr');loss=u.get('losses',{});ordinary=[loss.get(k) for k in ('line','ring','point','foreground')]
            value['origin_gain']=gain(min(ordinary),loss.get('arc')) if all(finite(v) for v in ordinary) else None
            value['ring_line_gain']=gain(loss.get('line'),loss.get('ring'));value['extension_gain']=gain(loss.get('point'),min(loss.get('arc',math.inf),loss.get('line',math.inf),loss.get('ring',math.inf)))
            if route=='ring':
                sectors=scene.get('supplement',{}).get(ids[0],{}).get('sectors',{})
                value['coverage_percent']=min(sectors['positive_coverage_phase_range']) if sectors.get('status')=='measured' else None
            positive=u['role']!='T' and finite(value.get('source_snr')) and value['source_snr']>0
            eligible=positive
            if route=='arc':eligible=fixed_arc_conditions(u['shape']) if positive else False
    elif route=='multiple':
        if len(ids)<2:raise ValueError('Multiple actual units required')
        row_id='+'.join(ids);h=dict(id='witness',members=ids,source_groups=[ids]);g=evaluate_node(scene,h,'N4.geometry');c=evaluate_node(scene,h,'N4.colour')
        geometry=g['details']['source_groups'][0]['geometry'];values=[units[i].get('native_residual_snr') for i in ids if i in units]
        value['source_snr']=min(values) if len(values)==len(ids) and all(finite(v) for v in values) else None
        value['scatter_psf']=geometry.get('predictive_scatter_psf') if geometry.get('status')=='measured' else None
        cp=c['details']['pairs'];value['colour_delta_AIC']=max(p['delta_AIC_common_minus_independent'] for p in cp) if cp and all(finite(p['delta_AIC_common_minus_independent']) for p in cp) else None
        positive=finite(value['source_snr']) and value['source_snr']>0
        eligible=geometry.get('status')=='measured' and positive
    else:row_id='+'.join(ids)
    value.update(id=row_id,role='B',shape_status='measured',curve_line_gain=1. if positive else None,strong_eligible=eligible)
    return dict(sample_id=scene['sample_id'],route=route,regions=[value],physical_identity_confirmed=False)


def branch_state(values,profile,fields):
    if profile.get('fit_status')!='fitted':return dict(state='unknown',reason=profile.get('reason','No training reference'),failed=[],missing=[])
    missing=[k for k in fields if not finite(values.get(k))]
    if missing:return dict(state='unknown',missing=missing,failed=[])
    failed=[k for k,d in fields.items() if d*values[k]<d*profile['thresholds'][k]]
    return dict(state='not_met' if failed else 'met',failed=failed,missing=[],values={k:values[k] for k in fields},thresholds=profile['thresholds'])


def fit_routes(scenes,reviews,labels,training_ids):
    cases=[route_case(s,r) if r else dict(sample_id=s['sample_id'],route='unresolved',regions=[]) for s,r in zip(scenes,reviews)];result={}
    for kind,families in [('strong',STRONG_FIELDS),('basic',BASIC_FIELDS)]:
        result[kind]={}
        for route,fields in families.items():
            branch_cases=__import__('copy').deepcopy(cases)
            if kind=='strong':
                for case in branch_cases:
                    for row in case['regions']:row['curve_line_gain']=None if row['strong_eligible'] is None else float(row['strong_eligible'])
            ids=[i for i,c in enumerate(cases) if c['sample_id'] in training_ids and c['route']==route and labels[i] in (('A','B') if kind=='strong' else ('A','B','C'))]
            target=[('A' if label in ('A','B') else 'B') if kind=='basic' else label for label in labels]
            measured=[i for i in ids if branch_cases[i]['regions'] and branch_cases[i]['regions'][0]['curve_line_gain'] is not None and all(finite(branch_cases[i]['regions'][0].get(f)) for f in fields)]
            if {target[i] for i in measured}!={'A','B'}:fitted=dict(fit_status='unavailable',reason='Both training classes need measured applicable witnesses; no invented cut',thresholds={})
            else:fitted=fit_condition(branch_cases,target,ids,fields)
            fitted.update(fields=fields,route=route,kind=kind,training_ids=[cases[i]['sample_id'] for i in ids],source='Object-grade weak calibration of one model-selected witness; not member/source truth')
            result[kind][route]=fitted
    result['training_ids']=list(training_ids);result['id']='P'+digest(result)[:16];return result


def grade_contract(scene,review,profile):
    if review is None:return dict(allowed_grades=[None],reason='No usable complete scientific review',strong=dict(state='unknown'),basic=dict(state='unknown'),values={})
    case=route_case(scene,review);values=case['regions'][0];route=review['route'];strong=branch_state(values,profile['strong'].get(route,{}),STRONG_FIELDS.get(route,{}));basic=branch_state(values,profile['basic'].get(route,{}),BASIC_FIELDS.get(route,{}))
    positive=finite(values.get('source_snr')) and values['source_snr']>0
    node_states={n['node_id']:n.get('validated_state',n['state']) for n in review.get('nodes',[]) if set(n.get('effective_scope_members',n.get('scope_members',[])))==set(review['witness_members'])}
    # An explicit support statement covering every member also supports a
    # selected subset for per-structure signal/morphology; relational and
    # opposing statements are not inherited by arbitrary subsets.
    candidate_states=dict(node_states)
    for n in review.get('nodes',[]):
        if n['node_id'] in ('N4.signal','N4.arc','N4.ring','N4.origin') and n.get('validated_state',n['state'])=='support' and set(review['witness_members'])<=set(n.get('effective_scope_members',n.get('scope_members',[]))):candidate_states[n['node_id']]='support'
    relevant={'arc':'N4.arc','ring':'N4.ring','multiple':'N4.geometry'}.get(route)
    coherent=all(node_states.get(n)=='support' for n in ('N4.signal',relevant,'N4.origin'))
    allowed=[None]
    if positive:
        candidate_support=candidate_states.get('N4.signal')=='support' and any(candidate_states.get(n)=='support' for n in ('N4.arc','N4.ring','N4.geometry','N4.origin','N4.colour'))
        if candidate_support and (review['lens_interpretation'] in ('preferred','plausible') or review['lens_interpretation']=='weak' and basic['state']=='met'):allowed.insert(0,'B')
        if values.get('strong_eligible') is True and strong['state']=='met' and coherent and review['lens_interpretation']=='preferred' and review['competitor']=='lens_preferred':allowed.insert(0,'A')
        if basic['state']=='not_met' and node_states.get('N4.origin')=='tension' and review['lens_interpretation']=='weak' and review['competitor']=='ordinary_preferred':allowed.insert(0,'C')
    result=dict(allowed_grades=allowed,strong=strong,basic=basic,values={k:v for k,v in values.items() if k not in ('id','role','shape_status')},route=route,profile_id=profile['id'],verified_witness_node_states=node_states,
        unverified_model_claims=[dict(node_id=n['node_id'],members=n['unverified_members'],warning=n.get('warning')) for n in review.get('nodes',[]) if n.get('unverified_members')],
        reason='A requires an applicable calibrated strong branch plus the same witness scientifically favoured over checked ordinary explanations. B retains a measured candidate. C needs applicable weak-branch failure AND measured ordinary preference; missingness alone never C. source_snr is saved native residual signal, not isolated source purity; conditional template signal remains separate evidence.',physical_identity_confirmed=False)
    return result
