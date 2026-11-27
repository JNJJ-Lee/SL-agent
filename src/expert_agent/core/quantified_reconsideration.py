"""Revisit every investigated alternative after explicit numerical calibration.

No preliminary adjective or early preferred ID is a final grade veto. The
model must recheck all scientific questions using this training-only contract.
"""
from copy import deepcopy
import math
from .measurement_cache import digest
from .node_abc_calibration import route_case,branch_state,STRONG_FIELDS,BASIC_FIELDS,finite
from .data_derived_rule_calibration import fit_condition
from .automatic_node_abc import validate_review,NODES,POLICY

VERSION='quantified_reconsideration_v2'


def reviewed(snapshot):
    if not snapshot or not snapshot.get('review'):return []
    result=deepcopy(snapshot['review']['reviews'])
    for r in result:
        for n in r['nodes']:n.update(deepcopy(snapshot.get('node_validation',{}).get(r['hypothesis_id'],{}).get(n['node_id'],{})))
    return result


def alternative_cases(scenes,snapshots,route,kind):
    cases=[]
    for scene,snapshot in zip(scenes,snapshots):
        rows=[]
        for r in reviewed(snapshot):
            if r['route']!=route:continue
            row=route_case(scene,r)['regions'][0];row['measurement_unit_id']=row['id'];row['id']=r['hypothesis_id']+'@'+row['id'];row['hypothesis_id']=r['hypothesis_id']
            if kind=='strong':row['curve_line_gain']=None if row['strong_eligible'] is None else float(row['strong_eligible'])
            rows.append(row)
        cases.append(dict(sample_id=scene['sample_id'],regions=rows))
    return cases


def fit_alternatives(scenes,snapshots,labels,training_ids):
    result={};train=set(training_ids)
    for kind,families in [('strong',STRONG_FIELDS),('basic',BASIC_FIELDS)]:
        result[kind]={}
        for route,fields in families.items():
            cases=alternative_cases(scenes,snapshots,route,kind)
            ids=[i for i,s in enumerate(scenes) if s['sample_id'] in train and labels[i] in (('A','B') if kind=='strong' else ('A','B','C'))]
            target=[('A' if y in ('A','B') else 'B') if kind=='basic' else y for y in labels]
            measured=[i for i in ids if any(r['curve_line_gain'] is not None and all(finite(r.get(k)) for k in fields) for r in cases[i]['regions'])]
            if {target[i] for i in measured}!={'A','B'}:p=dict(fit_status='unavailable',thresholds={},reason='Both training classes need applicable measurements; no arbitrary cut')
            else:p=fit_condition(cases,target,ids,fields)
            p.update(fields=fields,route=route,kind=kind,training_ids=[scenes[i]['sample_id'] for i in ids],source='Existence of one coherent investigated witness; object labels do not label each region/hypothesis as true.')
            result[kind][route]=p
    result['training_ids']=list(training_ids);result['id']='Q'+digest(result)[:16];return result


def reconsider_payload(scene,snapshot,profile):
    hs=[];original={h['id']:h for h in snapshot['review_payload']['hypotheses']}
    for r in reviewed(snapshot):
        values=route_case(scene,r)['regions'][0];route=r['route'];strong=branch_state(values,profile['strong'].get(route,{}),STRONG_FIELDS.get(route,{}));basic=branch_state(values,profile['basic'].get(route,{}),BASIC_FIELDS.get(route,{}))
        positive=finite(values.get('source_snr')) and values['source_snr']>0;allowed=[None]
        if positive:
            allowed.insert(0,'B')
            if values.get('strong_eligible') is True and strong['state']=='met' and (route!='arc' or finite(values.get('origin_gain')) and values['origin_gain']>0):allowed.insert(0,'A')
            elif basic['state']=='not_met':allowed.insert(0,'C')
        h=deepcopy(original[r['hypothesis_id']]);facts={k:v for k,v in h['facts'].items() if '.results.' not in v['path']};refs={n:[f for f in h['node_fact_refs'][n] if f in facts] for n in NODES}
        contract=dict(strong=strong,basic=basic,values={k:v for k,v in values.items() if k not in ('id','role','shape_status')},route=route,profile_id=profile['id'],witness_members=r['witness_members'],physical_identity_confirmed=False)
        facts['CONTRACT']=dict(path='numeric_route_contract',value=contract,scope_members=r['witness_members'])
        h.update(facts=facts,node_fact_refs=refs,preliminary_review=r,numerical_contract=contract,allowed_grades=allowed)
        hs.append(h)
    rules=deepcopy(snapshot['review_payload']['rules'])
    # The pending-quantification paragraph is historical method planning; actual
    # per-case calibrated conditions are now supplied explicitly, not assumed.
    for card in rules.values():card['scientific_clause']=card['scientific_clause'].split('- **待量化：**')[0].strip()
    p=dict(stage='final_reconsideration',hypotheses=hs,preliminary_preference=snapshot['review']['preferred_hypothesis'],rules=rules,node_rules=snapshot['review_payload']['node_rules'],scientific_policy=POLICY,
        output_requirements='现在首次给出本例以外训练组的明确量化条件。重新核对所有备选方案，可改变采用的hypothesis；初步plausible/preferred或初步B措辞不是最终等级，也不是否决。选定方案后重答全部7节点，解释与前一轮相比哪些结论改变及哪些仍缺。A须数值强路线达标且重核后的信号、相关形态/布局、普通解释比较均有实际支持；B须有成套可引用候选依据，只有正亮度/全unknown不够；C须本例可测的弱界条件且仍有弱候选依据，不能从缺测推C。单弧无需整环、颜色或质量模型先通过。只引用所选方案facts里的ID，所有节点引用自己的node_fact_refs；不要把CONTRACT当原像素观测。只输出output_contract的8个键。',
        output_contract=dict(grade=None,hypothesis_id=hs[0]['id'] if hs else None,contract_id='',node_updates=[dict(node_id=n,state='unknown',scope_members=hs[0]['numerical_contract']['witness_members'] if hs else [],fact_refs=hs[0]['node_fact_refs'][n][:1] if hs else [],reason='根据实际数值重新判断') for n in NODES],fact_refs=['CONTRACT'],reason='实际等级依据',changes='新量化条件如何改变或未改变初步解释',remaining_unknown=[]))
    p['contract_id']='R'+digest(p)[:16];p['output_contract']['contract_id']=p['contract_id'];return p


def validate_reconsideration(payload,o):
    if not isinstance(o,dict) or set(o)!={'grade','hypothesis_id','contract_id','node_updates','fact_refs','reason','changes','remaining_unknown'}:raise ValueError('Return exactly the eight final_reconsideration output keys')
    if o['contract_id']!=payload['contract_id']:raise ValueError('Copy the actual contract_id')
    h=next((h for h in payload['hypotheses'] if h['id']==o['hypothesis_id']),None)
    if h is None or o['grade'] not in h['allowed_grades']:raise ValueError('Registered alternative and its numerical grade conditions required')
    r=deepcopy(h['preliminary_review']);r['nodes']=o['node_updates']
    checks=validate_review(dict(hypotheses=[h]),dict(reviews=[r],preferred_hypothesis=h['id'],queries=[],new_hypotheses=[]))[h['id']]
    scope=set(h['numerical_contract']['witness_members']);states={n:c['validated_state'] for n,c in checks.items() if set(c['effective_scope_members'])==scope}
    # Positive per-member claims may restrict to a cited subset; relational
    # claims and opposing statements may not be borrowed from other members.
    for n,c in checks.items():
        if n in ('N4.signal','N4.arc','N4.ring','N4.origin') and c['validated_state']=='support' and scope<=set(c['effective_scope_members']):states[n]='support'
    related={'arc':'N4.arc','ring':'N4.ring','multiple':'N4.geometry'}.get(h['numerical_contract']['route'])
    if o['grade']=='A' and not all(states.get(n)=='support' for n in ('N4.signal',related,'N4.origin')):raise ValueError('A needs updated, witness-scoped support for signal, its shape/geometry and checked ordinary explanations; unknown/meta claims cannot qualify')
    candidate=states.get('N4.signal')=='support' and any(states.get(n)=='support' for n in ('N4.arc','N4.ring','N4.geometry','N4.origin','N4.colour'))
    if o['grade']=='B' and not candidate:raise ValueError('B requires a measured coherent candidate, not signal alone or all unknown')
    if o['grade']=='C' and not any(c['validated_state'] in ('support','tension') and c['effective_scope_members'] for c in checks.values()):raise ValueError('C requires actual weak/conflicting evidence, not missingness')
    if not isinstance(o['fact_refs'],list) or not o['fact_refs'] or any(f not in h['facts'] for f in o['fact_refs']):raise ValueError('Cite this selected alternative facts')
    for field in ('reason','changes'):
        if not isinstance(o[field],str) or not o[field].strip() or len(o[field])>2400:raise ValueError('Specific reason and interpretation changes required')
    if not isinstance(o['remaining_unknown'],list):raise ValueError('Remaining unknown list required')
    return checks
