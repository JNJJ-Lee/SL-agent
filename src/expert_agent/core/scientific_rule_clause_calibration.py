"""Calibrate numeric limits of declared scientific conjunctions independently.

The rule grammar and directions are fixed by scientific operand meanings.
Calibration selects their limits from training measurements, not hidden ABC
weights or image features. Each conjunction is evaluated on ONE actual member
or ONE system, never mixed best values from unrelated candidates.
"""
from copy import deepcopy
import math
import numpy as np
from .unified_scientific_rule_policy import GROUP_SPECS,SYSTEM_SPECS,_blind

VERSION='scientific_clause_calibration_20261103_v1'
EXTRA_SPECS={
 'dominant_extent_psf':(1,'PSF FWHM',['R16','R17']),
 'dominant_tangency_deg':(-1,'deg',['R13','R17']),
 'minimum_conditional_vis_snr':(1,'conditional nominal S/N',['R10','R40']),
 'raw_elongation':(1,'observed support extent / raw normal FWHM',['R12','R37']),
 'raw_thickness_fraction':(-1,'observed raw normal FWHM / radius',['R15','R37']),
 'raw_profile_peak_snr':(1,'endpoint-baseline nominal S/N',['R10','R37']),
 'raw_width_change':(-1,'absolute raw/residual log width ratio',['R37','R40']),
}
MODES=('geometry_signal','conditional_colour','observed_profile')


def templates(mode):
    if mode not in MODES:raise ValueError('Declared scientific condition family required')
    result={
      'elongated_arc':['signal_snr','extent_psf','elongation','tangency_deg'],
      'curved_arc':['signal_snr','positive_coverage_deg','tangency_deg','curve_gain','center_error_psf'],
      'segmented_ring':['signal_snr','positive_coverage_deg','center_error_psf','thickness_fraction'],
      'arc_counter':['minimum_member_snr','counter_angle_deg','dominant_extent_psf','dominant_tangency_deg'],
      'multiple_images':['minimum_member_snr','azimuth_span_deg','system_center_error_psf'],
      'compact_double_colour':['minimum_member_snr','counter_angle_deg','colour_compatibility'],
    }
    if mode=='conditional_colour':
        for name in ('elongated_arc','curved_arc','segmented_ring'):result[name].append('conditional_vis_snr')
        for name in ('arc_counter','multiple_images'):result[name]+= ['minimum_conditional_vis_snr','colour_compatibility']
    if mode=='observed_profile':
        result['elongated_arc']=['signal_snr','extent_psf','raw_elongation','tangency_deg']
        result['segmented_ring']=['signal_snr','positive_coverage_deg','center_error_psf','raw_thickness_fraction']
        for name in ('elongated_arc','curved_arc','segmented_ring'):result[name].append('raw_profile_peak_snr')
    return result


def rows(case,mode):
    _blind(case);result={k:[] for k in templates(mode)}
    for h in case['hypotheses']:
        for g in h['groups']:
            for name in ('elongated_arc','curved_arc','segmented_ring'):
                result[name].append(dict(hypothesis_id=h['id'],group_id=g['id'],members=g.get('members',[]),values=g['values']))
        if len(h['groups'])>1:
            dominant=max(h['groups'],key=lambda g:g['values'].get('extent_psf') or -np.inf)
            source=dict(h['values'],dominant_extent_psf=dominant['values'].get('extent_psf'),
                        dominant_tangency_deg=dominant['values'].get('tangency_deg'))
            conditional=[g['values'].get('conditional_vis_snr') for g in h['groups']]
            source['minimum_conditional_vis_snr']=min(conditional) if all(v is not None for v in conditional) else None
            result['arc_counter'].append(dict(hypothesis_id=h['id'],group_id=None,members=h.get('members',[]),values=source))
            name='multiple_images' if len(h['groups'])>=3 else 'compact_double_colour'
            result[name].append(dict(hypothesis_id=h['id'],group_id=None,members=h.get('members',[]),values=source))
    return result


def _metrics(y,p):
    true=np.bincount(y,minlength=3);tp=np.bincount(y[y==p],minlength=3)
    accuracy=float(np.mean(y==p));balanced=float(np.mean(tp[true>0]/true[true>0]))
    return ((accuracy+balanced)/2,accuracy,balanced)


def fit_clauses(cases,labels,*,mode='geometry_signal',levels=5,iterations=4):
    if len(cases)!=len(labels) or not cases or any(g not in ('A','B','C') for g in labels):raise ValueError('Calibration-only aligned ABC targets required')
    spec={**GROUP_SPECS,**SYSTEM_SPECS,**EXTRA_SPECS};grammar=templates(mode);allrows=[rows(c,mode) for c in cases]
    y=np.array([{'C':0,'B':1,'A':2}[g] for g in labels]);compiled={};n=len(cases)
    for name,fields in grammar.items():
        group=[];indices=[]
        for i,collection in enumerate(allrows):
            group.extend(collection[name]);indices.extend([i]*len(collection[name]))
        values=np.array([[np.nan if r['values'].get(f) is None else r['values'][f] for f in fields] for r in group],float).reshape(-1,len(fields))
        cuts=[];passes=[]
        for d,field in enumerate(fields):
            oriented=spec[field][0]*values[:,d];finite=oriented[np.isfinite(oriented)]
            if 'snr' in field:finite=finite[finite>0]  # Positive excess is a scientific sign condition, not a chosen sigma gate.
            if len(finite):c=np.unique(np.r_[np.quantile(finite,np.linspace(0,1,levels)),np.nextafter(np.max(finite),np.inf)])
            else:c=np.array([0.])
            cuts.append(c);passes.append(np.isfinite(oriented[:,None])&(oriented[:,None]>=c[None,:]))
        compiled[name]=dict(fields=fields,values=values,cuts=cuts,passes=passes,indices=np.array(indices,int),cache={})
    def matched(name,parameters):
        data=compiled[name];key=tuple(parameters)
        if key not in data['cache']:
            valid=np.ones(len(data['indices']),bool)
            for d,p in enumerate(parameters):valid&=data['passes'][d][:,p]
            data['cache'][key]=np.bincount(data['indices'][valid],minlength=n)>0
        return data['cache'][key]
    def evaluate(params):
        a=np.zeros(n,bool);b=np.zeros(n,bool)
        for name,pair in params.items():a|=matched(name,pair[0]);b|=matched(name,pair[1])
        pred=np.where(a,2,np.where(b,1,0));return _metrics(y,pred)
    best=None
    for a_seed,b_seed in ((.65,.25),(.85,.5),(.5,.1)):
        params={name:[[min(len(c)-1,int(a_seed*(len(c)-1))) for c in data['cuts']],
                      [min(len(c)-1,int(b_seed*(len(c)-1))) for c in data['cuts']]] for name,data in compiled.items()}
        quality=evaluate(params)
        for _ in range(iterations):
            changed=False
            for name,data in compiled.items():
                for tier in (0,1):
                    for d,candidates in enumerate(data['cuts']):
                        original=params[name][tier][d];choice=original;value=quality
                        options=range(params[name][1][d],len(candidates)) if tier==0 else range(params[name][0][d]+1)
                        for option in options:
                            params[name][tier][d]=option;score=evaluate(params)
                            if score>value:value=score;choice=option
                        params[name][tier][d]=choice
                        if choice!=original:changed=True;quality=value
            if not changed:break
        if best is None or quality>best[0]:best=(quality,deepcopy(params))
    rules=[]
    for name,pair in best[1].items():
        data=compiled[name]
        for tier,grade in enumerate(('A','B')):
            conditions=[]
            for field,candidates,index in zip(data['fields'],data['cuts'],pair[tier]):
                direction,unit,ids=spec[field]
                conditions.append(dict(quantity=field,comparison='>=' if direction>0 else '<=',value=float(direction*candidates[index]),unit=unit,rule_ids=ids))
            support=int(matched(name,pair[tier]).sum())
            rules.append(dict(id=name+'_'+grade,route=name,consequence=grade,conditions=conditions,enabled=support>0,
                              training_matched_cases=support,all_conditions_same_member_or_system=True))
    return dict(version=VERSION,mode=mode,levels=levels,rules=rules,training_cases=n,training_objective=best[0][0],
                training_accuracy=best[0][1],training_balanced_accuracy=best[0][2],
                learned_hidden_ABC_weights=False,physical_probability=False,
                boundary_source='Independent limits selected from training measurement quantiles; declared scientific grammar',
                objective='Equal mean of overall and class-balanced agreement',no_extra_vote_from_duplicate_routes=True)


def predict_clauses(case,model):
    candidates=rows(case,model['mode']);matches=[];checks=[]
    for rule in model['rules']:
        if not rule['enabled']:continue
        for row in candidates[rule['route']]:
            conditions=[]
            for cond in rule['conditions']:
                value=row['values'].get(cond['quantity'])
                finite=value is not None and math.isfinite(value)
                met=finite and (value>=cond['value'] if cond['comparison']=='>=' else value<=cond['value'])
                conditions.append(dict(cond,observed=value,state='met' if met else 'not_met' if finite else 'not_measured'))
            record=dict(rule_id=rule['id'],consequence=rule['consequence'],hypothesis_id=row['hypothesis_id'],
                        group_id=row['group_id'],members=row['members'],conditions=conditions,
                        met=all(c['state']=='met' for c in conditions))
            checks.append(record)
            if record['met']:matches.append(record)
    grade='A' if any(r['consequence']=='A' for r in matches) else 'B' if matches else 'C'
    available=any(any(v is not None and isinstance(v,(int,float)) and math.isfinite(v) for v in r['values'].values()) for group in candidates.values() for r in group)
    return dict(grade=grade if available else None,matches=matches,checks=checks,
                physical_lens_probability=None,ordinary_structure_certified=False,
                rule_version=model['version'],meaning='Empirical visual grade, not physical confirmation')
