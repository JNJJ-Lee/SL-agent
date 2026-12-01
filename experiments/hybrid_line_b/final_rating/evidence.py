import json
import numpy as np
from . import roles
core=roles.facts_core

VERSION='scoped_evidence_gam_v1'

PIXEL_KEYS=('positive_fraction','strong_fraction','top_flux_fraction','foreground_relative_arc_contrast','angular_fill','interior_gap_fraction','island_count','psf_peaks','effective_area_psf')

TOPOLOGY={'angular_fill','interior_gap_fraction','island_count','psf_peaks'}

SHAPE={'arc:arc_morphology','multiple:first_shape','multiple:second_shape'}

STRICT=SHAPE|{'arc:'+k for k in ('angle','length','alignment','local_tangential')}|{'multiple:'+k for k in core.MULTI}|{'gate='+g+':'+k for g in ('arc','multiple') for k in ('radial_prominence','radial_sharpness','annular_prominence','annular_sharpness')}

def compile_roles(c):
    # Keep old artifacts immutable; validate new ingress and bridge two nullable
    # legacy helper operands without converting missing evidence into measured zero.
    if not isinstance(c,dict) or set(c) not in ({'base','pixels','witness','dependency_loss'},{'base','pixels','witness','dependency_loss','native_hints'}):raise ValueError('Only measured inputs allowed')
    pixel=c['pixels']
    if set(pixel)!=roles.PIXEL_SCHEMA:raise ValueError('Measured pixel schema required')
    for k in ('island_count','psf_peaks','effective_area_psf','valid_pixels','pixel_count'):
        v=pixel[k]
        if v is not None and (not core.finite(v) or v<0):raise ValueError('Nonnegative finite count/area or None required')
    w=c['witness']
    for k in ('layout','min_separation','span','radius_ratio'):
        if w[k] is not None and not core.finite(w[k]):raise ValueError('Finite witness geometry or None required')
    for pair in w['pair_geometry']:
        if set(pair)!={'first','second','layout','min_separation'}:raise ValueError('Exact pair geometry schema required')
        if any(pair[k] is not None and not core.finite(pair[k]) for k in ('layout','min_separation')):raise ValueError('Finite pair geometry or None required')
    bridged={**c,'pixels':{**pixel,**{k:0. for k in ('island_count','psf_peaks') if pixel[k] is None}}}
    r=roles.compile_roles(bridged,'pixel')
    if pixel['island_count'] is None:r['uncertainty']['disconnected_low_visibility']=None
    if pixel['psf_peaks'] is None:r['context']['psf_peak_pattern']=None
    return r

def pixel_value(k,v):
    if v is None:return None
    return float(np.log1p(max(0.,v))) if k in ('island_count','psf_peaks','effective_area_psf') else min(2.,max(0.,v))

def valid_column(c,name):
    if name.startswith('pixel:'):
        k=name.split(':')[1]
        return c['pixels'][k] is not None and not (c['base']['configuration']=='multiple' and k in TOPOLOGY)
    group,k=name.split(':',1);b=c['base']
    if group.startswith('gate=') and group[5:]!=('multiple' if b['configuration']=='multiple' else 'arc'):return False
    return core.applicable(b,k) and b[k] is not None

def raw_values(c,t):
    compile_roles(c)
    raw=core.named_values(c['base'],t['base'],'gated')
    vals={k:float(v) for k,v in raw.items() if not k.startswith('common:')}
    for k in PIXEL_KEYS:
        v=pixel_value(k,c['pixels'][k]);stat=t['pixels'][k]
        if c['base']['configuration']=='multiple' and k in TOPOLOGY:v=None
        vals['pixel:'+k]=0. if v is None else max(-4.,min(4.,(v-stat['center'])/stat['scale']))
    return vals

def fit_transform(obs,policy='strict',basis='hinges',interactions=True):
    if policy not in ('shape','strict') or basis not in ('linear','hinges') or type(interactions) is not bool:raise ValueError('Declared trial modes only')
    for c in obs:compile_roles(c)
    ordered=sorted([c['base'] for c in obs],key=lambda b:json.dumps(b,sort_keys=True,allow_nan=False))
    t=dict(base=core.fit_transform(ordered),pixels={},policy=policy,basis=basis,interactions=interactions,knots={})
    for k in PIXEL_KEYS:
        v=sorted(pixel_value(k,c['pixels'][k]) for c in obs if c['pixels'][k] is not None and not(c['base']['configuration']=='multiple' and k in TOPOLOGY))
        t['pixels'][k]=dict(center=float(np.median(v)) if v else 0.,scale=max(.1,float(np.std(v))) if v else 1.)
    if basis=='hinges':
        rows=[raw_values(c,t) for c in obs]
        for name in rows[0]:
            if ':' not in name:continue
            # Quantiles of observed, applicable values only; no labels or imputation zeros.
            v=sorted(row[name] for c,row in zip(obs,rows) if valid_column(c,name))
            if len(set(v))>4:t['knots'][name]=sorted(set(float(x) for x in np.quantile(v,[.2,.4,.6,.8])))
    return t

def interaction_values(c):
    b=c['base'];arc=b['configuration']!='multiple'
    def value(k):return None if not core.applicable(b,k) or b[k] is None else max(0.,core.transformed(k,b[k]))
    pairs=(('shape_radial','arc_morphology','radial_prominence'),('shape_annular','arc_morphology','annular_prominence'),
        ('shape_radial_clarity','arc_morphology','radial_sharpness'),('shape_annular_clarity','arc_morphology','annular_sharpness'),
        ('radial_visible_sharp','radial_prominence','radial_sharpness'),('annular_visible_sharp','annular_prominence','annular_sharpness'),
        ('alignment_length','alignment','length'),('pair_anchor_layout','first_shape','multi_layout'),('pair_other_layout','second_shape','multi_layout'),
        ('layout_color','multi_layout','color_consistency'),('signal_foreground','integrated_snr','foreground_fraction'),('narrowness_foreground','width','foreground_fraction'))
    out={}
    for name,a,bkey in pairs:
        a,bv=value(a),value(bkey);out['joint:'+name]=0. if a is None or bv is None else a*bv
    return out

def design(obs,t,stage):
    if stage not in ('candidate','confidence'):raise ValueError('Declared stages only')
    protected=STRICT if t['policy']=='strict' else SHAPE
    rows=[];names=None;signs=None
    for c in obs:
        vals=raw_values(c,t);sgn={n:int(n in protected) for n in vals}
        for name,knots in t['knots'].items():
            for i,knot in enumerate(knots):
                n=f'curve:{name}#{i}';vals[n]=max(0.,vals[name]-knot)-max(0.,-knot);sgn[n]=int(name in protected)
        if t['interactions']:
            for n,v in interaction_values(c).items():
                vals[n]=v
                sgn[n]=1 if t['policy']=='strict' and n not in ('joint:signal_foreground','joint:narrowness_foreground') else int(n.startswith(('joint:shape_','joint:pair_')))
        if stage=='confidence':
            risk=compile_roles(c)['uncertainty']
            for k,v in risk.items():
                if k.startswith('native_'):continue
                # A radial/annular disagreement is not separable from visibility.
                # Strict policy excludes this proxy to guarantee whole-response visibility direction.
                if t['policy']=='strict' and k=='profile_direction_disagreement':continue
                n='uncertainty:'+k;vals[n]=0. if v is None else v;sgn[n]=-1
                if t['basis']=='hinges':
                    for knot in (.25,.5,.75):
                        nk=f'{n}@{knot}';vals[nk]=0. if v is None else max(0.,v-knot);sgn[nk]=-1
        if names is None:names=list(vals);signs=np.array([sgn[n] for n in names])
        elif names!=list(vals):raise ValueError('Feature schema drift')
        rows.append([vals[n] for n in names])
    return names,np.asarray(rows,dtype=float),signs

def infer(c,model):
    if set(model)!={'version','transform','candidate','confidence','calibration','profiles'} or model['version']!=VERSION:raise ValueError('Only fitted inference parameters accepted')
    role=compile_roles(c);scores={};terms={}
    for stage in ('candidate','confidence'):
        names,x,s=design([c],model['transform'],stage);p=model[stage]
        if set(p)!={'names','weights'} or names!=p['names']:raise ValueError('Feature schema drift')
        w=np.array(p['weights'],dtype=float)
        if w.shape!=(len(names),) or not np.isfinite(w).all() or np.any(w[s>0]<-1e-10) or np.any(w[s<0]>1e-10):raise ValueError('Invalid coefficient directions')
        scores[stage]=float(roles.sigmoid(x[0]@w));terms[stage]=[dict(name=n,value=float(v),coefficient=float(a),contribution=float(v*a),role_direction=int(d)) for n,v,a,d in zip(names,x[0],w,s)]
    if model['calibration'] not in ('shared','typed'):raise ValueError('Declared calibration only')
    profile=model['profiles'] if model['calibration']=='shared' else model['profiles'][c['base']['configuration']]
    if set(profile)!={'candidate_threshold','A_threshold'} or not all(core.finite(v) and 0<v<1 for v in profile.values()):raise ValueError('Finite shared/type cutoffs only')
    grade=roles.decide(scores['candidate'],scores['confidence'],role['witness']['A_route_established'],profile['candidate_threshold'],profile['A_threshold'])
    if role['witness']['all_primary_evidence_rejected']:grade='C'
    return dict(grade=grade,candidate_tendency=scores['candidate'],A_given_candidate_tendency=scores['confidence'],contributions=terms,witness=role['witness'],**profile,
        physical_confirmation=False,old_grade_used=False,empirical_conditional_effects_require_interpretation=True)
