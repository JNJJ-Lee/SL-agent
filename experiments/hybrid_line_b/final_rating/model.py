import numpy as np
from . import signal as sm
gm=sm.gm

VERSION='scoped_monotone_gam_v1'

def ramp(v,left,right):return min(right-left,max(0.,v-left))-min(right-left,max(0.,-left))

def design(obs,t,stage):
    n,x,s=sm.design(obs,t,stage)
    main={name:int(sign) for name,sign in zip(n,s) if sign!=0 and not name.startswith(('curve:','joint:')) and '@' not in name}
    keep=[i for i,name in enumerate(n) if name not in main and not(name.startswith('curve:') and name[6:].split('#')[0] in main) and not('@' in name and name.split('@')[0] in main)]
    names=[n[i] for i in keep];cols=[x[:,i] for i in keep];signs=[int(s[i]) for i in keep]
    for name,direction in main.items():
        uncertainty=name.startswith('uncertainty:');lower,upper=(0.,1.) if uncertainty else (-4.,4.)
        knots=[.25,.5,.75] if uncertainty and t['basis']=='hinges' else t['knots'].get(name,[])
        bounds=[lower]+sorted(set(k for k in knots if lower<k<upper))+[upper]
        value=x[:,n.index(name)]
        for i,(left,right) in enumerate(zip(bounds[:-1],bounds[1:])):
            names.append(f'ramp:{name}#{i}');cols.append(np.clip(value-left,0.,right-left)-np.clip(-left,0.,right-left));signs.append(direction)
    return names,np.column_stack(cols),np.array(signs)

def infer(c,model):
    if set(model)!={'version','transform','candidate','confidence','calibration','profiles'} or model['version']!=VERSION or model['transform']['policy']!='strict':raise ValueError('Fixed strict monotone model parameters required')
    role=gm.compile_roles(c);scores={};terms={}
    for stage in ('candidate','confidence'):
        n,x,s=design([c],model['transform'],stage);p=model[stage]
        if set(p)!={'names','weights'} or n!=p['names']:raise ValueError('Feature schema drift')
        w=np.array(p['weights'],dtype=float)
        if w.shape!=(len(n),) or not np.isfinite(w).all() or np.any(w[s>0]<-1e-10) or np.any(w[s<0]>1e-10):raise ValueError('Complete support/signal direction violated')
        scores[stage]=float(gm.roles.sigmoid(x[0]@w));terms[stage]=[dict(name=name,value=float(v),coefficient=float(a),contribution=float(v*a),role_direction=int(d)) for name,v,a,d in zip(n,x[0],w,s)]
    if model['calibration'] not in ('shared','typed'):raise ValueError('Shared/type calibration required')
    profile=model['profiles'] if model['calibration']=='shared' else model['profiles'][c['base']['configuration']]
    if set(profile)!={'candidate_threshold','A_threshold'} or not all(gm.core.finite(v) and 0<v<1 for v in profile.values()):raise ValueError('Finite positive cutoffs required')
    grade=gm.roles.decide(scores['candidate'],scores['confidence'],role['witness']['A_route_established'],profile['candidate_threshold'],profile['A_threshold'])
    if role['witness']['all_primary_evidence_rejected']:grade='C'
    return dict(grade=grade,candidate_tendency=scores['candidate'],A_given_candidate_tendency=scores['confidence'],contributions=terms,witness=role['witness'],**profile,
        evidence_direction_policy='strict_visibility_geometry_signal_monotone_not_convex',physical_confirmation=False,old_grade_used=False,empirical_conditional_effects_require_interpretation=True)
