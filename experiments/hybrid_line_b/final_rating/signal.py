import numpy as np
from . import evidence as gm

def design(obs,t,stage):
    n,x,s=gm.design(obs,t,stage);s=s.copy()
    for i,name in enumerate(n):
        base=name[6:].split('#')[0] if name.startswith('curve:') else name
        if base in {f'gate={g}:{k}' for g in ('arc','multiple') for k in ('peak_snr','integrated_snr')} or base=='joint:signal_foreground':s[i]=1
    return n,x,s

def infer(c,model):
    if model['transform']['policy']!='strict':raise ValueError('Signal supplement requires strict primary policy')
    for stage in ('candidate','confidence'):
        n,x,s=design([c],model['transform'],stage);p=model[stage];w=np.array(p['weights'])
        if n!=p['names'] or w.shape!=(len(n),) or not np.isfinite(w).all() or np.any(w[s>0]<-1e-10) or np.any(w[s<0]>1e-10):raise ValueError('Complete signal/support direction violated')
    result=gm.infer(c,model)
    for stage in ('candidate','confidence'):
        n,x,s=design([c],model['transform'],stage)
        for term,direction in zip(result['contributions'][stage],s):term['role_direction']=int(direction)
    result['evidence_direction_policy']='strict_signal'
    return result
