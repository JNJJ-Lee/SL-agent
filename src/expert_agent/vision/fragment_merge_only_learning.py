"""Merge-only learning with complete observed retention and learned appearance."""
import numpy as np
from . import fragment_partition_learning as base
from .fragment_stage_boundary_audit import retain_all,structural_check
from .fragment_partition_round02 import sample_weights


def fit_appearance(x):
    x=np.asarray(x,float);mean=x.mean(axis=0);centered=x-mean
    covariance=centered.T@centered/max(1,len(x))
    values,vectors=np.linalg.eigh(covariance)
    n=min(16,x.shape[1],len(x))
    return dict(mean=mean.tolist(),components=vectors[:,-n:][:,::-1].T.tolist(),training_rows=len(x))


def encode_appearance(encoder,x):
    return (np.asarray(x,float)-np.asarray(encoder['mean']))@np.asarray(encoder['components']).T


def matrices(c,appearance=None):
    f=c['features'];gx=f['group_x'];ax=f['atom_x'];idx={tuple(g):i for i,g in enumerate(f['members'])}
    lookup={a:i for i,a in enumerate(f['atoms'])}
    pcs=encode_appearance(appearance,c['patches']) if appearance is not None else np.empty((len(gx),0))
    pairs=[]
    for (a,b),row in zip(f['pair_ids'],f['pair_x']):
        va,vb=ax[lookup[a]],ax[lookup[b]];j=idx[tuple(sorted((a,b)))]
        pa,pb=pcs[idx[(a,)]],pcs[idx[(b,)]]
        pairs.append(np.r_[row,(va+vb)/2,np.minimum(va,vb),np.maximum(va,vb),
            gx[j,4:56],pcs[j],(pa+pb)/2,np.abs(pa-pb)])
    width=len(f['pair_x'][0])+3*ax.shape[1]+52+3*pcs.shape[1] if len(f['pair_ids']) else 19+3*ax.shape[1]+52+3*pcs.shape[1]
    return dict(whole=np.column_stack([gx,pcs]),pair=np.asarray(pairs).reshape(-1,width))


def train(cases,pixels=False):
    from catboost import CatBoostRegressor
    encoder=None
    if pixels:
        selected=[]
        for c in cases:
            x=c['patches'];ids=np.unique(np.linspace(0,len(x)-1,min(8,len(x))).astype(int));selected.extend(x[ids])
        encoder=fit_appearance(selected)
    models={}
    for task in ('whole','pair'):
        x=[];y=[];groups=[]
        for c in cases:
            f=c['features'];r=c['reference'];values=matrices(c,encoder)[task]
            targets=([base.group_target(g,r) if any(base.atom_target(a,r)==1 for a in g) else None for g in f['members']]
                     if task=='whole' else [base.pair_target(a,b,r) for a,b in f['pair_ids']])
            for v,t in zip(values,targets):
                if t is not None:x.append(v);y.append(t);groups.append(c['group'])
        model=CatBoostRegressor(iterations=192,depth=6,learning_rate=.1,loss_function='RMSE',thread_count=4,
            random_seed=20261103,verbose=False,allow_writing_files=False)
        x=np.array(x,float);x[~np.isfinite(x)]=np.nan
        model.fit(x,y,sample_weight=sample_weights(groups,y));models[task]=model
    return dict(models=models,appearance=encoder,training_groups=sorted({c['group'] for c in cases}),pixels=pixels)


def scores(c,model,rounds):
    values=matrices(c,model['appearance']);out={}
    for task,x in values.items():
        x=np.array(x,float,copy=True);x[~np.isfinite(x)]=np.nan
        out[task]=model['models'][task].predict(x,ntree_end=rounds) if len(x) else []
    return dict(whole=out['whole'],pair=dict(zip(c['features']['pair_ids'],out['pair'])))


def decode(features,whole_scores,pair_scores,config):
    utilities=[]
    for g,q in zip(features['members'],whole_scores):
        n=len(g)
        value=(n*(q-config['group_cut'])+sum(pair_scores[tuple(sorted((a,b)))]-config['pair_cut']
            for i,a in enumerate(g) for b in g[i+1:])/max(1,n-1)) if n>1 else 0.
        utilities.append(float(value))
    result=base.select_partition(features['atoms'],features['members'],utilities)
    return retain_all(result['recommended_partition'],features['atoms'])


def metrics(partition,c):
    r=c['reference'];m=base.evaluate_partition(partition,r,c['features']['areas']);s=structural_check(partition,r)
    wanted={a for g in r['fragments']['image_groups'] for a in g['atoms']}
    m['structural_exact']=s['known_structure_exact'];m['structural_predicted_groups']=sum(bool(set(g)&wanted) for g in partition)
    return m


def summarize(rows):
    m=base.aggregate_metrics(rows)
    m['structural_exact_cases']=sum(r['structural_exact'] for r in rows)
    m['structural_f1']=2*m['exact_groups']/max(1,m['reference_groups']+sum(r['structural_predicted_groups'] for r in rows))
    return m


def choose(predictions):
    trials=[]
    for rounds in (96,192):
        selected=[p for p in predictions if p['rounds']==rounds]
        gc=np.unique(np.quantile(np.concatenate([r['scores']['whole'] for r in selected]),np.linspace(.05,.95,11)))
        pairvalues=[v for p in selected for v in p['scores']['pair'].values()]
        pc=np.unique(np.quantile(pairvalues,[.2,.4,.6,.8])) if pairvalues else [.5]
        for a in gc:
            for b in pc:
                cfg=dict(rounds=rounds,group_cut=float(a),pair_cut=float(b))
                result=summarize([metrics(decode(p['case']['features'],p['scores']['whole'],p['scores']['pair'],cfg),p['case']) for p in selected])
                trials.append(dict(configuration=cfg,metrics=result))
    return max(trials,key=lambda r:(r['metrics']['structural_exact_cases'],r['metrics']['structural_f1'],r['metrics']['multi_group_f1'])),trials
