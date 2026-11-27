"""Controlled stronger-model/context experiments, over unchanged observations."""
from collections import defaultdict
from itertools import combinations
import warnings
import numpy as np
from . import fragment_partition_learning as base
from .candidate_science_features import CANDIDATE_FEATURE_NAMES
from .unified_proposal_ranking import fit_priority, predict_priority

CONTEXT_FIELDS=('median_radius_psf','radial_90_10_psf','angular_span_deg','axis_ratio',
    'extent_major_psf','mean_raw_over_rms','raw_peak_over_mean','core_positive_fraction',
    'positive_radial_width_psf','tangent_median_deg','circle_center_error_psf',
    'VIS_Y_mag','VIS_J_mag','VIS_H_mag','VIS_Y_control_shift')
CONTEXT_NAMES=tuple(f'observation_{stat}_{n}' for stat in ('relative_iqr','percentile') for n in CONTEXT_FIELDS)+tuple(
    f'external_{stat}_{n}' for stat in ('mean','minimum','maximum') for n in base.PAIR_FEATURE_NAMES)+('external_atom_count','member_area_fraction')


def contextualize(features):
    """No labels, primary-image choice, connectivity test or detection changes."""
    f=features;atoms=f['atoms'];indices=[list(CANDIDATE_FEATURE_NAMES).index(n) for n in CONTEXT_FIELDS]
    values=np.asarray(f['atom_x'],float)[:,indices]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(values,axis=0);spread=np.nanquantile(values,.75,axis=0)-np.nanquantile(values,.25,axis=0)
    pairs={tuple(sorted(k)):v for k,v in zip(f['pair_ids'],f['pair_x'])}
    total=sum(f['areas'].values())
    def context(members,own):
        outside=sorted(set(atoms)-set(members));own=np.asarray(own,float)[indices]
        z=np.divide(own-med,spread,out=np.zeros_like(own),where=np.isfinite(spread)&(spread>0))
        z[~np.isfinite(own)|~np.isfinite(med)]=np.nan
        rank=np.array([np.mean(v[np.isfinite(v)]<=a) if np.isfinite(a) and np.isfinite(v).any() else np.nan for a,v in zip(own,values.T)])
        external=[pairs[tuple(sorted((a,b)))] for a in members for b in outside]
        return np.r_[z,rank,base._stats(external,len(base.PAIR_FEATURE_NAMES)),len(outside),sum(f['areas'][a] for a in members)/total]
    atom_context={a:context([a],f['atom_x'][i]) for i,a in enumerate(atoms)}
    group_context=[context(g,row[4:4+len(CANDIDATE_FEATURE_NAMES)]) for g,row in zip(f['members'],f['group_x'])]
    pair_context=[np.r_[(atom_context[a][:30]+atom_context[b][:30])/2,np.abs(atom_context[a][:30]-atom_context[b][:30])] for a,b in f['pair_ids']]
    return dict(f,group_x=np.column_stack([f['group_x'],group_context]),
        atom_x=np.column_stack([f['atom_x'],[atom_context[a] for a in atoms]]),
        pair_x=np.column_stack([f['pair_x'],np.asarray(pair_context).reshape(-1,60)]))


def feature_names(context):
    return dict(whole=base.GROUP_FEATURE_NAMES+(CONTEXT_NAMES if context else ()),
        atom=tuple(CANDIDATE_FEATURE_NAMES)+(CONTEXT_NAMES if context else ()),
        pair=base.PAIR_FEATURE_NAMES+(tuple(f'endpoint_{stat}_{name}' for stat in ('mean','difference') for name in CONTEXT_NAMES[:30]) if context else ()))


def sample_weights(groups,labels):
    bygroup=defaultdict(lambda:defaultdict(list))
    for i,(g,y) in enumerate(zip(groups,labels)):bygroup[g][y].append(i)
    weights=np.zeros(len(labels))
    for classes in bygroup.values():
        for ids in classes.values():weights[ids]=1/(len(bygroup)*len(classes)*len(ids))
    return weights*len(labels)


def train_models(cases,backend,context):
    names=feature_names(context);models={}
    for task in ('whole','atom','pair'):
        x=[];y=[];groups=[]
        for c in cases:
            f=c['context_features'] if context else c['features'];ref=c['reference']
            if task=='whole': rows=zip(f['group_x'],[base.group_target(g,ref) for g in f['members']])
            elif task=='atom':rows=zip(f['atom_x'],[base.atom_target(a,ref) for a in f['atoms']])
            else:rows=zip(f['pair_x'],[base.pair_target(a,b,ref) for a,b in f['pair_ids']])
            for vector,label in rows:
                if label is not None:x.append(vector);y.append(label);groups.append(c['group'])
        x=np.asarray(x,float);x[~np.isfinite(x)]=np.nan
        if backend=='light':model=fit_priority(x,y,groups,rounds=128,depth=3,feature_names=names[task])
        elif backend=='catboost':
            from catboost import CatBoostRegressor
            model=CatBoostRegressor(iterations=128,depth=6,learning_rate=.1,loss_function='RMSE',
                random_seed=20261103,thread_count=4,verbose=False,allow_writing_files=False)
            model.fit(x,y,sample_weight=sample_weights(groups,y))
        else:raise ValueError('Unknown model family')
        models[task]=model
    return dict(models=models,backend=backend,context=context,names=names,
                training_groups=sorted({c['group'] for c in cases}))


def predict_scores(features,models,rounds):
    result={}
    for task,key in [('whole','group_x'),('atom','atom_x'),('pair','pair_x')]:
        x=np.array(features[key],dtype=float,copy=True);x[~np.isfinite(x)]=np.nan
        if not len(x):scores=np.array([])
        elif models['backend']=='light':scores=predict_priority(models['models'][task],x,rounds=rounds,feature_names=models['names'][task])
        else:scores=models['models'][task].predict(x,ntree_end=rounds)
        result[task]=scores
    return dict(whole=result['whole'],atom=dict(zip(features['atoms'],result['atom'])),pair=dict(zip(features['pair_ids'],result['pair'])))


def choose_trial(trials,objective):
    if objective not in ('groups','cases'):raise ValueError('Unknown selection objective')
    def quality(r):
        s=r['metrics']
        rest=(s['group_f1'],s['multi_group_f1'],s['pixel_membership_score'])
        return (s['exact_cases'],)+rest if objective=='cases' else (s['group_f1'],s['multi_group_f1'],s['exact_cases'],s['pixel_membership_score'])
    return max(trials,key=quality)
