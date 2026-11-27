"""Learn case-level preferences without inventing fragment-pair supervision."""
from itertools import combinations
import warnings
import numpy as np
from . import fragment_merge_only_learning as upstream
from .fragment_stage_boundary_audit import retain_all,structural_check
from . import fragment_partition_learning as base

DISPUTED={'C067','C144','C206','C243','C246'}


def feedback_to_pair_targets(review):return {}


def canonical(partition):return tuple(sorted(tuple(sorted(g)) for g in partition))


def feedback_key(partition,c):
    wanted={a for g in c['reference']['fragments']['image_groups'] for a in g['atoms']}
    return canonical(g for g in partition if set(g)&wanted)


def training_label(partition,c,review=None,reviewed_partition=None):
    key=feedback_key(partition,c)
    same=review is not None and reviewed_partition is not None and key==feedback_key(reviewed_partition,c)
    if same and review.get('alternate_partition_accepted',False):return 1,'explicit_whole_acceptance'
    if c['case'] in DISPUTED:
        if same and set(review.get('tags',[]))&{'wrong_merge','missed_merge'}:return 0,'explicit_whole_rejection_disputed_reference'
        return None,'disputed_reference_unresolved'
    if not c['reference']['fragments']['image_groups']:return None,'no_reference_structure'
    check=structural_check(partition,c['reference'])
    if same and 'wrong_merge' in review.get('tags',[]):return 0,'explicit_whole_rejection'
    if check['known_structure_exact']:return 1,'reference_complete'
    if same and set(review.get('tags',[]))&{'wrong_merge','missed_merge'}:return 0,'explicit_whole_rejection'
    assigned={a:g['id'] for g in c['reference']['fragments']['image_groups'] for a in g['atoms']}
    if check['mixed_groups'] or any(len({assigned[a] for a in g if a in assigned})>1 for g in partition):return 0,'incompatible_reference_merge'
    return None,'compatible_or_uncertain_not_negative'


def original_positive(c):
    if c['case'] in DISPUTED or not c['reference']['fragments']['image_groups']:return None
    return retain_all([g['atoms'] for g in c['reference']['fragments']['image_groups']],c['features']['atoms'])


def _utility(partition,features,scores,config):
    index={tuple(g):i for i,g in enumerate(features['members'])};total=0.
    for g in partition:
        g=tuple(sorted(g));n=len(g)
        if n>1:
            total+=n*(scores['whole'][index[g]]-config['group_cut'])+sum(scores['pair'][tuple(sorted((a,b)))]-config['pair_cut'] for a,b in combinations(g,2))/(n-1)
    return float(total)


def generate_candidates(features,scores,default_config=None,limit=64):
    """Bounded label-blind thresholds + local split/join over measured groups."""
    q=np.asarray(scores['whole']);pair=list(scores['pair'].values())
    default_config=default_config or dict(group_cut=float(np.median(q)),pair_cut=float(np.median(pair)) if pair else .5)
    registered={tuple(g) for g in features['members']};pool={};origins={}
    def add(p,origin):
        p=canonical(retain_all(p,features['atoms']))
        if any(g not in registered for g in p):return
        pool.setdefault(p,_utility(p,features,scores,default_config));origins.setdefault(p,[])
        if origin not in origins[p]:origins[p].append(origin)
    initial=upstream.decode(features,q,scores['pair'],default_config);add(initial,'default_upstream')
    add([[a] for a in features['atoms']],'all_separate')
    for a in np.unique(np.quantile(q,np.linspace(.05,.95,7))):
        for b in np.unique(np.quantile(pair,[.2,.5,.8])) if pair else [.5]:
            add(upstream.decode(features,q,scores['pair'],dict(group_cut=float(a),pair_cut=float(b))),'measured_score_variation')
    seeds=sorted(pool,key=lambda p:(-pool[p],p))[:4]
    for p in seeds:
        for i,g in enumerate(p):
            if len(g)>1:add([h for j,h in enumerate(p) if j!=i]+[(a,) for a in g],'local_split')
        for i,j in combinations(range(len(p)),2):
            union=tuple(sorted(p[i]+p[j]))
            if union in registered:add([g for k,g in enumerate(p) if k not in (i,j)]+[union],'local_join')
            for donor,receiver in [(i,j),(j,i)]:
                if len(p[donor])<2:continue
                for a in p[donor]:
                    left=tuple(v for v in p[donor] if v!=a);right=tuple(sorted(p[receiver]+(a,)))
                    if left in registered and right in registered:add([g for k,g in enumerate(p) if k not in (i,j)]+[left,right],'local_transfer')
    ordered=sorted(pool,key=lambda p:(-pool[p],p));initial=canonical(initial)
    selected=ordered[:limit]
    if initial not in selected:selected=selected[:limit-1]+[initial]
    selected=sorted(selected,key=lambda p:(-pool[p],p))
    return [dict(partition=[list(g) for g in p],upstream_priority=pool[p],origins=origins[p]) for p in selected]


def partition_features(partition,features,upstream_priority):
    index={tuple(g):i for i,g in enumerate(features['members'])};partition=canonical(partition)
    if any(g not in index for g in partition):raise ValueError('Partition contains unmeasured group')
    rows=features['group_x'][[index[g] for g in partition]];owner={a:i for i,g in enumerate(partition) for a in g}
    if set(owner)!=set(features['atoms']) or sum(map(len,partition))!=len(owner):raise ValueError('Complete disjoint observation coverage required')
    inside=[];outside=[]
    for (a,b),v in zip(features['pair_ids'],features['pair_x']):
        (inside if owner[a]==owner[b] else outside).append(v)
    width=features['pair_x'].shape[1]
    sizes=np.array([len(g) for g in partition]);area=np.array([sum(features['areas'][a] for a in g) for g in partition],float)
    return np.r_[len(partition),np.mean(sizes),np.max(sizes),np.std(sizes),sum(sizes==1),
        np.max(area)/area.sum(),np.std(area)/max(1.,np.mean(area)),upstream_priority,
        base._stats(rows,features['group_x'].shape[1]),base._stats(inside,width),base._stats(outside,width)]


def build_training_query(c,natural,review=None,reviewed_partition=None):
    rows={canonical(r['partition']):dict(r,origin='natural') for r in natural}
    for partition,origin in [(original_positive(c),'reference_training_only'),
            (reviewed_partition if review else None,'review_anchor_training_only')]:
        if partition is None:continue
        key=canonical(retain_all(partition,c['features']['atoms']))
        if any(g not in {tuple(v) for v in c['features']['members']} for g in key):continue
        if key not in rows:
            # Do not teach the selector an injected-answer marker. Numeric
            # priority is computed exactly as for naturally generated groups.
            sample=natural[0]
            rows[key]=dict(partition=[list(g) for g in key],upstream_priority=0.,origin=origin)
    output=[]
    for r in rows.values():
        y,why=training_label(r['partition'],c,review,reviewed_partition)
        if y is not None:output.append(dict(r,y=y,label_source=why))
        elif why=='compatible_or_uncertain_not_negative':
            output.append(dict(r,y=.5,label_source='compatible_unjudged_completion_preference'))
    return output


def fit_ranker(queries):
    from catboost import CatBoostRanker
    x=[];y=[];group_ids=[];pairs=[];weights=[];used=[]
    for c,rows,scores,config in queries:
        if len({r['y'] for r in rows})<2:continue
        start=len(x);labels=[]
        for j,r in enumerate(rows):
            priority=_utility(r['partition'],c['features'],scores,config)
            x.append(partition_features(r['partition'],c['features'],priority));y.append(r['y']);group_ids.append(len(used))
            labels.append((start+j,r['y']))
        candidates=[(a,b) for a,ya in labels for b,yb in labels if ya>yb]
        if len(candidates)>32:
            ids=np.unique(np.linspace(0,len(candidates)-1,32).astype(int));candidates=[candidates[i] for i in ids]
        pairs.extend(candidates);weights.extend([1/len(candidates)]*len(candidates));used.append(c['group'])
    if not pairs:raise ValueError('No unambiguous positive/negative whole-partition preferences')
    model=CatBoostRanker(iterations=192,depth=4,learning_rate=.1,loss_function='PairLogit',
        random_seed=20261103,thread_count=4,verbose=False,allow_writing_files=False)
    x=np.asarray(x,float);x[~np.isfinite(x)]=np.nan
    model.fit(x,y,group_id=group_ids,pairs=pairs,pairs_weight=weights)
    return model,dict(query_count=len(used),training_groups=sorted(set(used)),rows=len(y),pairs=len(pairs),
        positive_rows=sum(v==1 for v in y),negative_rows=sum(v==0 for v in y),
        unjudged_preference_rows=sum(v==.5 for v in y),feature_count=x.shape[1])


def rank(model,c,natural):
    x=np.array([partition_features(r['partition'],c['features'],r['upstream_priority']) for r in natural],float)
    x[~np.isfinite(x)]=np.nan
    scores=model.predict(x)
    ids=sorted(range(len(natural)),key=lambda i:(-scores[i],canonical(natural[i]['partition'])))
    return [dict(natural[i],selector_score=float(scores[i])) for i in ids]
