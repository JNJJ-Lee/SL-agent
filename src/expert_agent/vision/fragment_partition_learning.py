"""Learn and select ONE disjoint observed-fragment partition; never ABC.

Inputs are frozen measurements, not images or reference identities. A disconnected
group is eligible. Choosing it adds no gap pixels or measured arc length. Exact
group targets describe operational completion, not physical source confirmation.
"""
from functools import lru_cache
from itertools import combinations
import warnings
import numpy as np

from .candidate_science_features import CANDIDATE_FEATURE_NAMES, PAIR_COLOUR_NAMES, pair_colour_features
from .grouping_learning import PAIR_NAMES
from .unified_proposal_ranking import predict_priority

VERSION = 'direct_fragment_partition_20261103_v1'
PAIR_FEATURE_NAMES = tuple(PAIR_NAMES) + tuple(PAIR_COLOUR_NAMES)
GROUP_FEATURE_NAMES = ('member_count', 'observation_area_fraction', 'chain_mst_max_gap_psf',
                       'chain_mst_mean_gap_psf') + tuple(CANDIDATE_FEATURE_NAMES) + tuple(
    f'atom_{stat}_{name}' for stat in ('mean','minimum','maximum') for name in CANDIDATE_FEATURE_NAMES) + tuple(
    f'pair_{stat}_{name}' for stat in ('mean','minimum','maximum') for name in PAIR_FEATURE_NAMES)


def _labels(reference):
    assigned={a:g['id'] for g in reference['fragments']['image_groups'] for a in g['atoms']}
    split=set(reference.get('needs_split_atoms', []))
    unwanted=(set(reference['fragments']['unknown_atoms']) | set(reference['fragments']['excluded_atoms']))-split
    return assigned, unwanted, split


def group_target(members, reference):
    assigned, unwanted, split=_labels(reference); members=set(members)
    if not members or members & split or not members <= set(assigned)|unwanted: return None
    expected={frozenset(g['atoms']) for g in reference['fragments']['image_groups']}
    return int(frozenset(members) in expected)


def pair_target(a, b, reference):
    assigned, unwanted, split=_labels(reference)
    if a in split or b in split: return None
    if a in assigned and b in assigned: return int(assigned[a]==assigned[b])
    if (a in assigned and b in unwanted) or (b in assigned and a in unwanted): return 0
    return None


def atom_target(a, reference):
    assigned, unwanted, split=_labels(reference)
    return None if a in split else 1 if a in assigned else 0 if a in unwanted else None


def _stats(values, width):
    if not len(values): return np.full(width*3, np.nan)
    values=np.asarray(values, float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.r_[np.nanmean(values,axis=0), np.nanmin(values,axis=0), np.nanmax(values,axis=0)]


def _mst_gaps(members, pairs):
    if len(members)<2: return [0.,0.]
    parent={a:a for a in members}
    def find(a):
        while parent[a]!=a: a=parent[a]
        return a
    chosen=[]
    for distance,a,b in sorted((pairs[tuple(sorted((a,b)))][0],a,b) for a,b in combinations(members,2)):
        if not np.isfinite(distance): continue
        left,right=find(a),find(b)
        if left!=right: parent[left]=right; chosen.append(distance)
    return [max(chosen),float(np.mean(chosen))] if len(chosen)==len(members)-1 else [np.nan,np.nan]


def build_features(measurement, pair_geometry):
    """No references/ABC accepted. Geometry and colours are actual cached data."""
    if list(measurement['feature_names']) != list(CANDIDATE_FEATURE_NAMES):
        raise ValueError('Candidate feature schema mismatch')
    groups=measurement['groups']; atoms=sorted({a for g in groups for a in g['atoms']})
    single={g['atoms'][0]:g for g in groups if len(g['atoms'])==1}
    if set(single)!=set(atoms): raise ValueError('Every observed atom needs a measured singleton')
    pairs={}
    for a,b in combinations(atoms,2):
        key=(a,b)
        geom=pair_geometry.get(key)
        if geom is None or len(geom)!=len(PAIR_NAMES): raise ValueError('Missing actual pair geometry')
        pairs[key]=np.r_[geom,pair_colour_features(measurement['atomic_photometry'],[a],[b])]
    area=sum(g['footprint_pixels'] for g in single.values())
    x=[]; members=[]
    for g in groups:
        ids=tuple(sorted(g['atoms']))
        if not ids or len(set(ids))!=len(ids): raise ValueError('Unique nonempty observed candidate members required')
        vector=np.r_[len(ids),g['footprint_pixels']/area,*_mst_gaps(ids,pairs),
            g['features'],_stats([single[a]['features'] for a in ids],len(CANDIDATE_FEATURE_NAMES)),
            _stats([pairs[a,b] for a,b in combinations(ids,2)],len(PAIR_FEATURE_NAMES))]
        if len(vector)!=len(GROUP_FEATURE_NAMES): raise ValueError('Whole group feature schema mismatch')
        x.append(vector);members.append(ids)
    return dict(atoms=atoms, members=members, group_x=np.array(x,float),
                atom_x=np.array([single[a]['features'] for a in atoms],float),
                pair_ids=list(pairs), pair_x=np.array(list(pairs.values()),float).reshape(-1,len(PAIR_FEATURE_NAMES)),
                areas={a:single[a]['footprint_pixels'] for a in atoms})


def select_partition(atoms, groups, utilities):
    """Exact weighted set packing by bit-mask DP; one decision, no queue output.

    The reject action preserves the observation and has utility zero. Runtime
    exponential state cost depends on atom count, not Bell-number partitions.
    The current cohort has at most 17 atoms. No connectivity requirement.
    """
    atoms=sorted(atoms)
    if len(set(atoms))!=len(atoms): raise ValueError('Duplicate atoms')
    if len(groups)!=len(utilities) or not np.isfinite(utilities).all(): raise ValueError('Aligned finite group utilities required')
    index={a:i for i,a in enumerate(atoms)};byatom=[[] for _ in atoms]
    entries=[];seen=set()
    for group,value in zip(groups,utilities):
        group=tuple(sorted(group))
        if not group or len(set(group))!=len(group) or not set(group)<=set(atoms): raise ValueError('Invalid candidate members')
        if group in seen: raise ValueError('Duplicate candidate group')
        seen.add(group)
        bits=sum(1<<index[a] for a in group);entries.append((group,bits,float(value)))
        if value>0:
            for a in group: byatom[index[a]].append(len(entries)-1)
    @lru_cache(None)
    def solve(remaining):
        if not remaining:return (0.,())
        first=(remaining&-remaining).bit_length()-1
        best,chosen=solve(remaining & ~(1<<first))
        for j in byatom[first]:
            _,bits,value=entries[j]
            if bits&remaining!=bits: continue
            score,tail=solve(remaining^bits);score+=value
            if score>best+1e-12: best,chosen=score,(j,)+tail
        return best,chosen
    objective,chosen=solve((1<<len(atoms))-1)
    partition=sorted([list(entries[j][0]) for j in chosen]);used={a for g in partition for a in g}
    return dict(recommended_partition=partition,sidelined_atoms=sorted(set(atoms)-used),
        objective=float(objective),observations_deleted=False,gap_pixels_added=0,
        candidate_count=len(groups),solver='exact_bitmask_set_packing',dp_states=solve.cache_info().currsize,
        physical_source_confirmed=False,ABC_executed=False)


def partition_utilities(groups, whole_scores, atom_scores, pair_scores, configuration):
    route=configuration['route'];out=[]
    for group,q in zip(groups,whole_scores):
        n=len(group);whole=n*(q-configuration['group_cut'])
        unary=sum(atom_scores[a]-configuration['atom_cut'] for a in group)
        links=sum(pair_scores[tuple(sorted((a,b)))]-configuration['pair_cut'] for a,b in combinations(group,2))
        if route=='whole': value=whole
        elif route=='pair': value=unary+links
        elif route=='joint':value=whole+unary+links/max(1,n-1)
        else: raise ValueError('Unknown partition route')
        out.append(float(value))
    return out


def predict_scores(features, models, rounds=None):
    whole=predict_priority(models['whole'],features['group_x'],feature_names=GROUP_FEATURE_NAMES,rounds=rounds)
    atom=predict_priority(models['atom'],features['atom_x'],feature_names=CANDIDATE_FEATURE_NAMES,rounds=rounds)
    pair=(predict_priority(models['pair'],features['pair_x'],feature_names=PAIR_FEATURE_NAMES,rounds=rounds)
          if len(features['pair_ids']) else [])
    return dict(whole=whole,atom=dict(zip(features['atoms'],atom)),pair=dict(zip(features['pair_ids'],pair)))


def predict_partition(measurement, pair_geometry, models, configuration):
    features=build_features(measurement,pair_geometry)
    scores=predict_scores(features,models,configuration.get('rounds'))
    utilities=partition_utilities(features['members'],scores['whole'],scores['atom'],scores['pair'],configuration)
    result=select_partition(features['atoms'],features['members'],utilities)
    result.update(configuration=configuration,version=VERSION,
                  utility_semantics='Learned operational partition preference, not calibrated physical probability')
    return result


def evaluate_partition(partition, reference, areas):
    assigned,unwanted,split=_labels(reference); known=set(assigned)|unwanted
    desired={tuple(sorted(g['atoms'])) for g in reference['fragments']['image_groups']}
    # Unscorable needs-split atoms do not become unwanted negatives.
    normalized=[tuple(sorted(set(g)&known)) for g in partition]
    normalized=[g for g in normalized if g]
    flattened=[a for g in normalized for a in g]
    if len(flattened)!=len(set(flattened)):raise ValueError('Partition repeats an atom')
    actual=set(normalized);pred={a:i for i,g in enumerate(normalized) for a in g};used=set(pred)
    wrong=miss=0;wrong_weight=miss_weight=0.
    for a,b in combinations(sorted(known),2):
        target=pair_target(a,b,reference)
        if target is None:continue
        together=a in pred and b in pred and pred[a]==pred[b]
        weight=float(np.sqrt(areas[a]*areas[b]))
        if target==1 and not together: miss+=1;miss_weight+=weight
        if target==0 and together: wrong+=1;wrong_weight+=weight
    correct_pixels=0.;total_pixels=sum(areas[a] for a in known)
    predicted_group={a:set(g) for g in normalized for a in g}
    for a in known:
        if a in unwanted:
            correct_pixels+=areas[a]*int(a not in used)
        elif a in used:
            truth={b for b in assigned if assigned[b]==assigned[a]};p=predicted_group[a]
            # Area-weighted B-cubed membership overlap, not brightness accuracy.
            overlap=sum(areas[b] for b in truth&p)
            correct_pixels+=areas[a]*(2*overlap/(sum(areas[b] for b in truth)+sum(areas[b] for b in p)))
    multi={g for g in desired if len(g)>1};actual_multi={g for g in actual if len(g)>1}
    return dict(reference_groups=len(desired),reference_multi_groups=len(multi),predicted_groups=len(actual),
        predicted_multi_groups=len(actual_multi),exact_groups=len(desired&actual),exact_multi_groups=len(multi&actual),
        exact_case=desired==actual,wrong_merge_pairs=wrong,missed_merge_pairs=miss,
        wrong_merge_pixel_weight=wrong_weight,missed_merge_pixel_weight=miss_weight,
        wrongly_sidelined_atoms=sorted(set(assigned)-used),unrelated_recommended_atoms=sorted(unwanted&used),
        membership_pixel_credit=correct_pixels,scored_pixels=total_pixels,
        reference_incomplete_split_atoms=sorted(split))


def aggregate_metrics(rows):
    sums={key:sum(r[key] for r in rows) for key in (
        'reference_groups','reference_multi_groups','predicted_groups','predicted_multi_groups',
        'exact_groups','exact_multi_groups','wrong_merge_pairs','missed_merge_pairs',
        'wrong_merge_pixel_weight','missed_merge_pixel_weight','membership_pixel_credit','scored_pixels')}
    sums.update(cases=len(rows),exact_cases=sum(r['exact_case'] for r in rows),
        wrongly_sidelined_atoms=sum(len(r['wrongly_sidelined_atoms']) for r in rows),
        unrelated_recommended_atoms=sum(len(r['unrelated_recommended_atoms']) for r in rows))
    sums['group_f1']=2*sums['exact_groups']/max(1,sums['reference_groups']+sums['predicted_groups'])
    sums['multi_group_f1']=2*sums['exact_multi_groups']/max(1,sums['reference_multi_groups']+sums['predicted_multi_groups'])
    sums['pixel_membership_score']=sums['membership_pixel_credit']/max(1,sums['scored_pixels'])
    return sums


def choose_configuration(inner_predictions, *, round_options=(64,128), routes=('whole','pair','joint')):
    """Select only using object-separated INNER predictions and their references.

    Numerical cut candidates are measured inner-score quantiles. These are
    operational decoder settings, never universal geometry/colour/ABC thresholds.
    """
    from .grouping_learning import best_cut
    records=[]
    for rounds in round_options:
        selected=[r for r in inner_predictions if r['rounds']==rounds]
        if not selected:continue
        group_values=np.concatenate([r['scores']['whole'] for r in selected])
        group_cuts=np.unique(np.quantile(group_values,np.linspace(.05,.95,13)))
        atom_y=[];atom_s=[];pair_y=[];pair_s=[]
        for r in selected:
            for a,s in r['scores']['atom'].items():
                y=atom_target(a,r['reference'])
                if y is not None:atom_y.append(y);atom_s.append(s)
            for (a,b),s in r['scores']['pair'].items():
                y=pair_target(a,b,r['reference'])
                if y is not None:pair_y.append(y);pair_s.append(s)
        atom_cut=best_cut(atom_y,atom_s)
        base_pair_cut=best_cut(pair_y,pair_s) if pair_y else .5
        pair_cuts=np.unique(np.r_[base_pair_cut,np.quantile(pair_s,[.25,.5,.75])]) if pair_s else [base_pair_cut]
        for route in routes:
            for gc in group_cuts if route!='pair' else [float(np.median(group_values))]:
                for pc in pair_cuts if route!='whole' else [base_pair_cut]:
                    config=dict(route=route,rounds=rounds,group_cut=float(gc),pair_cut=float(pc),atom_cut=float(atom_cut))
                    metrics=[]
                    for r in selected:
                        f=r['features'];s=r['scores']
                        u=partition_utilities(f['members'],s['whole'],s['atom'],s['pair'],config)
                        result=select_partition(f['atoms'],f['members'],u)
                        metrics.append(evaluate_partition(result['recommended_partition'],r['reference'],f['areas']))
                    summary=aggregate_metrics(metrics)
                    records.append(dict(configuration=config,metrics=summary))
    if not records:raise ValueError('Inner held-out predictions required')
    def quality(row):
        s=row['metrics'];return (s['group_f1'],s['multi_group_f1'],s['exact_cases'],s['pixel_membership_score'])
    byroute={route:max([r for r in records if r['configuration']['route']==route],key=quality) for route in routes}
    best=max(records,key=quality)
    return dict(selected=best,by_route=byroute,trials=records,selection_criterion='Exact group F1, then multi-group F1, exact cases, area-weighted membership')
