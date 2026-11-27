"""Transparent min/OR evidence rules and empirical ordinal boundaries.

No image classifier, target-bearing inference payload or learned hidden weights.
"""
import math
import bisect
import hashlib
import numpy as np

MODES=('predictive_single','predictive_multiple','predictive_continuity','predictive_source_controlled','predictive_noise_budget')
SINGLE_FIELDS=('native','conditional','predictive','arc_line','arc_ring','arc_foreground','extension','ring_line','axis','tangent',
    'old_length','old_coverage','old_elongation','old_tangent','old_bend','stability')
GROUP_FIELDS=('native','conditional','predictive','geometry','colour','stability')


def stratified_group_partition(private,labels,reserved_ids,n_folds=3):
    """Calibration split only: balance grades and visual versions, keep groups."""
    from .data_derived_rule_calibration import exposure_partition
    base=exposure_partition(private,reserved_ids,n_folds);groups={}
    for row,label in zip(private,labels):
        if row['sample_id'] in base['stress_ids'] or label not in ('A','B','C'):continue
        groups.setdefault(base['group_by_id'][row['sample_id']],[]).append((row,label))
    buckets={}
    for gid,members in groups.items():
        signature=tuple(sorted(set((r['cohort'],label) for r,label in members)))
        buckets.setdefault(signature,[]).append((gid,members))
    stratum_counts={};class_counts={g:[0]*n_folds for g in ('A','B','C')};totals=[0]*n_folds;fold_by_id={}
    for signature,items in sorted(buckets.items(),key=lambda item:(len(item[1]),item[0])):
        for key in signature:stratum_counts.setdefault(key,[0]*n_folds)
        for gid,members in sorted(items,key=lambda x:hashlib.sha256(('balanced-joint-v1:'+x[0]).encode()).hexdigest()):
            def imbalance(fold):
                return (sum(stratum_counts[(r['cohort'],label)][fold] for r,label in members),
                    sum(class_counts[label][fold] for _,label in members),totals[fold],fold)
            fold=min(range(n_folds),key=imbalance)
            for row,label in members:
                fold_by_id[row['sample_id']]=fold;stratum_counts[(row['cohort'],label)][fold]+=1;class_counts[label][fold]+=1;totals[fold]+=1
    return {**base,'fold_by_id':fold_by_id,'method':'grade-and-cohort stratified non-splittable exposure/object groups; labels balance splits, never evidence or inference',
        'class_counts_by_fold':class_counts,'cases_by_fold':totals}


def _valid(v):return v is not None and math.isfinite(v)


def _ecdf(rows,fields):
    result={}
    for field in fields:
        values=[];weights=[]
        for hypotheses in rows:
            finite=[h[field] for h in hypotheses if _valid(h.get(field))]
            if finite:values.extend(finite);weights.extend([1/len(finite)]*len(finite))
        if not values:result[field]=dict(values=[],cdf=[]);continue
        order=np.argsort(values,kind='stable');v=np.array(values)[order];w=np.array(weights)[order]
        unique,starts=np.unique(v,return_index=True);summed=np.add.reduceat(w,starts);cdf=np.cumsum(summed)/sum(summed)
        result[field]=dict(values=unique.tolist(),cdf=cdf.tolist())
    return result


def _enrich(row):
    old=row['old_shape'];return {**row,'old_length':old['longest_run_length_psf'],'old_coverage':old['run_coverage_deg'],
        'old_elongation':old['ridge_elongation'],'old_tangent':-old['tangent_median_deg'] if _valid(old['tangent_median_deg']) else None,'old_bend':old['bend_rms_psf']}


def fit_rank_reference(facts,training_indices,mode):
    if mode not in MODES:raise ValueError('Declared rule family required')
    single=[];groups=[]
    for i in training_indices:
        s=[_enrich(x) for x in facts[i]['single'] if mode in ('predictive_continuity','predictive_source_controlled','predictive_noise_budget') or x['origin']=='frozen_region']
        single.append(s);groups.append(facts[i]['groups'])
    return dict(mode=mode,single=_ecdf(single,SINGLE_FIELDS),groups=_ecdf(groups,GROUP_FIELDS),
        training_sample_ids=[facts[i]['sample_id'] for i in training_indices],
        meaning='Training-only equal-case empirical ranks, not physical probabilities. AND=min, alternative OR=max; no grade weights.')


def _rank(ref,key,value):
    if not _valid(value) or not ref[key]['values']:return None
    index=bisect.bisect_right(ref[key]['values'],value)-1
    return 0. if index<0 else float(ref[key]['cdf'][index])


def _and(values):return min(values) if values and all(v is not None for v in values) else None


def _or(values):
    finite=[v for v in values if v is not None];return max(finite) if finite else None


def _quality(row,ranks):
    local=_and([ranks.get('native'),ranks.get('predictive')])
    photo=ranks.get('conditional') if _valid(row.get('conditional')) and row['conditional']>0 else None
    return _or([local,photo])


def _controlled_quality(row,ranks):
    local=_and([ranks.get('native'),ranks.get('predictive')])
    if _valid(row.get('conditional')):
        if row['conditional']<=0:return None
        return _and([ranks.get('conditional'),local]) if local is not None else ranks.get('conditional')
    return _and([local,ranks.get('stability')])


def score_scene(facts,reference):
    mode=reference['mode'];strong=[];basic=[];records=[]
    for row in facts['single']:
        if row['origin']!='frozen_region' and mode not in ('predictive_continuity','predictive_source_controlled','predictive_noise_budget'):continue
        row=_enrich(row);r={key:_rank(reference['single'],key,row.get(key)) for key in SINGLE_FIELDS}
        quality=_quality(row,r);sid=row['id'];s=b=None;reasons=[]
        if mode=='predictive_noise_budget':
            local=min(row['native'],row['predictive_sigma']) if _valid(row.get('native')) and _valid(row.get('predictive_sigma')) and row['native']>0 and row['predictive_sigma']>0 else None
            if local is not None and _valid(row.get('stability')):local=1/math.sqrt(1/(local*local)+row['stability']**2)
            if _valid(row.get('conditional')):
                quality=min(local,row['conditional']) if local is not None and row['conditional']>0 else row['conditional'] if row['conditional']>0 else None
            else:quality=local
            if quality is not None:
                if row['curved'] and _valid(row.get('origin_sigma')) and row['origin_sigma']>0:
                    s=min(quality,row['origin_sigma']);reasons.append('source_noise_and_spatial_sensitivity_limit_predictive_lens_origin_information')
                if (_valid(row['extension']) and row['extension']>0) or (_valid(row['ring_line']) and row['ring_line']>0) or s is not None:
                    b=quality
            if s is not None:strong.append((s,sid))
            if b is not None:basic.append((b,sid))
            records.append(dict(id=sid,kind='observed_structure',members=row['members'],strong=s,basic=b,quality=quality,reasons=reasons,physical_identity='hypothesis'))
            continue
        source=(_valid(row['basic_source']) and row['basic_source']>0) or (_valid(row['conditional']) and row['conditional']>0)
        if source and quality is not None:
            if mode=='measured_shape_source':
                if _valid(row['old_shape']['curve_line_gain']) and row['old_shape']['curve_line_gain']>0:
                    s=_and([quality,*[r[f] for f in ('old_length','old_coverage','old_elongation','old_tangent','old_bend')]])
                    b=s
            else:
                if row['curved']:
                    strong_quality=_controlled_quality(row,r) if mode=='predictive_source_controlled' else quality
                    s=_and([strong_quality,r['arc_line'],r['arc_ring'],r['arc_foreground']]);reasons.append('same_pixel_curved_prediction_beats_declared_straight_ring_foreground_models')
                extended=_and([quality,r['extension'],r['axis']]) if _valid(row['extension']) and row['extension']>0 else None
                ring=_and([quality,r['ring_line'],r['predictive']]) if _valid(row['ring_line']) and row['ring_line']>0 else None
                b=_or([s,extended,ring])
                if extended is not None:reasons.append('resolved_elongated_source_evidence_with_origin_ambiguity')
                if ring is not None:reasons.append('ring_like_source_evidence_with_intrinsic_ring_competition')
        if s is not None:strong.append((s,sid))
        if b is not None:basic.append((b,sid))
        records.append(dict(id=sid,kind='observed_structure',members=row['members'],strong=s,basic=b,quality=quality,reasons=reasons,
            physical_identity='hypothesis'))
    if mode in ('predictive_multiple','predictive_continuity','predictive_source_controlled','predictive_noise_budget'):
        for row in facts['groups']:
            r={key:_rank(reference['groups'],key,row.get(key)) for key in GROUP_FIELDS};q=_quality(row,r)
            b=_and([q,r['geometry']]);strong_q=_controlled_quality(row,r) if mode=='predictive_source_controlled' else q
            s=_and([strong_q,r['geometry'],r['colour']]) if row['strong_capable'] else None
            if mode=='predictive_noise_budget':
                local=min(row['native'],row['predictive_sigma']) if _valid(row.get('predictive_sigma')) and row['predictive_sigma']>0 else None
                if _valid(row.get('conditional')):q=min(local,row['conditional']) if local is not None and row['conditional']>0 else row['conditional'] if row['conditional']>0 else None
                else:q=local
                # Dimensionless mismatch inflates the nominal information
                # budget; these proxies are not calibrated probabilities.
                b=q/math.sqrt(max(1.,row['geometry']**2)) if q is not None else None
                s=b/math.sqrt(max(1.,-row['colour'])) if b is not None and row['strong_capable'] and _valid(row.get('colour')) else None
            if s is not None:strong.append((s,row['id']))
            if b is not None:basic.append((b,row['id']))
            records.append(dict(id=row['id'],kind=row['kind'],members=row['members'],strong=s,basic=b,quality=q,
                reasons=['restricted_lens_equation_geometry','conditional_SED_correspondence_hypothesis' if row['strong_capable'] else 'source_relationship_remains_unknown'],
                physical_identity='hypothesis'))
    top_s=max(strong,default=(None,None),key=lambda x:(-1 if x[0] is None else x[0],str(x[1])))
    top_b=max(basic,default=(None,None),key=lambda x:(-1 if x[0] is None else x[0],str(x[1])))
    return dict(strong=top_s[0],strong_id=top_s[1],basic=top_b[0],basic_id=top_b[1],available=bool(basic),
        observation_count=facts['observation_count'],T_observations=facts['T_observations'],hypothesis_evidence=records,
        limitations=['Ranks describe evidence relative to training cases, not physical probabilities.',
            'Restricted ordinary models and mass families do not exhaust all explanations; source/image identities remain proposed.'])


def predict_grade(score,profile):
    if not score.get('available') or score.get('basic') is None:return dict(grade=None,hypothesis_id=None,reason='no_measured_coherent_evidence_path')
    if profile['strong_cut'] is not None and score.get('strong') is not None and score['strong']>=profile['strong_cut']:
        return dict(grade='A',hypothesis_id=score['strong_id'],reason='calibrated_strong_route_with_measured_source_and_comparison_evidence')
    if profile['basic_cut'] is not None and score['basic']>=profile['basic_cut']:
        return dict(grade='B',hypothesis_id=score['basic_id'],reason='coherent_candidate_evidence_but_strong_route_or_strength_insufficient')
    if not profile.get('has_C_reference',True):return dict(grade=None,hypothesis_id=score['basic_id'],reason='weak_evidence_boundary_has_no_C_training_reference')
    return dict(grade='C',hypothesis_id=score['basic_id'],reason='measured_candidate_path_only_weak_under_calibrated_evidence_boundaries')


def grade_metrics(labels,predicted):
    matrix={g:{p:sum(y==g and r==p for y,r in zip(labels,predicted)) for p in ('A','B','C',None)} for g in ('A','B','C')}
    count=sum(y in matrix for y in labels);correct=sum(matrix[g][g] for g in matrix)
    recall={g:matrix[g][g]/sum(matrix[g].values()) if sum(matrix[g].values()) else None for g in matrix}
    macro=float(np.mean([v for v in recall.values() if v is not None])) if any(v is not None for v in recall.values()) else None
    return dict(cases=count,correct=correct,accuracy=correct/count if count else None,macro_recall=macro,recall_by_grade=recall,
        confusion={g:{'unknown' if k is None else k:v for k,v in row.items()} for g,row in matrix.items()},unknown=sum(matrix[g][None] for g in matrix))


def fit_grade_boundaries(scores,labels):
    if len(scores)!=len(labels) or any(g not in ('A','B','C') for g in labels):raise ValueError('Aligned training grade labels required')
    a=sorted({s['strong'] for s in scores if s.get('strong') is not None})+[None]
    b=sorted({s['basic'] for s in scores if s.get('basic') is not None})+[None]
    counts={g:labels.count(g) for g in ('A','B','C')};present=[g for g,n in counts.items() if n]
    majority=max(present,key=lambda g:(counts[g],g));base_accuracy=counts[majority]/len(labels);base_macro=1/len(present)
    best=None;best_key=None
    # Cuts are observed training scores or an explicitly disabled route.
    for ac in a:
        for bc in b:
            profile=dict(strong_cut=ac,basic_cut=bc,has_C_reference=counts['C']>0)
            predictions=[predict_grade(s,profile)['grade'] for s in scores];m=grade_metrics(labels,predictions)
            # Improve both overall and per-grade performance over the empirical
            # training-majority baseline; no invented numeric accuracy target.
            key=(min(m['accuracy']-base_accuracy,m['macro_recall']-base_macro),m['accuracy'],m['macro_recall'],-m['unknown'],
                ac is not None,ac if ac is not None else -1.,bc is not None,bc if bc is not None else -1.)
            if best_key is None or key>best_key:best_key=key;best={**profile,'training_metrics':m}
    best['training_majority']=majority;best['candidate_cut_pairs']=len(a)*len(b)
    best['selection']='Maximise smaller gain in overall agreement and macro recall over training-majority; then accuracy/macro/coverage. Cuts are observed training evidence scores.'
    return best
