"""Data-calibrated monotone scientific paths, always within one hypothesis.

Object labels supervise the best proposed explanation, never every region.
This is a weak-supervision calibration device, not a physical source truth set.
"""
import bisect
import math
import numpy as np
from scipy.optimize import nnls
from .measurement_cache import _no_grades
from .two_axis_scientific_evidence import fit_cuts
from .joint_hypothesis_facts import colour_information

VERSION='coherent_monotone_hypothesis_v8_conditional_SED_conflict'
RAW=('native','conditional','predictive','length','elongation','tangent','axis','old_length','old_elongation','old_tangent','separation','line','ring','origin','colour','geometry','sed','sed_precision','foreground_size','foreground_concentration','relative_radius','bend','curve_gain','coverage','old_bend','old_curve_gain','old_coverage','surface_signal')
FEATURES=('measured_source','resolved_tangential_arc','separated_arc','ordinary_competition','chromatically_distinct_arc','consistent_multiple','local_vs_foreground','positive_origin_route','foreground_scale_context','foreground_concentration_context','relative_radius_context','surface_visibility','extended_arc_coverage')


def finite(v):return v is not None and math.isfinite(v)


def fit_reference(rows,ids,operator='min',quality_mode='local_or_photo'):
    cohorts={}
    for cohort in sorted({rows[i]['cohort'] for i in ids}):
        refs={}
        for field in RAW:
            values=[];weights=[]
            for i in ids:
                if rows[i]['cohort']!=cohort:continue
                _no_grades(rows[i]);data=[h['raw'].get(field) for h in rows[i]['hypotheses'] if finite(h['raw'].get(field))]
                if data:values.extend(data);weights.extend([1/len(data)]*len(data))
            if not values:refs[field]=dict(values=[],cdf=[]);continue
            order=np.argsort(values,kind='stable');v=np.array(values)[order];w=np.array(weights)[order];unique,start=np.unique(v,return_index=True);c=np.cumsum(np.add.reduceat(w,start));c=c/c[-1]
            refs[field]=dict(values=unique.tolist(),cdf=c.tolist())
        cohorts[cohort]=refs
    if operator not in ('min','product'):raise ValueError('Declared monotone conjunction required')
    if quality_mode not in ('local_or_photo','controlled'):raise ValueError('Declared source reliability family required')
    return dict(by_cohort=cohorts,operator=operator,quality_mode=quality_mode,training_ids=[rows[i]['sample_id'] for i in ids],normalization='Equal-case training-only empirical ranks; missing contributes no positive path evidence. Product/min are memberships, not independent physical probabilities.')


def encode(row,reference):
    _no_grades(row);refs=reference['by_cohort'].get(row['cohort'])
    if refs is None:return []
    output=[]
    for h in row['hypotheses']:
        raw=h['raw']
        if not any(finite(raw.get(k)) and raw[k]>0 for k in ('native','conditional')):continue
        def rank(k):
            value=raw.get(k);r=refs[k]
            if not finite(value) or not r['values']:return None
            at=bisect.bisect_right(r['values'],value)-1
            return r['cdf'][at] if at>=0 else 0.
        def conjunction(*v):
            if not all(x is not None for x in v):return 0.
            return float(np.prod(v)) if reference.get('operator')=='product' else min(v)
        def positive(k):return rank(k) if finite(raw.get(k)) and raw[k]>0 else 0.
        local=conjunction(positive('native'),positive('predictive'));photo=positive('conditional');quality=max(local,photo)
        # A length measured below one PSF is not resolved arc morphology. The
        # subsequent confidence boundaries are empirical, not set here.
        def arc_path(prefix):
            length,elongation,tangent=[prefix+k for k in ('length','elongation','tangent')]
            curved=all(finite(raw.get(prefix+k)) and raw[prefix+k]>0 for k in ('bend','curve_gain','coverage'))
            return conjunction(quality,rank(length),rank(elongation),rank(tangent),rank(prefix+'bend'),rank(prefix+'curve_gain')) if curved and finite(raw.get(length)) and raw[length]>=1 and finite(raw.get(elongation)) and raw[elongation]>1 and finite(raw.get(tangent)) and raw[tangent]>0 else 0.
        arc_new,arc_old=arc_path(''),arc_path('old_')
        # A long skeleton along a nearly circular footprint is not a globally
        # elongated single arc. Ring/physical-model and multiple-member paths
        # remain separate alternatives; source brightness cannot bypass them.
        axis_rank=rank('axis') if finite(raw.get('axis')) and raw['axis']>1 else 0.
        arc_new,arc_old=conjunction(arc_new,axis_rank),conjunction(arc_old,axis_rank)
        arc=max(arc_new,arc_old)
        # The signed ordinary-model comparison is measured counterevidence too.
        # Its rank orders model-relative credibility, not lens probability.
        origin=conjunction(quality,rank('line'),rank('ring'),rank('origin')) if all(finite(raw.get(k)) for k in ('line','ring','origin')) else 0.
        information=colour_information(raw.get('sed_precision'))
        multiple=conjunction(quality,rank('geometry'),rank('sed'),rank('sed_precision'),information) if h.get('kind')=='multiple' and h['strong_eligible'] and information else 0.
        features=dict(measured_source=quality,resolved_tangential_arc=arc,separated_arc=conjunction(quality,rank('separation')),
            ordinary_competition=origin,chromatically_distinct_arc=conjunction(arc,positive('colour')),
            consistent_multiple=multiple,local_vs_foreground=local,positive_origin_route=quality if all(finite(raw.get(k)) and raw[k]>0 for k in ('line','ring','origin')) or multiple>0 else 0.)
        positive_origin=origin if all(finite(raw.get(k)) and raw[k]>0 for k in ('line','ring','origin')) else 0.
        specificity=max(arc,positive_origin,multiple)
        # B is a plausible lens candidate, not merely an extra bright object.
        # A geometric arrangement may remain a candidate when colours cannot
        # establish the stronger shared-source interpretation.
        basic_multiple=conjunction(quality,rank('geometry')) if h.get('kind')=='multiple' and finite(raw.get('geometry')) else 0.
        basic_specificity=max(specificity,basic_multiple)
        features.update(foreground_scale_context=conjunction(basic_specificity,positive('foreground_size')),
            foreground_concentration_context=conjunction(basic_specificity,positive('foreground_concentration')),
            relative_radius_context=conjunction(basic_specificity,positive('relative_radius')),
            surface_visibility=conjunction(basic_specificity,positive('surface_signal')),
            extended_arc_coverage=max(conjunction(arc_new,positive('coverage')),conjunction(arc_old,positive('old_coverage'))))
        features={f:v*basic_specificity/quality if quality>0 else 0. for f,v in features.items()}
        strong_quality=min(quality,specificity)
        if reference.get('quality_mode')=='controlled':
            # Candidate visibility remains available. Only the strength of an
            # A proof is limited by the alternative measured foreground model.
            strong_quality=min(strong_quality,min(local,photo) if finite(raw.get('conditional')) else local)
        # Preserve each measured factor instead of flattening every feature to
        # the same weakest membership. The shared multiplier still requires
        # this SAME hypothesis's positive source and structural specificity.
        strong_features={f:v*strong_quality/basic_specificity if basic_specificity>0 else 0. for f,v in features.items()}
        source_measured=finite(raw.get('conditional')) or (finite(raw.get('native')) and finite(raw.get('predictive')))
        output.append(dict(id=h['id'],members=h['members'],strong_eligible=h['strong_eligible'],strong_specificity=strong_quality,path_measurable=source_measured,features=features,strong_features=strong_features,raw=raw,kind=h.get('kind','single'),physical_identity_confirmed=False))
    return output


def score_latent(encoded,model):
    choices=[h for h in encoded if _usable(h,model['strong_only'])]
    if not choices:return dict(score=None,hypothesis_id=None,members=[],contributions=[])
    field='strong_features' if model['strong_only'] else 'features'
    coeff=np.array(model['coefficients']);best=max(choices,key=lambda h:(float(np.array([h.get(field,h['features'])[f] for f in FEATURES])@coeff),h['id']))
    x=np.array([best.get(field,best['features'])[f] for f in FEATURES]);return dict(score=float(x@coeff),hypothesis_id=best['id'],members=best['members'],raw=best['raw'],
        contributions=[dict(path=f,value=float(v),weight=float(w),contribution=float(v*w)) for f,v,w in zip(FEATURES,x,coeff)],physical_identity_confirmed=False)


def fit_latent(rows,encoded,targets,ids,regularization=0.,strong=False,balanced=False):
    ids=list(ids);active=[i for i in ids if any(_usable(h,strong) for h in encoded[i])]
    if not active:return dict(coefficients=[0.]*len(FEATURES),strong_only=strong,training_ids=[rows[i]['sample_id'] for i in ids],active_training_ids=[],witnesses={},regularization=regularization)
    choices={i:[h for h in encoded[i] if _usable(h,strong)] for i in active}
    field='strong_features' if strong else 'features'
    x={i:np.array([[h.get(field,h['features'])[f] for f in FEATURES] for h in choices[i]]) for i in active};y=np.array([targets[i] for i in active],float)
    unique,counts=np.unique(y,return_counts=True);counts=dict(zip(unique,counts));w=np.array([len(active)/(len(unique)*counts[v]) if balanced else 1. for v in y]);best=None
    if len(unique)==1:
        # A constant target supplies no fitted evidence ordering. Use the
        # declared ordinary-origin credibility statistic, not fitted zeros or
        # an invented C boundary. Later cross-fitted labels calibrate the cut.
        coeff=[0.]*len(FEATURES);coeff[FEATURES.index('ordinary_competition')]=1.
        return dict(coefficients=coeff,strong_only=strong,training_ids=[rows[i]['sample_id'] for i in ids],active_training_ids=[rows[i]['sample_id'] for i in active],witnesses={},regularization=regularization,
            balanced=balanced,underidentified_target_contrast=True,method='Single training target: declared model-relative credibility identity statistic; no learned grade weights from a nonexistent contrast.')
    initial=[np.eye(len(FEATURES))[j] for j in range(len(FEATURES))]+[np.ones(len(FEATURES))]
    for seed in initial:
        coeff=seed.copy();seen=set();previous=math.inf
        while True:
            selection=tuple(int(np.argmax(x[i]@coeff)) for i in active)
            if selection in seen:break
            seen.add(selection);design=np.stack([x[i][j] for i,j in zip(active,selection)]);xm=np.average(design,axis=0,weights=w);ym=float(np.average(y,weights=w))
            a=(design-xm)*np.sqrt(w[:,None]);b=(y-ym)*np.sqrt(w)
            if regularization>0:a=np.vstack([a,np.eye(len(FEATURES))*math.sqrt(regularization)]);b=np.r_[b,np.zeros(len(FEATURES))]
            coeff=nnls(a,b,maxiter=3*len(FEATURES))[0];intercept=ym-float(xm@coeff)
            predictions=np.array([float(np.max(x[i]@coeff)) for i in active]);loss=float(np.sum(w*(predictions+intercept-y)**2)+regularization*(coeff@coeff))
            if best is None or (loss,tuple(coeff))<(best['training_objective'],tuple(best['coefficients'])):
                witnesses={rows[i]['sample_id']:choices[i][int(np.argmax(x[i]@coeff))]['id'] for i in active}
                best=dict(coefficients=coeff.tolist(),strong_only=strong,training_ids=[rows[i]['sample_id'] for i in ids],active_training_ids=[rows[i]['sample_id'] for i in active],
                    witnesses=witnesses,regularization=float(regularization),balanced=balanced,training_objective=loss,
                    method='Nonnegative best-hypothesis latent regression; every feature-basis and equal-path initialization, stop at repeated assignment or non-improving actual max-prediction objective; finite local search, not global optimum.')
            if math.isfinite(previous) and loss>=previous-np.finfo(float).eps*max(1.,abs(previous)):break
            previous=loss
    return best


def predict_case(row,candidate,strong,cuts):
    available=any(any(finite(h['raw'].get(k)) and h['raw'][k]>0 for k in ('native','conditional')) for h in row['hypotheses'])
    if not available or candidate is None:return dict(grade=None,reason='no_measured_coherent_hypothesis')
    if cuts['C_cut'] is not None and candidate<cuts['C_cut']:return dict(grade='C',reason='measured_candidate_with_weak_or_ambiguous_lens_evidence')
    if cuts['A_cut'] is not None and strong is not None and strong>=cuts['A_cut']:return dict(grade='A',reason='one_coherent_strong_hypothesis_meets_calibrated_boundary')
    return dict(grade='B',reason='coherent_candidate_but_strong_lens_interpretation_remains_ambiguous')


def fit_grade_cuts(rows,candidates,strongs,labels,ids):
    adapted=[dict(available=any(any(finite(h['raw'].get(k)) and h['raw'][k]>0 for k in ('native','conditional')) for h in r['hypotheses']),strong_eligible=any(h['strong_eligible'] for h in r['hypotheses']),sample_id=r['sample_id']) for r in rows]
    c={i:candidates[i] if finite(candidates[i]) else -math.inf for i in ids};s={i:strongs[i] if finite(strongs[i]) else -math.inf for i in ids}
    cuts=fit_cuts(adapted,c,s,labels,ids)
    # -inf denotes unavailable, never an empirical grade threshold.
    if cuts['A_cut']==-math.inf:cuts['A_cut']=None
    if cuts['C_cut']==-math.inf:cuts['C_cut']=None
    return cuts


def score_distribution(rows,encoded,model,ids):
    result={}
    for cohort in sorted({rows[i]['cohort'] for i in ids}):
        values=[score_latent(encoded[i],model)['score'] for i in ids if rows[i]['cohort']==cohort]
        result[cohort]=sorted(float(v) for v in values if finite(v))
    return result


def _usable(h,strong):
    return h.get('path_measurable',True) and (not strong or h['strong_eligible'] and h.get('strong_specificity',1.)>0)


def normalized_score(value,distribution):
    if not finite(value) or not distribution:return None
    if value<=0:return 0.
    return bisect.bisect_right(distribution,value)/len(distribution)


def scored_hypotheses(row,encoded,profile):
    cdist=profile['candidate_distribution'].get(row['cohort'],[]);sdist=profile['strong_distribution'].get(row['cohort'],[]);out=[]
    for h in encoded:
        if not h.get('path_measurable',True):continue
        candidate=score_latent([h],profile['candidate']);strong=score_latent([h],profile['strong'])
        c=normalized_score(candidate['score'],cdist);s=normalized_score(strong['score'],sdist)
        if h.get('kind')=='multiple' and s is not None:
            information=colour_information(h['raw'].get('sed_precision'));s=min(s,information) if information else None
        if c is None:continue
        out.append(dict(id=h['id'],members=h['members'],candidate=c,strong=s,raw_candidate=candidate['score'],raw_strong=strong['score'],
            candidate_evidence=candidate,strong_evidence=strong,physical_identity_confirmed=False))
    return out


def decide_scored(scored,cuts):
    if not scored:return dict(grade=None,reason='scientific_evidence_path_unmeasured',selected_hypothesis=None,selected_members=[])
    basic=max(scored,key=lambda h:(h['candidate'],h['id']));passing=[h for h in scored if (cuts['C_cut'] is None or h['candidate']>=cuts['C_cut']) and h['strong'] is not None]
    strong=max(passing,key=lambda h:(h['strong'],h['id'])) if passing else None
    if cuts['C_cut'] is not None and basic['candidate']<cuts['C_cut']:grade='C';chosen=basic;reason='measured_candidate_with_weak_or_ambiguous_lens_evidence'
    elif cuts['A_cut'] is not None and strong is not None and strong['strong']>=cuts['A_cut']:grade='A';chosen=strong;reason='same_hypothesis_clears_candidate_and_strong_boundaries'
    else:grade='B';chosen=basic;reason='coherent_candidate_but_strong_lens_interpretation_remains_ambiguous'
    return dict(grade=grade,reason=reason,selected_hypothesis=chosen['id'],selected_members=chosen['members'],selected_scores=chosen,
        candidate_max=basic['candidate'],admissible_strong_max=strong['strong'] if strong else None)


def fit_scored_cuts(rows,scored,labels,ids):
    from .joint_scientific_grading import grade_metrics
    ids=list(ids);y=np.array([labels[i] for i in ids]);available=np.array([bool(scored[i]) for i in ids]);cs=np.array([max((h['candidate'] for h in scored[i]),default=-math.inf) for i in ids]);n=len(ids)
    classes=[g for g in ('A','B','C') if np.any(y==g)];counts={g:int(np.sum(y==g)) for g in classes};ba=max(counts.values())/n;bm=1/len(classes);best=None;key_best=None
    candidates=sorted(set(cs[np.isfinite(cs)]))+[None] if 'C' in classes else [None]
    for cc in candidates:
        ss=np.array([max((h['strong'] for h in scored[i] if h['strong'] is not None and (cc is None or h['candidate']>=cc)),default=-math.inf) for i in ids])
        av=sorted(set(ss[np.isfinite(ss)]))+[None];c=available&(cs<cc) if cc is not None else np.zeros(n,bool)
        a=np.stack([available&~c&(ss>=ac) if ac is not None else np.zeros(n,bool) for ac in av]);b=available[None,:]&~c[None,:]&~a
        ah=np.sum(a&(y=='A'),axis=1);bh=np.sum(b&(y=='B'),axis=1);ch=int(np.sum(c&(y=='C')));acc=(ah+bh+ch)/n;macro=np.zeros(len(av))
        for g in classes:macro+=(ah if g=='A' else bh if g=='B' else ch)/counts[g]/len(classes)
        gain=np.minimum(acc-ba,macro-bm)
        for j,ac in enumerate(av):
            key=(float(gain[j]),float(acc[j]),float(macro[j]),ac is not None,ac if ac is not None else -math.inf,cc is None,-cc if cc is not None else math.inf)
            if key_best is None or key>key_best:key_best=key;best=dict(A_cut=ac,C_cut=cc,has_C_reference='C' in classes)
    best['training_metrics']=grade_metrics([labels[i] for i in ids],[decide_scored(scored[i],best)['grade'] for i in ids]);donors={}
    for name,field in [('A_cut','strong'),('C_cut','candidate')]:
        value=best[name];donors[name]=[dict(sample_id=rows[i]['sample_id'],hypothesis_id=h['id'],normalized_score=h[field],raw_score=h.get('raw_'+field)) for i in ids for h in scored[i] if value is not None and h.get(field)==value]
    best['cut_training_references']=donors;return best
