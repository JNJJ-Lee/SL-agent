"""Separate candidate-strength and A/B-specificity calibration questions."""
import math
import numpy as np
from . import monotone_scientific_evidence as base
from .joint_scientific_grading import grade_metrics

VERSION='two_axis_scientific_evidence_v1'


def predict_two_axis(row,profile):
    strength=base.score_evidence(row,profile['candidate_evidence']);strong=base.score_evidence(row,profile['strong_evidence']);cuts=profile['cuts']
    decision=decide(row,strength['score'],strong['score'],cuts)
    return dict(**decision,score=strong['score'],candidate_score=strength['score'],contributions=strong['contributions'],candidate_contributions=strength['contributions'],
        A_cut=cuts['A_cut'],C_cut=cuts['C_cut'],known_limits=row.get('known_limits',[]))


def decide(row,candidate,strong,cuts):
    if not row['available']:return dict(grade=None,reason='no_measured_candidate')
    if cuts['C_cut'] is not None and candidate<cuts['C_cut']:return dict(grade='C',reason='weak_or_origin_ambiguous_measured_candidate')
    if cuts['A_cut'] is not None and row['strong_eligible'] and strong>=cuts['A_cut']:return dict(grade='A',reason='strong_route_and_calibrated_joint_evidence')
    return dict(grade='B',reason='candidate_retained_with_remaining_scientific_ambiguity')


def fit_cuts(rows,candidates,strongs,labels,ids):
    ids=list(ids);c=np.array([candidates[i] for i in ids]);s=np.array([strongs[i] for i in ids]);y=np.array([labels[i] for i in ids]);available=np.array([rows[i]['available'] for i in ids]);eligible=np.array([rows[i]['strong_eligible'] for i in ids]);n=len(ids)
    classes=[g for g in ('A','B','C') if np.any(y==g)];counts={g:int(np.sum(y==g)) for g in classes};base_acc=max(counts.values())/n;base_macro=1/len(classes)
    av=sorted(set(s[available&np.isfinite(s)]))+[None];cv=sorted(set(c[available&np.isfinite(c)]))+[None] if 'C' in classes else [None];best=None;best_key=None
    potential=np.stack([available&eligible&(s>=ac) if ac is not None else np.zeros(n,bool) for ac in av])
    for cc in cv:
        cmask=available&(c<cc) if cc is not None else np.zeros(n,bool);amask=potential&~cmask[None,:];bmask=available[None,:]&~cmask[None,:]&~amask
        ah=np.sum(amask&(y=='A'),axis=1);bh=np.sum(bmask&(y=='B'),axis=1);ch=int(np.sum(cmask&(y=='C')))
        acc=(ah+bh+ch)/n;macro=np.zeros(len(av))
        for g in classes:macro+=(ah if g=='A' else bh if g=='B' else ch)/counts[g]/len(classes)
        gains=np.minimum(acc-base_acc,macro-base_macro)
        for j,ac in enumerate(av):
            key=(float(gains[j]),float(acc[j]),float(macro[j]),ac is not None,ac if ac is not None else -math.inf,cc is None,-cc if cc is not None else math.inf)
            if best_key is None or key>best_key:best_key=key;best=dict(A_cut=ac,C_cut=cc,has_C_reference='C' in classes)
    best['training_metrics']=grade_metrics([labels[i] for i in ids],[decide(rows[i],candidates[i],strongs[i],best)['grade'] for i in ids])
    best['cut_training_references']={key:[rows[i]['sample_id'] for i in ids if value is not None and scores[i]==value] for key,value,scores in [('A_cut',best['A_cut'],strongs),('C_cut',best['C_cut'],candidates)]}
    return best


def fit_two_axis(rows,labels,ids,regularization=0.,balanced=False):
    ids=list(ids)
    # C is candidate credibility, not merely a lower value on the A/B visual
    # clarity axis: ordinary-origin competition may be strong in bright rings.
    weak_fields={k for k in rows[ids[0]]['values'] if k.startswith('context.') or k.startswith('multiple.') or k.endswith(('.conditional_snr','.native_snr','.origin_sigma','.lens_ring_gain','.lens_line_gain','.foreground_sensitivity'))}
    candidate=base.fit_evidence(rows,labels,ids,regularization,balanced,fields=weak_fields,target_by_grade=dict(A=1,B=1,C=0))
    ab=[i for i in ids if labels[i] in ('A','B')]
    if not ab:raise ValueError('A/B training reference needed')
    strong=base.fit_evidence(rows,labels,ab,regularization,balanced,target_by_grade=dict(A=1,B=0,C=0))
    cs={i:base.score_evidence(rows[i],candidate)['score'] for i in ids};ss={i:base.score_evidence(rows[i],strong)['score'] for i in ids}
    return dict(kind='two_axis',version=VERSION,candidate_evidence=candidate,strong_evidence=strong,cuts=fit_cuts(rows,cs,ss,labels,ids),training_ids=[rows[i]['sample_id'] for i in ids])
