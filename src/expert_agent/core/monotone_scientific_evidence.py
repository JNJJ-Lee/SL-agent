"""Auditable nonnegative evidence contributions with data-calibrated ABC cuts.

This is empirical expert-grade calibration, not a physical probability model.
No manually selected science weights, class cuts or image/identity features.
"""
import bisect
import math
import numpy as np
from scipy.optimize import nnls
from .measurement_cache import _no_grades
from .joint_scientific_grading import grade_metrics

VERSION='monotone_scientific_evidence_v2_ridge_context'


def direction(key):
    if key.endswith('radius_psf'):return 0 # radius alone is not lens confidence
    return -1 if key.endswith(('tangent_deg','foreground_sensitivity','scatter_psf','sed_mismatch')) else 1


def chromatic_contrast(photo,uid):
    """Foreground-colour cancellation, with conservative unknown band covariance.

    These are sensitivity-normalized differences, not calibrated Gaussian SNR.
    A different SED supports distinct light, never lensing or common source.
    """
    if uid not in photo.get('region_ids',[]):return dict(blue_contrast=None,distinct_contrast=None,comparisons=[])
    i=photo['region_ids'].index(uid);vis=photo['bands'].get('VIS',{});out=[]
    def valid(b):
        try:return b.get('status')=='measured' and all(v is not None and math.isfinite(v) for v in (b['source_flux'][i],b['template_amplitude'],b['nominal_covariance'][i][i],b['spatial_split_shift'][i])) and b['template_amplitude']>0 and b['nominal_covariance'][i][i]>0
        except (KeyError,IndexError,TypeError):return False
    if valid(vis):
        for name,band in sorted(photo['bands'].items()):
            if name=='VIS' or not valid(band):continue
            ratio=vis['template_amplitude']/band['template_amplitude']
            difference=vis['source_flux'][i]-ratio*band['source_flux'][i]
            noise_bound=math.sqrt(vis['nominal_covariance'][i][i])+abs(ratio)*math.sqrt(band['nominal_covariance'][i][i])
            sensitivity=abs(vis['spatial_split_shift'][i]-ratio*band['spatial_split_shift'][i])
            out.append(dict(band=name,difference=difference,nominal_noise_upper_bound=noise_bound,foreground_split_sensitivity=sensitivity,
                contrast=difference/(noise_bound+sensitivity)))
    return dict(blue_contrast=float(np.median([r['contrast'] for r in out])) if out else None,
        distinct_contrast=float(np.median([abs(r['contrast']) for r in out])) if out else None,comparisons=out,
        scope='Same aperture/common PSF; conditional foreground SED contrast, not source identity or lens confirmation. Band covariance unknown: worst-case noise bound plus split sensitivity.')


def transform(row,reference):
    values=[]
    for key in reference['features']:
        value=row['values'].get(key);ref=reference['by_cohort'].get(row['cohort'],{}).get(key,[])
        if value is None or not math.isfinite(value) or not ref:values.append(0.);continue
        index=bisect.bisect_right(ref,direction(key)*value)
        values.append(index/len(ref)-.5)
    return np.array(values)


def fit_evidence(rows,labels,indices,regularization=0.,balanced=False,fields=None,target_by_grade=None):
    ids=list(indices)
    if not ids:raise ValueError('Training cases required')
    for i in ids:_no_grades(rows[i])
    features=sorted(k for k in rows[ids[0]]['values'] if direction(k) and (fields is None or k in fields))
    reference=dict(features=features,by_cohort={},training_ids=[rows[i]['sample_id'] for i in ids])
    for cohort in sorted({rows[i]['cohort'] for i in ids}):
        reference['by_cohort'][cohort]={k:sorted(direction(k)*rows[i]['values'][k] for i in ids if rows[i]['cohort']==cohort and rows[i]['values'].get(k) is not None and math.isfinite(rows[i]['values'][k])) for k in features}
    mapping=target_by_grade if target_by_grade is not None else dict(C=0,B=1,A=2)
    x=np.stack([transform(rows[i],reference) for i in ids]);y=np.array([mapping[labels[i]] for i in ids],float)
    counts=np.bincount(y.astype(int),minlength=3);present=np.count_nonzero(counts);w=np.array([len(ids)/(present*counts[int(g)]) if balanced else 1. for g in y])
    xm=np.average(x,axis=0,weights=w);ym=float(np.average(y,weights=w));a=(x-xm)*np.sqrt(w[:,None]);b=(y-ym)*np.sqrt(w)
    penalty=float(regularization)
    if penalty<0:raise ValueError('Nonnegative regularization required')
    if penalty:
        a=np.vstack((a,np.eye(x.shape[1])*math.sqrt(penalty)));b=np.r_[b,np.zeros(x.shape[1])]
    coef=nnls(a,b,maxiter=max(3*len(features),1))[0]
    return dict(version=VERSION,reference=reference,coefficients=coef.tolist(),regularization=penalty,balanced=balanced,target_convention=mapping,
        training_ids=reference['training_ids'],meaning='Nonnegative contributions in declared scientific directions. Ordinal target C/B/A=0/1/2 is a calibration convention, not physical confidence. Missing measurements contribute zero; available evidence remains necessary.')


def score_evidence(row,profile):
    _no_grades(row);x=transform(row,profile['reference']);weights=np.array(profile['coefficients']);contributions=x*weights
    return dict(score=float(contributions.sum()),contributions=[dict(feature=k,value=row['values'].get(k),direction=direction(k),
        missing=row['values'].get(k) is None,weight=float(w),contribution=float(c),witness=row.get('witnesses',{}).get(k))
        for k,w,c in zip(profile['reference']['features'],weights,contributions) if w>0],
        availability=row['available'],strong_eligible=row['strong_eligible'])


def predict_ordinal(row,score,cuts):
    _no_grades(row)
    if not row['available']:return dict(grade=None,reason='no_measured_candidate')
    if cuts['A_cut'] is not None and row['strong_eligible'] and score>=cuts['A_cut']:return dict(grade='A',reason='calibrated_strong_scientific_evidence')
    if cuts['B_cut'] is not None and score>=cuts['B_cut']:return dict(grade='B',reason='candidate_evidence_with_remaining_origin_or_strength_ambiguity')
    if not cuts['has_C_reference']:return dict(grade=None,reason='no_weak_grade_training_reference')
    return dict(grade='C',reason='measured_candidate_with_weak_combined_evidence')


def fit_ordinal_cuts(rows,scores,labels,indices):
    ids=list(indices);s=np.array([scores[i] for i in ids]);y=np.array([labels[i] for i in ids]);eligible=np.array([rows[i]['strong_eligible'] for i in ids]);available=np.array([rows[i]['available'] for i in ids])
    classes=[g for g in ('A','B','C') if np.any(y==g)];counts={g:int(np.sum(y==g)) for g in classes};n=len(ids)
    base_acc=max(counts.values())/n;base_macro=1/len(classes);has_c='C' in classes;values=sorted(set(s[available]));best=None;best_key=None
    # Only observed training scores (or disabled routes) are candidates.
    for ac in values+[None]:
        a=available&eligible&(s>=ac) if ac is not None else np.zeros(n,bool)
        rest=available&~a;bs=[v for v in values if ac is None or v<=ac]+[None]
        bmask=np.stack([rest&(s>=bc) if bc is not None else np.zeros(n,bool) for bc in bs])
        cmask=rest[None,:]&~bmask if has_c else np.zeros_like(bmask)
        correct=np.sum(a&(y=='A'))+np.sum(bmask&(y=='B'),axis=1)+np.sum(cmask&(y=='C'),axis=1)
        macro=np.zeros(len(bs))
        for g in classes:
            hits=np.sum(a&(y=='A')) if g=='A' else np.sum(bmask&(y=='B'),axis=1) if g=='B' else np.sum(cmask&(y=='C'),axis=1)
            macro+=hits/counts[g]/len(classes)
        accuracy=correct/n;gain=np.minimum(accuracy-base_acc,macro-base_macro)
        for j,bc in enumerate(bs):
            key=(float(gain[j]),float(accuracy[j]),float(macro[j]),ac is not None,ac if ac is not None else -math.inf,bc is not None,bc if bc is not None else -math.inf)
            if best_key is None or key>best_key:
                best_key=key;best=dict(A_cut=ac,B_cut=bc,has_C_reference=has_c)
    predicted=[predict_ordinal(rows[i],scores[i],best)['grade'] for i in ids]
    best['training_metrics']=grade_metrics([labels[i] for i in ids],predicted)
    best['cut_training_references']={key:[rows[i]['sample_id'] for i in ids if cut is not None and scores[i]==cut] for key,cut in (('A_cut',best['A_cut']),('B_cut',best['B_cut']))}
    return best
