"""Transparent scientific route conditions with training-derived boundaries.

Fixed AND/OR rule families; only reference distributions and numeric boundaries
are calibrated. No learned ABC feature weights or image classifier. Scores are
empirical support coordinates, never physical lens probabilities.
"""
import bisect
import math
import numpy as np
from ..vision.candidate_science_features import aggregate_photometry,pair_colour_features

VERSION='unified_scientific_rule_policy_20261102_v1'
MODES=('morphology','raw_controlled','role_aware','scoped_reliability')
GROUP_SPECS={
 'signal_snr':(1,'nominal S/N',['R10','R34']),
 'conditional_vis_snr':(1,'conditional nominal S/N',['R10','R40']),
 'extent_psf':(1,'PSF FWHM',['R12','R56']),
 'positive_coverage_deg':(1,'deg',['R13','R15']),
 'tangency_deg':(-1,'deg',['R13']),
 'curve_gain':(1,'dimensionless',['R12']),
 'center_error_psf':(-1,'PSF FWHM',['R11','R15']),
 'thickness_fraction':(-1,'dimensionless',['R15']),
 'elongation':(1,'dimensionless',['R12']),
 'raw_profile_agreement':(1,'correlation',['R37','R40']),
 'split_fraction':(-1,'conditional control sensitivity',['R40']),
}
SYSTEM_SPECS={
 'minimum_member_snr':(1,'nominal S/N',['R10','R34']),
 'azimuth_span_deg':(1,'deg',['R16','R18','R19']),
 'counter_angle_deg':(1,'deg',['R16','R17']),
 'system_center_error_psf':(-1,'PSF FWHM',['R11','R19']),
 'colour_compatibility':(1,'negative nominal colour pull',['R28','R29','R30','R31','R32','R33']),
}


def _finite(v):return v is not None and isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,(bool,np.bool_)) and math.isfinite(v)
def _and(values):return float(min(values)) if values and all(_finite(v) for v in values) else None
def _or(values):
    values=[v for v in values if _finite(v)]
    return float(max(values)) if values else None


def _blind(value):
    if isinstance(value,dict):
        forbidden=set(value)&{'grade','expert_grade','label','reference','catalogue_grade','object_id','case_id'}
        if forbidden:raise ValueError('Answers/grade/identity forbidden in scientific facts')
        for v in value.values():_blind(v)
    elif isinstance(value,(list,tuple)):
        for v in value:_blind(v)


def build_case(groups,center_psf,atomic,proposals,origin_id):
    """Construct numeric facts without references or object identities."""
    mapping={tuple(sorted(g['atoms'])):g for g in groups};center=np.asarray(center_psf,float);hypotheses=[]
    for hi,proposal in enumerate(proposals):
        members=proposal['images'];selected=[mapping[tuple(sorted(g))] for g in members];singles=[]
        for g in selected:
            f=g['base_features'];extra=g['extra'];photo=aggregate_photometry(atomic,{'G':g['atoms']})
            vis=photo.get('bands',{}).get('VIS');conditional=split=None
            if vis:
                flux=vis['source_flux'][0];variance=vis['nominal_covariance'][0][0];shift=vis['spatial_split_shift'][0]
                if _finite(flux) and _finite(variance) and variance>0:
                    conditional=flux/math.sqrt(variance)
                    if _finite(shift):split=abs(shift)/math.sqrt(flux**2+variance)
            width=extra['positive_radial_width_psf'];radius=f[2]
            values=dict(signal_snr=f[8],conditional_vis_snr=conditional,extent_psf=f[7],
                        positive_coverage_deg=extra['positive_angle_deg'],tangency_deg=extra['tangent_median_deg'],
                        curve_gain=extra['circle_line_gain'],center_error_psf=extra['circle_center_error_psf'],
                        thickness_fraction=width/radius if _finite(width) and radius>0 else None,
                        elongation=f[7]/max(width,1.) if _finite(width) else None,
                        raw_profile_agreement=extra['raw_residual_profile_corr'],split_fraction=split)
            singles.append(dict(id=g['id'],members=g['atoms'],values=values,origin_id=origin_id,
                                width_is_intrinsic=False,physical_source_confirmed=False))
        xy=np.array([g['centroid_psf'] for g in selected]);offset=xy-center;r=np.linalg.norm(offset,axis=1)
        theta=np.sort(np.degrees(np.arctan2(offset[:,1],offset[:,0]))%360);gaps=np.diff(np.r_[theta,theta[0]+360])
        dominant=int(np.argmax([g['base_features'][7] for g in selected]));angles=[];pulls=[]
        for i in range(len(selected)):
            if i!=dominant and r[i]*r[dominant]>0:
                angles.append(float(np.degrees(np.arccos(np.clip(offset[i]@offset[dominant]/(r[i]*r[dominant]),-1.,1.)))))
            for j in range(i):
                if atomic.get('bands'):
                    colour=pair_colour_features(atomic,selected[i]['atoms'],selected[j]['atoms'])
                    if _finite(colour[3]):pulls.append(colour[3])
        center_error=None
        if len(xy)>=3:
            q=xy-xy.mean(axis=0);fit,_,rank,_=np.linalg.lstsq(np.column_stack([2*q,np.ones(len(q))]),np.sum(q*q,axis=1),rcond=None)
            if rank==3:center_error=float(np.linalg.norm(xy.mean(axis=0)+fit[:2]-center))
        values=dict(minimum_member_snr=min(g['base_features'][8] for g in selected),azimuth_span_deg=float(360-gaps.max()),
                    counter_angle_deg=max(angles) if angles else None,system_center_error_psf=center_error,
                    colour_compatibility=-max(pulls) if pulls else None)
        hypotheses.append(dict(id='H'+str(hi+1),groups=singles,values=values,
                               members=sorted({a for group in members for a in group}),
                               source_correspondence='not_established',ordinary_explanations='not_excluded_by_geometry'))
    result=dict(hypotheses=hypotheses,origin_id=origin_id)
    _blind(result);return result


def fit_reference(cases):
    for c in cases:_blind(c)
    result=dict(version=VERSION,group={},system={},case_count=len(cases),physical_probability=False)
    for kind,specs in [('group',GROUP_SPECS),('system',SYSTEM_SPECS)]:
        for field,(direction,unit,rules) in specs.items():
            values=[];weights=[]
            for case in cases:
                rows=case['hypotheses'] if kind=='system' else list({g['id']:g for h in case['hypotheses'] for g in h['groups']}.values())
                available=[r['values'].get(field) for r in rows if _finite(r['values'].get(field))]
                if available:values.extend(direction*v for v in available);weights.extend([1/len(available)]*len(available))
            if values:
                order=np.argsort(values);v=np.asarray(values)[order];w=np.asarray(weights)[order]
                unique,starts=np.unique(v,return_index=True);total=np.add.reduceat(w,starts);cdf=np.cumsum(total)/total.sum()
                result[kind][field]=dict(values=unique.tolist(),cdf=cdf.tolist(),direction=direction,unit=unit,rule_ids=rules)
            else:result[kind][field]=dict(values=[],cdf=[],direction=direction,unit=unit,rule_ids=rules)
    return result


def _rank(reference,kind,field,value):
    spec=reference[kind][field]
    if not _finite(value) or not spec['values']:return None
    i=bisect.bisect_right(spec['values'],spec['direction']*value)-1
    return 0. if i<0 else spec['cdf'][i]


def score_case(case,reference,mode):
    _blind(case)
    if mode not in MODES:raise ValueError('Declared scientific rule family required')
    records=[];strong=[];basic=[]
    for h in case['hypotheses']:
        group_scores=[]
        for g in h['groups']:
            r={k:_rank(reference,'group',k,g['values'].get(k)) for k in GROUP_SPECS}
            quality=r['signal_snr']
            if mode!='morphology':
                raw=_or([r['conditional_vis_snr'],r['raw_profile_agreement']])
                if mode=='scoped_reliability':raw=_or([_and([r['conditional_vis_snr'],r['split_fraction']]),r['raw_profile_agreement']])
                quality=_and([quality,raw])
            routes={
                'curved_arc':_and([quality,r['positive_coverage_deg'],r['tangency_deg'],r['curve_gain'],r['center_error_psf']]),
                'elongated_arc':_and([quality,r['extent_psf'],r['elongation'],r['tangency_deg']]),
                'segmented_ring':_and([quality,r['positive_coverage_deg'],r['center_error_psf'],r['thickness_fraction']]),
            }
            possible=_or([_and([quality,r['extent_psf'],r['tangency_deg']]),_and([quality,r['positive_coverage_deg'],r['center_error_psf']])])
            best=_or(list(routes.values()));group_scores.append(dict(id=g['id'],strong=best,basic=possible,quality=quality))
            for name,value in routes.items():records.append(dict(hypothesis_id=h['id'],group_id=g['id'],route=name,strong=value,basic=possible,primitive_ranks=r))
            strong.append(best);basic.append(possible)
        r={k:_rank(reference,'system',k,h['values'].get(k)) for k in SYSTEM_SPECS}
        if mode in ('role_aware','scoped_reliability') and len(h['groups'])>1:
            b=_and([_or([s['basic'] for s in group_scores]),r['counter_angle_deg'],r['minimum_member_snr']])
            value=_and([b,r['colour_compatibility']]);strong.append(value);basic.append(b)
            records.append(dict(hypothesis_id=h['id'],group_id=None,route='arc_counter',strong=value,basic=b,
                                source_assumption='conditional_single_source',primitive_ranks=r))
            if len(h['groups'])==2:
                value=_and([r['counter_angle_deg'],r['minimum_member_snr'],r['colour_compatibility'],_and([s['quality'] for s in group_scores])])
                strong.append(value);basic.append(value);records.append(dict(hypothesis_id=h['id'],group_id=None,route='compact_double_colour',strong=value,basic=_or([b,value]),primitive_ranks=r))
            if len(h['groups'])>=3:
                geometry=_and([r['minimum_member_snr'],r['azimuth_span_deg'],r['system_center_error_psf']])
                value=_and([geometry,_or([r['colour_compatibility'],_and([s['quality'] for s in group_scores])])])
                strong.append(value);basic.append(geometry)
                records.append(dict(hypothesis_id=h['id'],group_id=None,route='multiple_images',strong=value,basic=geometry,
                                    point_like_members_required=False,primitive_ranks=r))
    return dict(score=_or(strong),basic_score=_or(basic),routes=records,mode=mode,
                same_source_confirmed=False,ABC_status='not_executed',independent_vote_count=None)


def fit_joint_boundaries(strong,basic,labels):
    indices=[i for i,g in enumerate(labels) if g in ('A','B','C') and (_finite(strong[i]) or _finite(basic[i]))]
    if not indices:raise ValueError('No measured training evidence for calibration')
    a=np.array([strong[i] if _finite(strong[i]) else -np.inf for i in indices]);b=np.array([basic[i] if _finite(basic[i]) else -np.inf for i in indices]);y=np.array([{'C':0,'B':1,'A':2}[labels[i]] for i in indices])
    def cuts(values):
        v=np.unique(values[np.isfinite(values)])
        return np.r_[v[0],(v[:-1]+v[1:])/2,np.nextafter(v[-1],np.inf)] if len(v) else np.array([np.finfo(float).max])
    ca,cb=cuts(a),cuts(b);totals=np.bincount(y,minlength=3);present=totals>0;best=None
    for acut in ca:
        pred_a=a>=acut;remaining=~pred_a
        tp_a=int(np.sum(pred_a&(y==2)))
        pred_b=(b[:,None]>=cb[None,:])&remaining[:,None]
        tp_b=np.sum(pred_b&(y[:,None]==1),axis=0)
        tp_c=np.sum((~pred_b)&remaining[:,None]&(y[:,None]==0),axis=0)
        accuracy=(tp_a+tp_b+tp_c)/len(y)
        balanced=np.zeros(len(cb))
        for label,tp in [(0,tp_c),(1,tp_b),(2,np.full(len(cb),tp_a))]:
            if totals[label]:balanced+=tp/totals[label]
        balanced/=present.sum();objective=(accuracy+balanced)/2
        j=max(range(len(cb)),key=lambda j:(objective[j],accuracy[j],balanced[j],-j))
        key=(float(objective[j]),float(accuracy[j]),float(balanced[j]))
        if best is None or key>best[0]:best=(key,float(acut),float(cb[j]))
    return dict(A_min=best[1],B_min=best[2],objective=best[0][0],training_accuracy=best[0][1],training_balanced_accuracy=best[0][2],
                training_cases=len(y),source='training_score_order_statistics',
                objective_definition='Equal mean of overall agreement and per-class balanced agreement; not a physical probability.')


def fit_boundaries(scores,labels):return fit_joint_boundaries(scores,scores,labels)


def classify_score(score,profile):
    return classify_evidence(dict(score=score,basic_score=score),profile)


def classify_evidence(record,profile):
    strong=record['score'];basic=record['basic_score']
    if _finite(strong) and strong>=profile['A_min']:return 'A'
    if _finite(basic) and basic>=profile['B_min']:return 'B'
    if not _finite(strong) and not _finite(basic):return None
    return 'C'


def physical_thresholds(reference,cut):
    result={}
    for kind in ('group','system'):
        result[kind]={}
        for field,spec in reference[kind].items():
            i=bisect.bisect_left(spec['cdf'],cut)
            value=spec['direction']*spec['values'][i] if i<len(spec['values']) else None
            result[kind][field]=dict(value=value,comparison='>=' if spec['direction']>0 else '<=',
                                     unit=spec['unit'],rule_ids=spec['rule_ids'],status='training_derived' if value is not None else 'no_supported_cut')
    return result
