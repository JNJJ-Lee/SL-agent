"""Observed-breakpoint, same-region conditions; not an ABC classifier."""
import hashlib
import math
import numpy as np

SHAPE_FIELDS={'longest_run_length_psf':1,'run_coverage_deg':1,'ridge_elongation':1,
    'tangent_median_deg':-1,'bend_rms_psf':1}
VISIBILITY_FIELDS={**SHAPE_FIELDS,'raw_contrast_snr':1,'raw_control_coverage':1}
VERSION='observed_breakpoint_same_region_v3_positive_evidence_enrichment'


def _values(region,fields):
    if region.get('shape_status')!='measured' or region.get('role')=='T':return None
    vals=[region.get(f) for f in fields]
    gain=region.get('curve_line_gain')
    if any(v is None or not math.isfinite(v) for v in vals) or gain is None or not math.isfinite(gain):return None
    return np.asarray(vals,float),gain


def predict_condition(case,profile,fields):
    if profile.get('fit_status')!='fitted':return dict(state='unknown',triggered_regions=[])
    measured=0;triggered=[];unknown=[]
    for region in case['regions']:
        if region.get('role')=='T':continue
        value=_values(region,fields)
        if value is None:unknown.append(region['id']);continue
        vals,gain=value;measured+=1
        if gain>0 and all(direction*x>=direction*profile['thresholds'][name]
                for (name,direction),x in zip(fields.items(),vals)):triggered.append(region['id'])
    return dict(state='trigger' if triggered else 'unknown' if unknown or not measured else 'not_triggered',
        subset_state='trigger' if triggered else 'not_triggered' if measured else 'unknown',
        triggered_regions=triggered,unknown_region_ids=unknown,measured_regions=measured,
        scope='Existential condition over frozen non-T regions; unmeasured members prevent a full-scope negative. T retained separately.')


def fit_condition(cases,labels,training_indices,fields):
    """All observed seeds and cuts, finite deterministic coordinate ascent.

    No global-optimum claim. Fit positive-evidence trigger-rate enrichment A-B,
    not a classifier of A/B absence. Unknown B receives no negative/correct
    credit. Target labels are object A/B, not regional truth.
    """
    if not fields or any(d not in (-1,1) for d in fields.values()):raise ValueError('Declared directions required')
    if not training_indices or len(set(training_indices))!=len(training_indices):raise ValueError('Distinct training indices required')
    target=[labels[i] for i in training_indices]
    if set(target)!={'A','B'}:raise ValueError('A/B labelled training classes required')
    rows=[];owners=[];provenance=[];known=np.zeros(len(target),bool)
    for local,index in enumerate(training_indices):
        applicable=[r for r in cases[index]['regions'] if r.get('role')!='T']
        known[local]=bool(applicable) and all(_values(r,fields) is not None for r in applicable)
        for region in cases[index]['regions']:
            result=_values(region,fields)
            if result is None:continue
            values,gain=result
            if gain<=0:continue
            rows.append(values);owners.append(local)
            provenance.append(dict(sample_id=cases[index]['sample_id'],region_id=region['id']))
    if not rows:return dict(fit_status='unavailable',reason='no_positive_circle_gain_measured_regions',thresholds={})
    raw=np.asarray(rows);direction=np.asarray(list(fields.values()));values=raw*direction
    levels=[np.unique(values[:,j]) for j in range(values.shape[1])]
    passes=[values[None,:,j]>=cuts[:,None] for j,cuts in enumerate(levels)]
    owners=np.asarray(owners);case_rows=[np.flatnonzero(owners==i) for i in range(len(target))]
    a=np.array([x=='A' for x in target]);b=~a;na=int(a.sum());nb=int(b.sum());evaluations=0
    def scores(active):
        hits=np.column_stack([active[:,r].any(axis=1) if len(r) else np.zeros(active.shape[0],bool) for r in case_rows])
        tp=hits[:,a].sum(axis=1);bp=hits[:,b].sum(axis=1)
        # Only actual positive witnesses enter the objective. A B-object
        # trigger is a label-association counterexample, not a non-lens truth.
        return tp*nb-bp*na,tp-bp
    def key(indices):
        active=np.logical_and.reduce([passes[j][k] for j,k in enumerate(indices)])[None,:]
        balanced,correct=scores(active)
        return (int(balanced[0]),int(correct[0]),*indices)
    seeds={tuple(int(np.searchsorted(levels[j],r[j])) for j in range(values.shape[1])) for r in values}
    winner=None;winner_key=None;iterations=0
    for seed in sorted(seeds):
        current=seed;current_key=key(current)
        while True:
            changed=False;iterations+=1
            for j in range(values.shape[1]):
                other=np.logical_and.reduce([passes[k][current[k]] for k in range(values.shape[1]) if k!=j]) if len(fields)>1 else np.ones(len(rows),bool)
                balanced,correct=scores(passes[j]&other[None,:]);evaluations+=len(levels[j])
                options=np.flatnonzero(balanced==balanced.max());options=options[correct[options]==correct[options].max()]
                cut=int(options[-1]);candidate=list(current);candidate[j]=cut;candidate=tuple(candidate)
                candidate_key=(int(balanced[cut]),int(correct[cut]),*candidate)
                if candidate_key>current_key:current=candidate;current_key=candidate_key;changed=True
            if not changed:break
        if winner_key is None or current_key>winner_key:winner,winner_key=current,current_key
    thresholds={field:float(levels[j][winner[j]]*direction[j]) for j,field in enumerate(fields)}
    refs={field:[{**p,'value':float(r[j])} for p,r in zip(provenance,raw) if r[j]==thresholds[field]] for j,field in enumerate(fields)}
    return dict(version=VERSION,fit_status='fitted',thresholds=thresholds,threshold_provenance=refs,
        training_cases=len(training_indices),training_A=na,training_B=nb,training_complete_scope_cases=int(known.sum()),
        training_positive_gain_regions=len(rows),distinct_breakpoints={f:len(levels[j]) for j,f in enumerate(fields)},
        observed_seeds=len(seeds),coordinate_passes=iterations,candidate_evaluations=evaluations,
        training_A_minus_B_trigger_rate=winner_key[0]/(na*nb),unknown_B_negative_credit=0,
        training_correct_conditions=sum(predict_condition(cases[i],dict(fit_status='fitted',thresholds=thresholds),fields)['state']==('trigger' if labels[i]=='A' else 'not_triggered') for i in training_indices),
        interpretation='Object-label association of same-region shape evidence; not regional truth or an ABC grade.')


def exposure_partition(samples,reserved_ids,n_folds=3):
    if n_folds<2:raise ValueError('At least two check folds')
    parents=list(range(len(samples)))
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    seen={}
    for i,row in enumerate(samples):
        for key in (('exposure',row['exposure_sha']),('object',row['object_id'])):
            if key in seen:parents[root(i)]=root(seen[key])
            else:seen[key]=i
    groups={}
    for i,row in enumerate(samples):groups.setdefault(root(i),[]).append(row)
    fold_by_id={};group_by_id={};stress=[]
    for members in groups.values():
        token=hashlib.sha256(('condition-calibration-v1:'+','.join(sorted(m['sample_id'] for m in members))).encode()).hexdigest()
        is_stress=any(m['sample_id'] in reserved_ids for m in members)
        for m in members:
            group_by_id[m['sample_id']]=token
            if is_stress:stress.append(m['sample_id'])
            else:fold_by_id[m['sample_id']]=int(token,16)%n_folds
    return dict(fold_by_id=fold_by_id,group_by_id=group_by_id,stress_ids=sorted(stress),n_folds=n_folds)


def condition_metrics(labels,states):
    counts={g:{state:sum(label==g and value==state for label,value in zip(labels,states))
        for state in ('trigger','not_triggered','unknown')} for g in ('A','B','C','MISSING')}
    a=sum(counts['A'].values());b=sum(counts['B'].values())
    balanced=(counts['A']['trigger']/a+counts['B']['not_triggered']/b)/2 if a and b else None
    return dict(cases=len(labels),counts=counts,A_B_balanced_condition_association=balanced,
        A_trigger_rate=counts['A']['trigger']/a if a else None,B_trigger_rate=counts['B']['trigger']/b if b else None,
        A_minus_B_trigger_rate=counts['A']['trigger']/a-counts['B']['trigger']/b if a and b else None,
        A_B_condition_agreement=(counts['A']['trigger']+counts['B']['not_triggered'])/(a+b) if a+b else None,
        unknown=sum(s=='unknown' for s in states),final_ABC_accuracy=None)


def case_balanced_distribution(case_values):
    values=[];weights=[];cases=0
    for row in case_values:
        finite=[float(v) for v in row if v is not None and math.isfinite(v)]
        if not finite:continue
        cases+=1;values.extend(finite);weights.extend([1/len(finite)]*len(finite))
    if not values:return dict(cases=0,values=0,weighted_mean=None,quantiles={})
    order=np.argsort(values);v=np.array(values)[order];w=np.array(weights)[order];cdf=np.cumsum(w)/sum(w)
    return dict(cases=cases,values=len(values),weighted_mean=float(np.average(v,weights=w)),
        quantiles={str(q):float(v[min(int(np.searchsorted(cdf,q)),len(v)-1)]) for q in (.1,.25,.5,.75,.9)},
        interpretation='Each object contributes unit total weight; descriptive quantiles, not physical or grade cutoffs.')
