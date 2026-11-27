"""Explicit scientific feature witnesses and training-calibrated rule branches.

The tree is a threshold-calibration device over named measurements, not an
image classifier. Every test, donor, missing direction and terminal vote is
serializable. It neither measures images nor establishes physical identities.
"""
import copy
import math
import numpy as np
from .measurement_cache import _no_grades

VERSION='scientific_witness_rule_tree_v1'
GRADES=('C','B','A')


def finite(v):return v is not None and math.isfinite(v)


def scene_features(scene,facts):
    _no_grades(scene);_no_grades(facts)
    old={r['id']:r for r in scene['original_geometry']['regions']}
    hyp={h['id']:h for h in scene['hypotheses']}
    singles=facts['single'];values={};witnesses={}
    # Witness selection has no expert labels and no learned numerical cuts.
    choices={
        'source':max(singles,key=lambda r:(r['conditional'] if finite(r.get('conditional')) else -math.inf,r['native'] or -math.inf,r['id']),default=None),
        'longest':max((r for r in singles if finite(r['old_shape'].get('longest_run_length_psf'))),key=lambda r:(r['old_shape']['longest_run_length_psf'],r['id']),default=None),
        'model':max((r for r in singles if finite(r.get('origin_sigma'))),key=lambda r:(r['origin_sigma'],r['id']),default=None)}
    for prefix,r in choices.items():
        fields={k:None for k in ('conditional_snr','native_snr','length_psf','coverage_deg','elongation','tangent_deg','bend_psf','curve_gain',
            'axis','size_psf','radius_psf','moment_tangent_deg','source_gain','lens_line_gain','lens_ring_gain','origin_sigma','foreground_sensitivity','residual_to_foreground')}
        if r is not None:
            h=hyp[r['id']];o=old.get(r['id'],{});m=h.get('observed_moments',{});s=r['old_shape'];flux=o.get('native_mask_flux',{})
            fields.update(conditional_snr=r.get('conditional'),native_snr=r.get('native'),length_psf=s.get('longest_run_length_psf'),coverage_deg=s.get('run_coverage_deg'),
                elongation=s.get('ridge_elongation'),tangent_deg=s.get('tangent_median_deg'),bend_psf=s.get('bend_rms_psf'),curve_gain=s.get('curve_line_gain'),
                axis=r.get('axis'),size_psf=m.get('observed_size_psf'),radius_psf=h.get('radius_px',0)/scene['psf_width_px'],
                moment_tangent_deg=m.get('global_tangent_misalignment_deg'),source_gain=r.get('predictive_sigma'),
                lens_line_gain=r.get('arc_line'),lens_ring_gain=r.get('arc_ring'),origin_sigma=r.get('origin_sigma'),foreground_sensitivity=-r['stability'] if finite(r.get('stability')) else None,
                residual_to_foreground=flux['residual']/flux['fixed_foreground'] if finite(flux.get('fixed_foreground')) and flux['fixed_foreground']>0 else None)
        for key,value in fields.items():
            values[prefix+'.'+key]=float(value) if finite(value) else None
            witnesses[prefix+'.'+key]=r['id'] if r is not None else None
    # One geometrically controlled multi-member witness. Missing colour stays
    # missing; integrated colour never becomes an established identity.
    def group_quality(g):
        q=g.get('conditional') if finite(g.get('conditional')) else g.get('native')
        return (q/math.sqrt(1+g['geometry']**2) if finite(q) else -math.inf,g['id'])
    g=max(facts['groups'],key=group_quality,default=None)
    for key,field in [('source_snr','conditional'),('native_snr','native'),('scatter_psf','geometry'),('sed_mismatch','colour')]:
        value=g.get(field) if g else None
        values['multiple.'+key]=(-value if field in ('geometry','colour') else value) if finite(value) else None
        witnesses['multiple.'+key]=g['id'] if g else None
    measured=any((finite(r.get('native')) and r['native']>0) or (finite(r.get('conditional')) and r['conditional']>0) for r in singles)
    strong=any(r['curved'] or (finite(r['old_shape'].get('curve_line_gain')) and r['old_shape']['curve_line_gain']>0) for r in singles) or any(g['strong_capable'] for g in facts['groups'])
    return dict(version=VERSION,sample_id=scene['sample_id'],cohort=scene['cohort'],values=values,witnesses=witnesses,
        available=measured,strong_eligible=strong,observation_ids=[o['id'] for o in scene['observations']],
        T_observations=facts['T_observations'],local_observations=facts['local_observations'],known_limits=scene['known_limits'],
        hypotheses={h['id']:dict(members=h['input_members'],origin=h['origin']) for h in scene['hypotheses']},
        source_image_identities_confirmed=False)


def grow_tree(rows,labels,indices,balanced=False):
    """Maximal deterministic Gini tree; pruning controls complexity separately."""
    ids=list(indices)
    if not ids:raise ValueError('Nonempty training indices required')
    if any(labels[i] not in GRADES for i in ids):raise ValueError('Training ABC only')
    for i in ids:_no_grades(rows[i])
    features=sorted(rows[ids[0]]['values']);x=np.array([[r['values'].get(k) if finite(r['values'].get(k)) else np.nan for k in features] for r in rows])
    y=np.array([GRADES.index(g) if g in GRADES else -1 for g in labels]);counts=np.bincount(y[ids],minlength=3)
    weights=np.array([len(ids)/(3*counts[c]) if balanced and counts[c] else 1. for c in range(3)])
    def risk(count):
        c=count*weights;n=c.sum();return float(n-(c@c)/n) if n else 0.
    def make(selected):
        selected=np.array(selected,dtype=int);count=np.bincount(y[selected],minlength=3)
        node=dict(counts=count.tolist(),weighted_counts=(count*weights).tolist(),risk=risk(count),training_ids=[rows[i]['sample_id'] for i in selected])
        if np.count_nonzero(count)<=1:return node
        best=None
        for j,key in enumerate(features):
            v=x[selected,j];missing=~np.isfinite(v);known=selected[~missing]
            if len(known)<1:continue
            order=known[np.argsort(x[known,j],kind='stable')];vv=x[order,j]
            cumulative=np.cumsum(np.eye(3)[y[order]],axis=0);total=cumulative[-1]
            mc=np.bincount(y[selected[missing]],minlength=3)
            positions=np.flatnonzero(vv[1:]>vv[:-1])+1
            for at in positions:
                for missing_left in (False,True):
                    lc=cumulative[at-1]+(mc if missing_left else 0);rc=total-cumulative[at-1]+(0 if missing_left else mc)
                    loss=risk(lc)+risk(rc);cut=float(vv[at]);candidate=(loss,key,cut,missing_left)
                    if best is None or candidate<best[0]:best=(candidate,j,cut,missing_left)
            if missing.any() and len(known):
                candidate=(risk(total)+risk(mc),key,float(vv[0]),True)
                if best is None or candidate<best[0]:best=(candidate,j,float(vv[0]),True)
        if best is None or best[0][0]>=node['risk']-np.finfo(float).eps*max(1.,node['risk']):return node
        _,j,cut,missing_left=best;v=x[selected,j];left=(np.isfinite(v)&(v<cut))|(~np.isfinite(v)&missing_left)
        if not left.any() or left.all():return node
        refs=[rows[i]['sample_id'] for i in selected if finite(x[i,j]) and x[i,j]==cut]
        node.update(feature=features[j],cut=cut,missing_left=missing_left,training_cut_references=refs,
            left=make(selected[left]),right=make(selected[~left]))
        return node
    return dict(version=VERSION,balanced=balanced,features=features,training_ids=[rows[i]['sample_id'] for i in ids],root=make(ids))


def pruning_path(tree):
    """All weakest-link subtrees; alpha values arise from actual training risk."""
    working=copy.deepcopy(tree);path=[]
    while True:
        nodes=[];links=[]
        def inspect(node):
            nodes.append(node)
            if 'feature' not in node:return node['risk'],1
            lr,ln=inspect(node['left']);rr,rn=inspect(node['right']);n=ln+rn
            links.append(((node['risk']-lr-rr)/(n-1),node));return lr+rr,n
        loss,leaves=inspect(working['root']);path.append(dict(leaves=leaves,training_leaf_risk=loss,tree=copy.deepcopy(working),nodes=copy.deepcopy(nodes)))
        if not links:break
        alpha=min(a for a,_ in links)
        for a,node in links:
            if a<=alpha+np.finfo(float).eps*max(1.,abs(alpha)):
                for key in ('feature','cut','missing_left','training_cut_references','left','right'):node.pop(key,None)
    return path


def subtree_at_budget(path,budget):
    return next(p['tree'] for p in path if p['leaves']<=budget)


def predict_tree(row,tree):
    _no_grades(row)
    if not row.get('available'):return dict(grade=None,checks=[],reason='no_measured_candidate',terminal_training_counts=None)
    node=tree['root'];checks=[]
    while 'feature' in node:
        key=node['feature'];value=row['values'].get(key);missing=not finite(value)
        left=node['missing_left'] if missing else value<node['cut']
        checks.append(dict(feature=key,value=value,cut=node['cut'],relation='<' if left else '>=',missing=missing,missing_left=node['missing_left'],
            witness=row.get('witnesses',{}).get(key),training_cut_references=node['training_cut_references']))
        node=node['left' if left else 'right']
    eligible=[g for g in GRADES if g!='A' or row.get('strong_eligible')]
    chosen=max(eligible,key=lambda g:(node['weighted_counts'][GRADES.index(g)],GRADES.index(g)))
    if node['counts'][GRADES.index(chosen)]==0:
        return dict(grade=None,checks=checks,reason='strong_route_missing_and_no_other_training_reference',terminal_training_counts=node['counts'])
    return dict(grade=chosen,checks=checks,reason='explicit_calibrated_scientific_branches',terminal_training_counts=node['counts'],
        terminal_training_ids=node['training_ids'],strong_eligible=row.get('strong_eligible'),source_image_identities_confirmed=False)
