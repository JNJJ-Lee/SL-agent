"""Label-free joint hypotheses from frozen scalar evidence, never identities."""
import itertools
import math
import numpy as np
from .measurement_cache import _no_grades

VERSION='joint_hypothesis_facts_v5_common_SED_model_comparison'


def colour_information(precision):
    """Positive observed signal power after subtracting one noise variance.

    max(0,(F²-var)/F²), not a hand-set detection/ABC cut or a probability.
    Unresolved sub-noise colour estimates cannot become strong by ECDF rank.
    """
    if not _finite(precision):return None
    return 1.-(1./precision)**2 if precision>1. else 0.


def linear_lens_hypothesis(positions,psf_width):
    xy=np.asarray(positions,float);n=len(xy);r=np.linalg.norm(xy,axis=1)
    if n<2 or np.any(r<=0) or not np.isfinite(xy).all():return dict(status='unavailable',physical_identity='hypothesis')
    def fit(points):
        rr=np.linalg.norm(points,axis=1);u=points/rr[:,None];count=len(points)
        shear=count>=3;cols=5 if shear else 3;design=np.zeros((2*count,cols))
        design[0::2,0]=1.;design[1::2,1]=1.;design[0::2,2]=u[:,0];design[1::2,2]=u[:,1]
        if shear:
            design[0::2,3]=points[:,0];design[1::2,3]=-points[:,1]
            design[0::2,4]=points[:,1];design[1::2,4]=points[:,0]
        if np.linalg.matrix_rank(design)<cols:return None
        coeff=np.linalg.lstsq(design,points.ravel(),rcond=None)[0]
        if coeff[2]<=0 or shear and np.hypot(coeff[3],coeff[4])>=1:return None
        return coeff
    coeff=fit(xy)
    if coeff is None:return dict(status='underdetermined_or_outside_simple_mass_family',physical_identity='hypothesis')
    b=float(coeff[2]);gamma=np.array([[coeff[3],coeff[4]],[coeff[4],-coeff[3]]]) if len(coeff)==5 else np.zeros((2,2))
    u=xy/r[:,None];beta=xy-b*u-xy@gamma.T;source=coeff[:2]
    parity=[]
    for rad,unit in zip(r,u):
        jac=np.eye(2)-b/rad*(np.eye(2)-np.outer(unit,unit))-gamma
        parity.append(float(np.linalg.det(jac)))
    mixed=any(p>np.finfo(float).eps for p in parity) and any(p< -np.finfo(float).eps for p in parity)
    if n==2 and np.linalg.norm(source)>=b:return dict(status='outside_multiple_image_domain',physical_identity='hypothesis')
    full=float(np.sqrt(np.mean(np.sum((beta-source)**2,axis=1)))/psf_width)
    loo=[]
    if n>=3:
        for j in range(n):
            other=fit(np.delete(xy,j,axis=0))
            if other is None:continue
            g=np.array([[other[3],other[4]],[other[4],-other[3]]]) if len(other)==5 else np.zeros((2,2))
            predicted_source=xy[j]-other[2]*u[j]-g@xy[j]
            loo.append(float(np.linalg.norm(predicted_source-other[:2])/psf_width))
    predictive=max(full,float(np.sqrt(np.mean(np.square(loo))))) if loo else full
    return dict(status='measured',family='SIS_external_shear' if len(coeff)==5 else 'SIS',
        scatter_psf=full,predictive_scatter_psf=predictive,einstein_radius_px=b,
        source_position_xy=source.tolist(),shear_xy=coeff[3:].tolist() if len(coeff)==5 else [0.,0.],
        predicted_parities=parity,mixed_parities=mixed,leave_member_out_checks=len(loo),
        physical_identity='hypothesis',scope='Restricted fixed-reference mass family. Failed fit does not exclude other lenses; no equal-radius requirement.')


def _finite(value):return value is not None and math.isfinite(value)


def _frontier(groups):
    """Lossless for monotone min/max rank policies; not scientific rejection."""
    if not groups:return []
    fields=('native','conditional','predictive','geometry','colour','colour_precision','stability','predictive_sigma','lensing_scale_px','surface_signal')
    grouped={}
    for group in groups:
        finite=tuple(_finite(group.get(f)) for f in fields)
        sign=group['conditional']>0 if _finite(group.get('conditional')) else None
        grouped.setdefault((group['strong_capable'],finite,sign),[]).append(group)
    output=[]
    for capable,items in grouped.items():
        vectors=np.array([[g.get(f) if _finite(g.get(f)) else -np.inf for f in fields] for g in items])
        order=np.argsort(-vectors[:,0],kind='stable');selected=[];selected_values=[]
        for i in order:
            v=vectors[i]
            if selected_values and np.any(np.all(np.asarray(selected_values)>=v,axis=1)):continue
            keep=[j for j,old in enumerate(selected_values) if not np.all(v>=old)]
            selected=[selected[j] for j in keep]+[int(i)];selected_values=[selected_values[j] for j in keep]+[v]
        output.extend(items[i] for i in selected)
    return output


def build_joint_facts(scene):
    _no_grades(scene)
    if any(key in scene for key in ('label','expert_score','reference','old_grade')):raise ValueError('Target/previous grade cannot enter evidence')
    singles=[];native=[];by={}
    old={r['id']:r for r in scene['original_geometry']['regions']}
    for h in scene['hypotheses']:
        m=h['model_comparison'];q=h['source_reliability'].get('conditional_snr');mom=h.get('observed_moments',{})
        measured=m.get('status')=='measured';gain=m.get('best_source_over_foreground_gain') if measured else None
        row=dict(id=h['id'],members=h['input_members'],origin=h['origin'],native=h.get('native_residual_snr'),conditional=q,surface_signal=h.get('source_surface_signal'),
            predictive=math.sqrt(max(0.,gain)) if gain is not None else None,
            arc_line=m.get('arc_over_line_predictive_gain'),arc_ring=m.get('arc_over_ring_predictive_gain'),
            arc_foreground=m.get('arc_over_foreground_predictive_gain'),extension=m.get('extended_over_point_predictive_gain'),
            ring_line=m.get('ring_over_line_predictive_gain'),axis=mom.get('observed_axis_ratio'),
            tangent= -mom['global_tangent_misalignment_deg'] if mom.get('global_tangent_misalignment_deg') is not None else None,
            basic_source=gain,pointlike=measured and m.get('extended_over_point_predictive_gain',1.)<=0,
            curved=measured and (all(m.get(f,0.)>0 for f in ('arc_over_line_predictive_gain','arc_over_ring_predictive_gain','arc_over_foreground_predictive_gain')) or m.get('sis_over_ordinary_predictive_gain',0.)>0),
            old_shape={f:old.get(h['id'],{}).get(f) for f in ('longest_run_length_psf','run_coverage_deg','ridge_elongation','tangent_median_deg','bend_rms_psf','curve_line_gain')})
        loss=m.get('held_pixel_losses',{})
        # The SIS template predicts a whole system, often including unassigned
        # counter-images. It cannot certify this footprint as one local arc.
        best_lens='arc'
        row['system_SIS_loss']=loss.get('sis')
        amplitudes=np.array(m.get('model_amplitudes',{}).get(best_lens,m.get('arc_amplitudes',[])),float)
        row['stability']= -float(np.sqrt((len(amplitudes)-1)/len(amplitudes)*np.sum((amplitudes-amplitudes.mean())**2))/amplitudes.mean()) if len(amplitudes)>1 and amplitudes.mean()>0 else None
        row['predictive_sigma']=float(np.sqrt(max(0.,loss['foreground']-min(loss[k] for k in loss if k!='foreground')))) if measured else None
        row['origin_sigma']=float(np.sqrt(max(0.,min(loss[k] for k in ('foreground','line','ring','point'))-loss[best_lens]))) if measured else None
        row['lens_family']=best_lens
        if measured and m.get('roi_pixels'):
            normal=math.sqrt(2*m['roi_pixels'])
            for field,alternative in (('arc_line','line'),('arc_ring','ring'),('arc_foreground','foreground')):
                row[field]=(loss[alternative]-loss[best_lens])/normal
            row['curved']=all(row[f]>0 for f in ('arc_line','arc_ring','arc_foreground')) and m.get('extended_over_point_predictive_gain',0.)>0
        singles.append(row);by[h['id']]=row
        if h['origin']=='frozen_region':native.append(h)
    colour={frozenset(p['members']):p for p in scene['original_relations']['colour_pairs']}
    overlap={frozenset(p['members']):p.get('aperture_overlap',False) for p in scene['original_relations']['geometry_pairs']}
    groups=[];attempts=0;states={}
    for size in (2,3,4):
        for members in itertools.combinations(native,size):
            ids=[m['id'] for m in members];r=[by[i] for i in ids]
            if any(overlap.get(frozenset(pair),False) for pair in itertools.combinations(ids,2)):continue
            source_good=all(_finite(x['native']) and x['native']>0 for x in r)
            if not source_good:continue
            curved=any(x['curved'] for x in r);compact=size>=3 and all(x['pointlike'] for x in r)
            # All pairs remain; larger sets without either scientific route
            # cannot add positive evidence in this declared policy family.
            if size>2 and not (curved or compact):continue
            cp=[colour.get(frozenset(pair)) for pair in itertools.combinations(ids,2)]
            comparable=all(p is not None and p.get('state')=='measured_conditional_SED_residual' and not p.get('scale_near_search_boundary') for p in cp)
            if size>2 and not comparable:continue
            geometry=linear_lens_hypothesis([m['centroid_relative_xy'] for m in members],scene['psf_width_px']);attempts+=1
            states[geometry['status']]=states.get(geometry['status'],0)+1
            if geometry['status']!='measured':continue
            colour_value=-max(p['chi2_total']/p['nominal_dof'] for p in cp) if comparable else None
            colour_precision=min(p['colour_precision'] for p in cp) if comparable and all(_finite(p.get('colour_precision')) for p in cp) else None
            # Under the declared fixed-covariance Gaussian proxy, a pair has
            # 2B measured fluxes. Common integrated SED has B+1 parameters;
            # independent SEDs have 2B and zero profiled mismatch. Thus
            # AIC_common - AIC_free = chi2 - 2*(B-1), not a fitted ABC cut.
            # This only limits the colour-backed same-source proposal; colour
            # gradients/partial images and other lens explanations remain.
            sed_delta=max(p['chi2_total']-2*p['nominal_dof'] for p in cp) if comparable else None
            colour_model=dict(status='measured' if comparable else 'unknown',worst_pair_delta_AIC_common_minus_independent=sed_delta,
                preferred='conditional_common_integrated_SED' if sed_delta is not None and sed_delta<0 else 'independent_integrated_SEDs' if sed_delta is not None and sed_delta>0 else 'no_preference',
                scope='Pairwise restricted Gaussian-covariance integrated-SED model comparison, not physical source identity or global group-fit certification. Colour gradients or partial-source sampling can break common SED even for true lens images.')
            group=dict(id='SYS:'+':'.join(ids),members=ids,kind='compact_multiple' if compact else 'multiple_structure',
                native=min(x['native'] for x in r),conditional=min(x['conditional'] for x in r) if all(_finite(x['conditional']) for x in r) else None,
                predictive=min(x['predictive'] for x in r) if all(_finite(x['predictive']) for x in r) else None,
                stability=min(x['stability'] for x in r) if all(_finite(x['stability']) for x in r) else None,
                predictive_sigma=min(x['predictive_sigma'] for x in r) if all(_finite(x['predictive_sigma']) for x in r) else None,
                geometry=-geometry['predictive_scatter_psf'],colour=colour_value,colour_precision=colour_precision,lensing_scale_px=geometry['einstein_radius_px'],surface_signal=min(x['surface_signal'] for x in r) if all(_finite(x['surface_signal']) for x in r) else None,
                strong_capable=bool(comparable and sed_delta<0 and colour_information(colour_precision) and geometry['mixed_parities'] and (curved or compact)),geometry_model=geometry,colour_model_comparison=colour_model,
                physical_same_source_confirmed=False,colour_scope='Conditional common integrated SED proposal; correspondence is unconfirmed; weak signal limits its effect.')
            groups.append(group)
    frontier=_frontier(groups)
    return dict(version=VERSION,sample_id=scene['sample_id'],cohort=scene['cohort'],single=singles,groups=frontier,
        observations=scene['observations'],
        group_models_tested=attempts,group_fit_states=states,valid_groups_before_monotone_reduction=len(groups),
        observation_count=len(scene['observations']),T_observations=sum(o['role']=='T' for o in scene['observations']),
        local_observations=scene['original_local_observation_count'],known_limits=scene['known_limits'],
        physical_source_or_image_identities_confirmed=False)
