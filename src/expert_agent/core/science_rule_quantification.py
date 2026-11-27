"""Scientific measurement contracts and a gap-safe local arc-shape predicate.

No catalogue, old grade/profile, physical identity or final ABC decision here.
"""
from copy import deepcopy
import math
import numpy as np
from scipy import ndimage as ndi

VERSION='science_quantification_20261030_v1'
BIN_DEG=5.
PHASES=(0.,2.5)


def _blank(status):
    keys=('ridge_length_px ridge_length_psf longest_run_length_px longest_run_length_psf '
          'positive_coverage_deg enclosing_span_deg run_coverage_deg observed_width_psf '
          'ridge_elongation tangent_median_deg bend_rms_psf curve_line_gain').split()
    return dict(shape_status=status,phases=[],**dict.fromkeys(keys))


def _line(points,weights):
    center=np.average(points,axis=0,weights=weights);delta=points-center
    cov=(delta*weights[:,None]).T@delta/weights.sum()
    values,vectors=np.linalg.eigh(cov)
    return center,vectors[:,0],float(max(values[0],0.))


def _segment_supported(a,b,mask,residual):
    # Every traversed pixel INTERIOR is tested. Corner-only contact between
    # 8-connected positive pixels is allowed, an unsupported interval is not.
    events=[0.,1.]
    for key in ('x','y'):
        delta=b[key]-a[key]
        if delta:
            edges=np.arange(min(a[key],b[key])+.5,max(a[key],b[key]),1.)
            events.extend(((edges-a[key])/delta).tolist())
    times=[]
    for t in sorted(events):
        if not times or t-times[-1]>1e-12:times.append(t)
    mids=(np.array(times[:-1])+np.array(times[1:]))/2
    x=np.floor(a['x']+mids*(b['x']-a['x'])+.5).astype(int)
    y=np.floor(a['y']+mids*(b['y']-a['y'])+.5).astype(int)
    return bool(np.all(mask[y,x] & (residual[y,x]>0)))


def _phase(mask,residual,rms,center,psf,phase):
    yy,xx=np.where(mask);values=residual[yy,xx];noise=rms[yy,xx]
    angles=np.degrees(np.arctan2(yy-center[1],xx-center[0]))%360
    indices=np.floor(((angles-phase)%360)/BIN_DEG).astype(int)%72
    weights=np.maximum(values/noise,0.);components,_=ndi.label(mask & (residual>0),np.ones((3,3),int))
    points=[];nonpositive=0;ambiguous=0
    for index in sorted(set(indices)):
        take=indices==index;positive=take & (weights>0)
        if not np.any(positive):nonpositive+=1;continue
        if int(positive.sum())<2:continue
        px,py,w=xx[positive],yy[positive],weights[positive]
        labels=components[py,px]
        if len(set(labels.tolist()))>1:ambiguous+=1
        # A medoid on actual positive pixels, not an off-support weighted mean.
        average=np.average(np.column_stack((px,py)),axis=0,weights=w)
        pick=int(np.argmin(np.sum((np.column_stack((px,py))-average)**2,axis=1)))
        x,y=int(px[pick]),int(py[pick])
        points.append(dict(bin=int(index),x=x,y=y,weight=float(w.sum()),component=int(components[y,x])))
    if not points:return dict(status='unavailable',ridge_points=[],nonpositive_bin_count=nonpositive,ambiguous_bins=ambiguous,reason='no_positive_ridge_bins')
    bins=sorted(p['bin'] for p in points);gaps=[(bins[(i+1)%len(bins)]-b)%72 or 72 for i,b in enumerate(bins)]
    start=(int(np.argmax(gaps))+1)%len(bins)
    ordered=points[start:]+points[:start];runs=[];current=[ordered[0]]
    for previous,item in zip(ordered,ordered[1:]):
        adjacent=(item['bin']-previous['bin'])%72==1
        if adjacent and item['component']==previous['component'] and _segment_supported(previous,item,mask,residual):current.append(item)
        else:runs.append(current);current=[item]
    runs.append(current)
    lengths=[sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(run,run[1:])) for run in runs]
    primary=max(range(len(runs)),key=lambda i:(lengths[i],len(runs[i]),-i));run=runs[primary]
    longest=lengths[primary];span_bins=72-max(gaps)+1 if len(bins)>1 else 1
    result=dict(status='unavailable',reason='fewer_than_four_connected_ridge_vertices',phase_deg=phase,
        ridge_points=points,run_vertex_counts=[len(r) for r in runs],nonpositive_bin_count=nonpositive,ambiguous_bins=ambiguous,
        ridge_length_px=float(sum(lengths)),longest_run_length_px=float(longest),
        positive_coverage_deg=float(len(bins)*BIN_DEG),enclosing_span_deg=float(min(72,span_bins)*BIN_DEG),
        run_coverage_deg=float(len(run)*BIN_DEG),primary_component=run[0]['component'])
    if len(run)<4:return result
    xy=np.array([[p['x'],p['y']] for p in run],float);w=np.array([p['weight'] for p in run]);radii=np.linalg.norm(xy-np.array(center),axis=1)
    errors_line=[];errors_circle=[]
    for i in range(len(run)):
        keep=np.arange(len(run))!=i
        line_center,normal,_=_line(xy[keep],w[keep])
        errors_line.append(float(((xy[i]-line_center)@normal)**2))
        errors_circle.append(float((radii[i]-np.average(radii[keep],weights=w[keep]))**2))
    mse_line=float(np.average(errors_line,weights=w));mse_circle=float(np.average(errors_circle,weights=w))
    _,_,variance=_line(xy,w);tangents=[]
    for a,point,b in zip(xy,xy[1:],xy[2:]):
        tangent=b-a;radial=point-np.array(center)
        if np.linalg.norm(tangent)>0 and np.linalg.norm(radial)>0:
            cosine=np.clip(abs(tangent@radial)/np.linalg.norm(tangent)/np.linalg.norm(radial),0,1)
            tangents.append(float(np.degrees(np.arcsin(cosine))))
    # Radial width of the positive support in the SAME primary run/component.
    use=np.isin(indices,[p['bin'] for p in run]) & (weights>0) & (components[yy,xx]==run[0]['component'])
    actual_radii=np.hypot(xx[use]-center[0],yy[use]-center[1])
    width=float(np.percentile(actual_radii,90)-np.percentile(actual_radii,10))
    result.update(status='measured',reason=None,tangent_median_deg=float(np.median(tangents)) if tangents else None,
        bend_rms_psf=math.sqrt(variance)/psf,
        curve_line_gain=1-mse_circle/max(mse_line,1e-12),line_holdout_rms_px=math.sqrt(mse_line),circle_holdout_rms_px=math.sqrt(mse_circle),
        observed_width_psf=width/psf,ridge_elongation=longest/max(width,psf))
    return result


def measure_observed_shape(raw,rms,residual,mask,center_xy,psf,role):
    arrays=[np.asarray(a,float) for a in (raw,rms,residual)];raw,rms,residual=arrays;mask=np.asarray(mask)
    if role not in ('B','W','T') or mask.ndim!=2 or any(a.shape!=mask.shape for a in arrays):raise ValueError('Matching B/W/T science planes required')
    if not np.isin(mask,(0,1)).all() or not mask.any():raise ValueError('Nonempty binary region required')
    mask=mask.astype(bool)
    if isinstance(psf,bool) or not isinstance(psf,(int,float)) or not np.isfinite(psf) or psf<=0:raise ValueError('Positive finite PSF required')
    if len(center_xy)!=2 or not np.isfinite(center_xy).all():raise ValueError('Finite fixed center required')
    if any(not np.isfinite(a[mask]).all() for a in arrays) or not (rms[mask]>0).all():raise ValueError('Finite pixels and positive RMS required')
    result=_blank('not_applicable_mixed_T' if role=='T' else 'insufficient_ridge_support')
    result.update(nominal_snr=float(residual[mask].sum()/np.linalg.norm(rms[mask])),residual_positive_fraction=float(np.mean(residual[mask]>0)),
        pixel_count=int(mask.sum()),role=role,measurement_version=VERSION,
        length_method='Sum of adjacent on-support positive ridge chords; no angular-radius proxy or gap bridge.',
        curvature_scope='Fixed-centre circular arc versus straight line on the same connected run; not a full lens/origin test.')
    if role=='T':return result
    phases=[_phase(mask,residual,rms,center_xy,psf,phase) for phase in PHASES];result['phases']=phases
    for key in ('ridge_length_px','longest_run_length_px','positive_coverage_deg','enclosing_span_deg'):
        values=[p[key] for p in phases if key in p]
        result[key]=min(values) if len(values)==2 else None
    for key in ('ridge_length','longest_run_length'):
        result[key+'_psf']=result[key+'_px']/psf if result[key+'_px'] is not None else None
    if not all(p['status']=='measured' for p in phases):return result
    if any(p['ambiguous_bins'] for p in phases) or len({p['primary_component'] for p in phases})!=1:
        result['shape_status']='ambiguous_multi_component_ridge';return result
    for key in ('run_coverage_deg','bend_rms_psf','curve_line_gain','ridge_elongation'):
        result[key]=min(p[key] for p in phases)
    for key in ('observed_width_psf','tangent_median_deg'):
        values=[p[key] for p in phases];result[key]=max(values) if all(v is not None for v in values) else None
    result['shape_status']='measured'
    return result


def shape_predicate(measurement,profile):
    """One same-run observed shape condition. Does not assign A/B/C."""
    forbidden={'catalogue_grade','expert_grade','expert_score','grade','reference','object_id','predicted_grade'}
    def check_targets(value):
        if isinstance(value,dict):
            if set(value)&forbidden:raise ValueError('Targets/identity forbidden in predicate')
            for child in value.values():check_targets(child)
        elif isinstance(value,list):
            for child in value:check_targets(child)
    check_targets(measurement)
    specs=[('longest_run_length_psf','length_min','>='),('run_coverage_deg','coverage_min','>='),
        ('ridge_elongation','elongation_min','>='),('tangent_median_deg','tangent_max','<='),('bend_rms_psf','bend_min','>=')]
    if set(profile)!={p for _,p,_ in specs}:raise ValueError('Exact shape profile required')
    for value in profile.values():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise ValueError('Invalid empirical cut')
    checks=[]
    for quantity,param,op in specs:
        value=measurement.get(quantity);cut=profile[param]
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0):raise ValueError('Invalid shape measurement')
        passed=value is not None and (value>=cut if op=='>=' else value<=cut)
        checks.append(dict(quantity=quantity,value=value,operator=op,cut=cut,state='unknown' if value is None else 'pass' if passed else 'fail'))
    gain=measurement.get('curve_line_gain')
    if gain is not None and (not isinstance(gain,(int,float)) or not math.isfinite(gain)):raise ValueError('Nonfinite shape gain')
    checks.append(dict(quantity='curve_line_gain',value=gain,operator='>',cut=0.,state='unknown' if gain is None else 'pass' if gain>0 else 'fail'))
    unknown=measurement.get('shape_status')!='measured' or any(c['state']=='unknown' for c in checks)
    state='unknown' if unknown else 'supported_shape' if all(c['state']=='pass' for c in checks) else 'condition_not_met'
    return dict(state=state,checks=checks,interpretation='Resolved near-circular tangential arc-shape evidence only; no source identity or final ABC.')


def rule_measurement_contracts():
    # Rule, quantities, scope, applicability, current scientific readiness.
    rows=[
    ('R10','nominal_snr residual_positive_fraction','region/local','Finite positive RMS; noise/foreground systematics recorded.','descriptive_ready'),
    ('R11','radius_px position_angle_deg pair_radius_ratio pair_separation_deg','candidate_system','Fixed reference; explicit members and type; centre error not assumed zero.','geometry_descriptive_ready'),
    ('R12','positive_coverage_deg enclosing_span_deg longest_run_length_psf nonpositive_bin_count','ring_segments','Separate positive response, nonpositive support and unmeasured sectors.','shape_descriptor_ready'),
    ('R13','longest_run_length_psf bend_rms_psf curve_line_gain tangent_median_deg','one_connected_run','B/W; two bin phases; observed positive vertices, no gap bridging. Circular local comparison only.','candidate_arc_calibration'),
    ('R14','disc_connection foreground_pattern_match','specific_structure','Need actual disk/spiral/subtraction-pattern distinction, not proximity alone.','needs_origin_measurement'),
    ('R15','tangent_median_deg ridge_elongation run_coverage_deg extraction_shape_stability','structure/local_direction','Arc quantities on a connected run; radial branch and saved-setting comparison separately scoped.','candidate_arc_calibration_partial'),
    ('R16','pair_layout image_correspondence fragment_alternative','same_source_candidate_pair','Fold candidate needs corresponding structure; close pair count is not identity.','needs_image_correspondence'),
    ('R17','triple_layout image_correspondence fragment_alternative','same_source_candidate_triple','Cusp layout and source correspondence, not three islands.','needs_image_correspondence'),
    ('R18','radial_tangential_layout image_correspondence','joint_candidate','Radial and tangential structure meanings validated separately.','needs_image_correspondence'),
    ('R19','compactness_over_psf member_separation source_comparison','compact_image_candidate_set','Members resolved/PSF-aware; neighbours/stars separately tested.','needs_image_correspondence'),
    ('R20','fragment_correspondence quad_layout','image_grouping_candidate','Observed contact is not physical grouping; no field-wide count gate.','needs_image_correspondence'),
    ('R21','type_specific_shape_results','hypothesis','At least one explicit scientific route, not positive flux only.','logical_no_cut'),
    ('R22','member_scoped_evidence image_source_roles unexplained_members','complete_hypothesis','Explicit candidate members and alternatives; no borrowed maxima.','logical_no_cut'),
    ('R23','longest_run_length_psf run_coverage_deg ridge_elongation tangent_median_deg bend_rms_psf','one_arc_candidate','Observed ridge shape; origin comparison is a separate prerequisite for high confidence.','candidate_arc_calibration_partial'),
    ('R24','fold_cusp_correspondence competing_fragment_evidence','fold_cusp_candidate','Correspondence not certified by geometry alone.','needs_image_correspondence'),
    ('R25','pair_separation_deg pair_radius_ratio source_comparison unexplained_members expected_image_visibility','opposed_candidate','Only check missing predicted image if genuinely predicted and detectable.','needs_image_correspondence'),
    ('R26','member_azimuth_distribution image_correspondence','distributed_candidate','Across-direction members and distinct image hypotheses.','needs_image_correspondence'),
    ('R27','alternative_route_strength','complete_hypothesis','Scientific routes are alternatives, not count votes.','logical_no_cut'),
    ('R28','colour_registration colour_psf colour_aperture colour_contamination colour_error','measurement_comparison','Current mixed cache has no established isolated/comparable-source colour.','needs_source_comparison'),
    ('R29','source_sed_scale source_colour_difference source_colour_error comparable_source_parts','same_source_member_pair','Allow overall magnification; corresponding source parts required.','needs_source_comparison'),
    ('R30','colour_quality_tier','colour_comparison','Weak layer cannot decide promotion/cap; applicability first.','needs_source_comparison'),
    ('R31','source_pair_coverage source_pair_conflicts','source_partition','Only actual comparable pair results can extend support.','needs_source_comparison'),
    ('R32','source_colour_conflict foreground_colour_difference multi_source_evidence','source_partition/alternative','Conflict local to relevant relation; changing source assignment is a new explanation.','needs_source_comparison'),
    ('R33','cross_method_photometry','same_structure_band_scope','Only genuinely saved alternative photometry; no independent-vote claim.','needs_source_comparison'),
    ('R34','raw_contrast_snr raw_positive_fraction raw_control_coverage','same_structure','Same-radius control result only; unavailable control is not original-image invisibility.','descriptive_ready'),
    ('R35','fragment_correspondence resolution_separation','image_grouping_candidate','Compare fragments/independent images; do not count pixels as images.','needs_image_correspondence'),
    ('R36','route_specific_corroboration','complete_hypothesis','Corroboration must answer the actual scientific ambiguity.','needs_joint_evidence'),
    ('R37','measurement_validity measurement_missing_reason','measurement_scope','Estimator conditions and physical evidence are distinct.','logical_no_cut'),
    ('R38','single_arc_shape origin_discrimination','one_arc_hypothesis','No requirement to see another image; signal alone insufficient.','needs_joint_evidence'),
    ('R39','strong_route scoped_conflicts origin_discrimination','complete_hypothesis','Full scientific high-confidence combination, not one morphology cut.','needs_joint_evidence'),
    ('R40','captured_model_same_region_response','same_region_model_set','Use genuinely captured alternatives, retain missing models and sign changes.','needs_captured_model_comparison'),
    ('R41','ring_spiral_match neighbour_match merger_match psf_artifact_match bad_data_overlap','competing_explanations','Actual discriminating observations needed; circle-v-line is not ring-v-lens.','needs_origin_measurement'),
    ('R42','fragment_ambiguity alternative_arc_evidence','weak_multi_candidate','No automatic C from count or hypothesis incompleteness.','needs_image_correspondence'),
    ('R43','complete_explanation_strength scoped_opposition ABC_boundaries','object','Joint scientific routes first; do not equate no arc hit with B/C.','needs_joint_evidence'),
    ('R56','unit measurement_definition resolution_scope','all_quantities','Same-named quantities must have same measurand and method.','logical_no_cut'),
    ]
    return {rid:dict(quantities=quantities.split(),scope=scope,applicability=applicability,readiness=readiness)
            for rid,quantities,scope,applicability,readiness in rows}
