"""Separate measured facts, applicability, calibration and physical identity.

Experimental pattern failures are not missing observations or ABC decisions.
"""
from copy import deepcopy
import math


def numeric(v):return type(v) in (int,float) and math.isfinite(v)


def condition_status(values,fields,profile,directions,*,applicable=True,reason=None):
    missing=[k for k in fields if not numeric(values.get(k))]
    observed='measured' if not missing else 'partially_measured' if len(missing)<len(fields) else 'unmeasured'
    fitted=profile.get('fit_status')=='fitted' and all(k in profile.get('thresholds',{}) for k in fields)
    failed=[]
    if not applicable:state='not_applicable'
    elif missing or not fitted:state='not_evaluable'
    else:
        failed=[k for k in fields if directions[k]*values[k]<directions[k]*profile['thresholds'][k]]
        state='not_met' if failed else 'met'
    return dict(observation_status=observed,applicability_status='applicable' if applicable else 'not_applicable',
        calibration_status='experimental_candidate_not_ABC_standard' if fitted else 'not_calibrated',condition_status=state,
        missing_measurements=missing,unmet_conditions=failed,values={k:values.get(k) for k in fields},parameters=deepcopy(profile.get('thresholds',{})),
        automatic_grade_consequence=None,scope_reason=reason,physical_identity_status='hypothesis_unconfirmed')


def source_colour_scope(source_groups,units):
    pairs=[(a,b) for group in source_groups for i,a in enumerate(group) for b in group[i+1:]]
    foreground={}
    for group in source_groups:
        for uid in group:
            u=units.get(uid,{})
            c=u.get('foreground_colour',{})
            applicable=u.get('colour_applicable') is True
            known=applicable and numeric(c.get('distinct_contrast'))
            foreground[uid]=dict(status='measured_conditional' if known else 'not_measured_in_applicable_template_scope',comparison='candidate_vs_foreground_template',values=deepcopy(c),
                template_applicable=applicable,same_background_source_consequence=None,lens_identity_consequence=None,
                limitation='Conditional template contrast and stated covariance/sensitivity only; not isolated true-source colour, not proof of lensing or image identity.')
    return dict(within_source_pairs_status='pair_test_required' if pairs else 'not_applicable',within_source_pairs=[list(p) for p in pairs],
        source_vs_foreground=foreground,scientific_scope='Same-source pair compatibility and candidate-vs-foreground colour are different questions; neither certifies physical identity.')


def complete_observation_input(scene,geometry):
    originals={r['id']:r for r in geometry['regions']};locals_by={}
    for local in geometry.get('local_observations',[]):locals_by.setdefault(local['region_id'],[]).append(local)
    observations=[]
    for o in scene['observations']:
        r=originals[o['id']];item=deepcopy(o)
        item.update(region_centroid_relative_xy=r.get('centroid_relative_xy'),region_radius_psf=r['radius_px']/geometry['psf_width_px'] if numeric(r.get('radius_px')) else None,
            region_azimuth_deg=r.get('position_angle_deg'),whole_arc_measurement_applicable=o['role']!='T',
            local_records_available=len(locals_by.get(o['id'],[])),identity_status='unconfirmed_observed_region_not_a_physical_image',
            coordinate_scope='Saved region/mask centroid, not a certified galaxy/source centre')
        observations.append(item)
    units=[]
    for u in scene['units']:
        item={k:deepcopy(u.get(k)) for k in ('id','input_members','role','centroid_relative_xy','shape','native_residual_snr','conditional_snr','surface_signal','radius_psf','colour_applicable')}
        item['source_vs_foreground_colour']=source_colour_scope([[u['id']]],{u['id']:u})['source_vs_foreground'][u['id']]
        item['local_ordinary_comparison_losses']={k:u.get('losses',{}).get(k) for k in ('arc','line','ring','point','foreground')}
        item['identity_status']='proposed_observed_unit_not_confirmed_image_or_source';units.append(item)
    return dict(observations=observations,units=units,local_observation_count=scene['local_observation_count'],
        local_query_available_for=[uid for uid,items in locals_by.items() if items],
        status_contract=dict(measured='数值已有，不等于透镜成立',not_met='数值未满足某组实验条件，不等于只能判B/C',not_applicable='本解释没有这项主张，不当作缺测',not_calibrated='参数/规则还未建立，不是观测没有值',unmeasured='相应测量尚缺或算子未能取得有效量',hypothesis_unconfirmed='物理身份未确认，可与正面条件证据并存'),
        identity_status='hypothesis_unconfirmed',automatic_ABC=None)
