"""Outcome-blind engineering candidates for the first ontology instance graphs."""
import hashlib
import json
import math
from pathlib import Path
import re

from .numeric_scene_contract import assert_blind


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load_selection_policy():
    path = Path(__file__).resolve().parents[1]/'models/ordinary_graph_selection_v1.json'
    policy = json.loads(path.read_text(encoding='utf-8'))
    if (policy['version'] != 'ordinary_graph_selection_20261029_v1' or
            policy['excluded_difficult_orders'] != [1,3,13,42,50,71] or
            policy['selection_uses_signal_sign_or_grade'] is not False or
            policy['rank'] != ['region_count','measurement_count','processing_relation_count','exposure_digest'] or
            policy['roles'] != ['simple','with_T','with_W']):
        raise ValueError('Unsupported ordinary-case selection policy')
    required_true = ('registered_before_full100_scan','foreground_global_pass_required',
        'all_regions_require_local_measurement','all_apertures_require_measured_finite_contrast_and_positive_nominal_noise',
        'positions_require_original_domain','distinct_exposure_groups')
    if (any(policy.get(k) is not True for k in required_true) or
            policy.get('core_residual_unreliable_allowed') is not False or
            type(policy.get('minimum_body_regions')) is not int or policy['minimum_body_regions']!=1 or
            type(policy.get('minimum_local_measurements')) is not int or policy['minimum_local_measurements']!=2 or
            policy.get('empirical_lens_threshold') is not False):
        raise ValueError('Selection criteria differ from the registered v1 contract')
    return policy


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def candidate_metrics(scene: dict) -> dict:
    """No sign, significance, colour agreement or classification enters rank."""
    assert_blind(scene)
    units, measurements = scene['units'], scene['measurements']
    roles = {'observed_body':'B','weak_proposal':'W','uncertain_support':'T'}
    classes = {k:sum(u['node_role']==v for u in units.values()) for v,k in roles.items()}
    reasons = []
    fg = scene['foreground_context']
    if fg.get('global_pass') is not True: reasons.append('global_foreground_quality_not_passed')
    if fg.get('core_residual_unreliable') is not False: reasons.append('core_residual_quality_not_clear')
    if classes['B'] < 1: reasons.append('no_retained_body')
    if len(measurements) < 2: reasons.append('fewer_than_two_positions')
    seen = [mid for u in units.values() for mid in u['measurement_ids']]
    if any(not u['measurement_ids'] for u in units.values()): reasons.append('region_without_position')
    if (len(seen)!=len(set(seen)) or set(seen)!=set(measurements) or
        any(mid not in measurements or measurements[mid]['unit_id']!=uid for uid,u in units.items() for mid in u['measurement_ids'])):
        reasons.append('incomplete_parent_binding')
    domain = scene['source_contract'].get('valid_analysis_domain_relative_xyxy')
    valid_domain = isinstance(domain,list) and len(domain)==4 and all(_number(v) for v in domain) and domain[0]<domain[2] and domain[1]<domain[3]
    if not valid_domain: reasons.append('no_bound_analysis_domain')
    measured = 0
    for m in measurements.values():
        aperture = m['aperture']
        if (aperture.get('status')=='measured' and all(_number(aperture.get(k)) for k in
            ('raw_contrast','foreground_contrast','residual_contrast','nominal_diagonal_noise')) and aperture['nominal_diagonal_noise']>0):
            measured += 1
        xy = m['relative_xy']
        if (not isinstance(xy,list) or len(xy)!=2 or not all(_number(v) for v in xy) or
                valid_domain and not (domain[0]<=xy[0]<domain[2] and domain[1]<=xy[1]<domain[3])):
            reasons.append('position_outside_original_domain')
    if measured != len(measurements): reasons.append('incomplete_finite_apertures')
    return dict(eligible=not reasons, reasons=sorted(set(reasons)), classes=classes,
        region_count=len(units), measurement_count=len(measurements),
        measured_apertures=measured, processing_relation_count=len(scene['relations']),
        source_preservation_validated=fg.get('source_preservation_validated') is True)


def select_ordinary_candidates(records: list[dict], policy: dict) -> dict:
    if policy != load_selection_policy(): raise ValueError('Selection must use the registered policy')
    audit, seen_ids, seen_orders = [], set(), set()
    for record in records:
        if set(record) != {'scene_id','order','exposure_group','source_digest','scene'}:
            raise ValueError('Only outcome-blind record fields allowed')
        sid, order, scene = record['scene_id'], record['order'], record['scene']
        if (not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',sid) or
                type(order) is not int or not 1<=order<=100 or sid in seen_ids or order in seen_orders):
            raise ValueError('Invalid or duplicate selection record')
        seen_ids.add(sid); seen_orders.add(order)
        if digest(scene)!=record['source_digest'] or record['exposure_group']!=scene['source_contract']['exposure_group']:
            raise ValueError('Selection source/context drift')
        metrics = candidate_metrics(scene)
        if order in policy['excluded_difficult_orders']:
            metrics['eligible']=False;metrics['reasons']=sorted(set(metrics['reasons']+['reserved_difficult_case']))
        audit.append(dict(scene_id=sid, order=order, source_digest=record['source_digest'],
            exposure_digest=hashlib.sha256(record['exposure_group'].encode()).hexdigest(), **metrics))
    # Equal rank/exposure duplicates need a canonical representative, otherwise
    # input iteration order could choose a different copy of the same exposure.
    rank = lambda r: tuple(r[k] for k in policy['rank']) + (r['scene_id'],)
    eligible = sorted((r for r in audit if r['eligible']), key=rank)
    selected, used_exposures, used_ids, unfilled = [], set(), set(), {}
    for role in policy['roles']:
        choices = [r for r in eligible if r['scene_id'] not in used_ids and r['exposure_digest'] not in used_exposures and
                   (role=='simple' or r['classes'][role[-1]]>0)]
        if not choices:
            unfilled[role]='no_distinct_eligible_case_for_registered_role'
            continue
        row = choices[0]
        selected.append(dict(role=role, **row)); used_ids.add(row['scene_id']);used_exposures.add(row['exposure_digest'])
    return dict(policy_version=policy['version'], selection_kind=policy['classification'],
        eligible_count=len(eligible), scanned_count=len(audit), selected=selected,
        unfilled_roles=unfilled, audit=sorted(audit,key=lambda r:r['order']),
        uses_grades=False, uses_rule_outcomes=False, visual_ordinary_confirmed=False)
