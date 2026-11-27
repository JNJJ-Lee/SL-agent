"""Target-free numeric export. IDs are join keys, never predictors.

Object summaries describe a hypothesis set; they do not vote on individual K.
Top-three summaries use completeness then stable display order, not scores.
"""
from __future__ import annotations

from collections import Counter
import math
import statistics

STATES = ('STRONG_SUPPORT', 'SUPPORT', 'NEUTRAL', 'MISSING', 'TENSION', 'STRONG_CONTRADICTION')
TYPES = ('annular_or_partial_ring', 'cross_quad', 'cusp', 'distributed', 'fold',
         'opposed_double', 'radial_tangential', 'single_image', 'tangential_arc')
GEOMETRY_FIELDS = ('integrated_snr', 'threshold_survival_fraction', 'angular_extent_deg',
                   'angular_occupied_deg', 'local_tangential_fraction', 'radial_width_px', 'radial_width_psf')
VISIBILITY_FIELDS = ('contrast_snr', 'positive_fraction', 'control_coverage')
TOP_POLICY = 'missing_state_count_then_configuration_type_then_member_ids_v1_no_primary_no_grade_selection'


def finite(value):
    return float(value) if isinstance(value, (float, int)) and math.isfinite(value) else None


def moments(row, name, values):
    values = [v for x in values if (v := finite(x)) is not None]
    row.update({name+'_min': min(values) if values else None,
                name+'_median': statistics.median(values) if values else None,
                name+'_max': max(values) if values else None})


def configuration_features(k):
    g, o, c, i, b = (k[name] for name in ('geometry_evidence', 'observability_evidence',
                                         'colour_evidence', 'identity_evidence', 'comparison_evidence'))
    records = k['evidence_states']['records']
    counts = Counter(r['state'] for r in records)
    row = dict(member_structure_count=len(k['member_structure_ids']), member_candidate_count=len(k['member_candidate_ids']),
               physical_image_group_count=len(k['physical_image_groups']), chain_count=len(i['chain_structure_ids']),
               union_geometry_supported_count=sum(x['chain_level_geometry_support']=='supported' for x in g.get('chain_level_evidence', [])),
               coverage_deg=finite(g['coverage_deg']), radius_cv=finite(g['radius_cv']),
               tangential_member_count=g['tangential_member_count'], identity_ambiguity_count=i['ambiguity_count'],
               colour_available=int(c['available']), colour_eligible_pair_count=c['eligible_pair_count'],
               colour_reliable_pair_count=c['reliable_pair_count'], colour_consistent_pair_count=c['reliable_consistent_pair_count'],
               colour_reliable_physical_pair_count=len({r['correlation_group'] for r in records if r['evidence_type']=='colour' and r['state'] in {'SUPPORT','STRONG_CONTRADICTION'}}),
               comparison_available=int(b['available']), comparison_positive_member_count=b['positive_member_count'],
               comparison_signed_conflict=int(b['all_members_signed_conflict']),
               high_confidence_guard_blocked=int(not k['evidence_states']['high_confidence_guard']['high_confidence_allowed']))
    for kind in TYPES: row['type_'+kind] = int(k['configuration_type']==kind)
    for state in STATES: row['state_'+state] = counts[state]
    for name in GEOMETRY_FIELDS: moments(row, name, [m[name] for m in g['members']])
    for name in VISIBILITY_FIELDS: moments(row, name, [m[name] for m in o['members']])
    moments(row, 'comparison_snr', [m['comparison_integrated_snr'] for m in b['members']])
    for quality in ('control_valid','control_low_coverage','control_unavailable'):
        row[quality+'_count'] = sum(m['control_quality']==quality for m in o['members'])
    for status in ('indistinguishable_from_foreground','inconclusive','different_from_foreground'):
        row['foreground_colour_'+status+'_count'] = sum(m.get('status')==status for m in c['candidate_vs_foreground'])
    row['member_caution_count'] = sum(bool(flags) for members in g.get('member_provenance_cautions', {}).values() for flags in members.values())
    return row


def feature_tables(document, payload):
    """Only named measured fields are read; no recursive flattening or metadata."""
    q = document['data_quality']; supp = document['supplementary_diagnostics']
    psf = finite(supp.get('psf_fwhm_px'))
    row = {name: finite(q[name]) for name in ('finite_fraction', 'background_median', 'background_rms', 'residual_median', 'residual_robust_rms')}
    row.update(processing_usable=int(q['usable']), supplied_rms=int(q['supplied_rms']), foreground_model_success=int(q['model_success']),
               psf_available=int(psf is not None), psf_fwhm_px=psf,
               canonical_structure_count=len(document['structures']), chain_count=len(document['arc_chains']),
               candidate_count=len(document['model_candidates']), measurement_available=int(bool(document['structures'])),
               comparison_available=int(bool((document.get('foreground_model_comparison') or {}).get('comparison_success'))))
    configs = payload['configurations']; per_k = [configuration_features(k) for k in configs]
    summary = payload['configuration_set_summary']
    for name in ('total_K_count','evidence_complete_K_count','strong_K_count','weak_K_count',
                 'duplicated_member_set_count','duplicate_K_count','member_overlap_pair_count','total_K_pair_count','mean_member_overlap_jaccard'):
        row['set_'+name] = finite(summary[name])
    for kind in TYPES: row['set_type_'+kind+'_count'] = sum(k['configuration_type']==kind for k in configs)
    for state in STATES: row['set_state_'+state+'_count'] = sum(x['state_'+state] for x in per_k)
    row['set_strong_contradiction_K_count'] = sum(x['state_STRONG_CONTRADICTION']>0 for x in per_k)
    row['set_missing_K_count'] = sum(x['state_MISSING']>0 for x in per_k)
    order = sorted(range(len(configs)), key=lambda j:(per_k[j]['state_MISSING'], configs[j]['configuration_type'], tuple(configs[j]['member_structure_ids'])))
    # Get the schema even for objects with no configurations. This template is
    # constructed from the same declared field lists, never from observations.
    keys = configuration_feature_names()
    refs = {}
    for rank in range(3):
        values = per_k[order[rank]] if rank<len(order) else {}
        refs['top'+str(rank+1)] = configs[order[rank]]['configuration_id'] if rank<len(order) else None
        for key in keys: row[f'top{rank+1}_'+key] = values.get(key)
    return row, per_k, refs


def configuration_feature_names():
    base = ('member_structure_count member_candidate_count physical_image_group_count chain_count union_geometry_supported_count coverage_deg radius_cv tangential_member_count identity_ambiguity_count colour_available colour_eligible_pair_count colour_reliable_pair_count colour_consistent_pair_count colour_reliable_physical_pair_count comparison_available comparison_positive_member_count comparison_signed_conflict high_confidence_guard_blocked member_caution_count').split()
    base += ['type_'+x for x in TYPES]+['state_'+x for x in STATES]
    base += [name+'_'+stat for name in (*GEOMETRY_FIELDS, *VISIBILITY_FIELDS, 'comparison_snr') for stat in ('min','median','max')]
    base += [q+'_count' for q in ('control_valid','control_low_coverage','control_unavailable')]
    base += ['foreground_colour_'+s+'_count' for s in ('indistinguishable_from_foreground','inconclusive','different_from_foreground')]
    return base


def feature_provenance():
    return {'schema':'v2_expert_grade_features_v1','object_sources':{'quality':'canonical_observation.data_quality',
        'psf':'canonical_observation.supplementary_diagnostics.psf_fwhm_px',
        'counts':'canonical_observation.structures/arc_chains/model_candidates',
        'configuration_set':'v2_configuration_local_path.configuration_set_summary',
        'top':'configuration evidence: '+TOP_POLICY},
        'configuration_sources':{'geometry':'geometry_evidence.members', 'visibility':'observability_evidence.members',
            'colour':'colour_evidence + evidence_states.records', 'identity':'identity_evidence',
            'comparison':'comparison_evidence', 'states':'evidence_states.records'},
        'forbidden_predictors':['targets','catalogue metadata','paths','IDs','history predictions','human annotations','free text','lens modelling'],
        'missing_values':'null/blank; training-fold-only imputation with missing indicators',
        'no_max_K_grade':True,'no_object_cap_from_any_K':True,'top_summary_policy':TOP_POLICY}
