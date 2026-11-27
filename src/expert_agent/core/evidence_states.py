"""Configuration-scoped, non-additive evidence. No labels or grade estimator."""
from __future__ import annotations

from collections import Counter
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from .config import ReasoningConfig


class EvidenceState(str, Enum):
    STRONG_SUPPORT='STRONG_SUPPORT'
    SUPPORT='SUPPORT'
    NEUTRAL='NEUTRAL'
    MISSING='MISSING'
    TENSION='TENSION'
    STRONG_CONTRADICTION='STRONG_CONTRADICTION'


class EvidenceReliability(str, Enum):
    QUALITY_CONTROLLED='QUALITY_CONTROLLED'
    NOMINAL='NOMINAL'
    HYPOTHESIS='HYPOTHESIS'
    PROVENANCE='PROVENANCE'
    LOW_QUALITY='LOW_QUALITY'
    UNAVAILABLE='UNAVAILABLE'


class EvidenceRecord(BaseModel):
    model_config=ConfigDict(extra='forbid')
    subject_configuration: str=Field(min_length=1)
    evidence_type: str
    measurement_refs: list[str]=Field(min_length=1)
    reliability: EvidenceReliability
    state: EvidenceState
    reason_code: str
    correlation_group: str
    member_candidate_ids: list[str]=Field(default_factory=list)


def configuration_evidence_states(k, config=None):
    cfg=config or ReasoningConfig();kid=k['configuration_id'];records=[]
    def add(kind,state,reason,refs,reliability='NOMINAL',members=(),correlation=None):
        records.append(EvidenceRecord(subject_configuration=kid,evidence_type=kind,state=state,reason_code=reason,
            measurement_refs=refs,reliability=reliability,member_candidate_ids=list(members),
            correlation_group=correlation or kind).model_dump(mode='json'))
    g=k['geometry_evidence'];refs=[f'structures.{m["structure_id"]}' for m in g['members']]
    union_supported=any(c['chain_level_geometry_support']=='supported' for c in g.get('chain_level_evidence',[]))
    if union_supported:
        add('geometry','STRONG_SUPPORT','measured_union_curvature_existing_chain_acceptance_not_lens_proof',refs)
    elif g['tangential_member_count'] or k['configuration_type'] in {'compact_multiple','cross_quad'}:
        add('geometry','SUPPORT','member_local_geometric_hypothesis_supported_not_lens_proof',refs)
    else:add('geometry','NEUTRAL','measured_structure_no_specific_tangential_pattern',refs)
    values=[m['integrated_snr'] for m in g['members']]
    add('signal','STRONG_SUPPORT' if all(v>=cfg.candidate_grade_clear_snr for v in values) else 'SUPPORT',
        'nominal_aperture_signal_existing_clear_definition' if all(v>=cfg.candidate_grade_clear_snr for v in values) else 'nominal_measured_aperture_signal',
        [r+'.integrated_snr' for r in refs],correlation='primary_pixels_geometry_signal_survival')
    for o in k['observability_evidence']['members']:
        ref=f'structures.{o["structure_id"]}'
        quality=o.get('control_quality','control_unavailable')
        if quality!='control_valid':
            add('visibility','MISSING',quality,[ref+'.input_radial_control_coverage',ref+'.input_radial_contrast_snr'],
                'LOW_QUALITY' if quality=='control_low_coverage' else 'UNAVAILABLE')
        elif o['status']=='input_visible':add('visibility','SUPPORT','valid_local_controls_input_visible',[ref+'.input_radial_contrast_snr'])
        elif o['status']=='input_visible_but_broad_relative_to_psf':add('visibility','TENSION','input_visible_broad_relative_to_psf_existing_definition',[ref+'.radial_width_psf'])
        else:add('visibility','TENSION','valid_controls_marginal_or_negative_input_response',[ref+'.input_radial_contrast_snr'])
        add('width','NEUTRAL' if o['width_psf'] is not None else 'MISSING',
            'measured_psf_normalized_thickness_descriptive' if o['width_psf'] is not None else 'psf_normalized_thickness_unavailable',
            [ref+'.radial_width_psf'],'NOMINAL' if o['width_psf'] is not None else 'UNAVAILABLE')
    identity=k['identity_evidence']
    add('identity','TENSION' if identity['ambiguity_count'] else 'SUPPORT' if k['same_source_hypothesis'] else 'NEUTRAL',
        'fragment_or_image_identity_unresolved' if identity['ambiguity_count'] else 'automatic_physical_group_hypothesis_not_verified' if k['same_source_hypothesis'] else 'single_structure_no_multiple_image_claim',
        [f'configurations.{kid}.physical_image_groups'],'HYPOTHESIS')
    group_by_candidate={}
    for group in k['physical_image_groups']:
        for cid in group.get('member_candidate_ids',[]):group_by_candidate.setdefault(cid,set()).add(group['id'])
    family=k.get('source_relationship',{})
    common=bool(family.get('status')=='proposed_common_source' and family.get('source_family_id'))
    colour=k['colour_evidence']
    if not colour['pairs']:
        add('colour','MISSING','no_reliable_independent_same_source_colour_pair',
            ['supplementary_diagnostics.multiband.relationship_audit.component_pairs'],'UNAVAILABLE')
    for pair in colour['pairs']:
        a,b=pair['first'],pair['second'];ga,gb=group_by_candidate.get(a,set()),group_by_candidate.get(b,set())
        local={a,b}.issubset(k['member_candidate_ids'])
        distinct=len(ga)==len(gb)==1 and ga.isdisjoint(gb)
        reliable=(pair.get('evidence_tier')=='high_confidence' and pair.get('reliable_common_band_count') is not None
            and pair['reliable_common_band_count']>0)
        ref=f'supplementary_diagnostics.multiband.relationship_audit.component_pairs[{a},{b}]'
        correlation='colour_physical_pair:'+':'.join(sorted(ga|gb))
        if not (local and common and distinct):
            add('colour','MISSING','same_source_or_distinct_physical_image_relationship_not_established',[ref],'UNAVAILABLE',[a,b],correlation)
        elif not reliable or pair['status']=='unknown':
            add('colour','MISSING','colour_unavailable_or_weak_quality_no_contradiction',[ref],'LOW_QUALITY' if pair.get('evidence_tier') else 'UNAVAILABLE',[a,b],correlation)
        elif pair['status']=='strongly_inconsistent':
            add('colour','STRONG_CONTRADICTION','reliable_configuration_local_same_source_different_images_strong_colour_conflict',
                [ref],'QUALITY_CONTROLLED',[a,b],correlation)
        elif pair['status']=='consistent_with_achromatic_scaling':
            add('colour','SUPPORT','reliable_local_colour_consistency_not_unique_to_lensing',[ref],'QUALITY_CONTROLLED',[a,b],correlation)
        else:add('colour','NEUTRAL','reliable_colour_relation_inconclusive',[ref],'QUALITY_CONTROLLED',[a,b],correlation)
    comp=k['comparison_evidence']
    if not comp['available'] or any(m['comparison_integrated_snr'] is None for m in comp['members']):
        add('comparison','MISSING','comparison_model_response_unavailable',[r+'.comparison_integrated_snr' for r in refs],'UNAVAILABLE')
    elif comp['all_members_signed_conflict']:
        add('comparison','TENSION','signed_same_exposure_model_sensitivity_not_independent_contradiction',[r+'.comparison_integrated_snr' for r in refs])
    elif comp['positive_member_count']:
        add('comparison','SUPPORT','member_local_same_exposure_model_response',[r+'.comparison_integrated_snr' for r in refs])
    else:add('comparison','NEUTRAL','comparison_response_not_decisive',[r+'.comparison_integrated_snr' for r in refs])
    if g.get('member_provenance_cautions'):
        add('member_provenance','NEUTRAL','member_cautions_preserved_not_automatic_union_contradiction',
            [f'configurations.{kid}.geometry_evidence.member_provenance_cautions'],'PROVENANCE')
    strong=[r for r in records if r['state']=='STRONG_CONTRADICTION']
    return {'records':records,'state_counts':dict(Counter(r['state'] for r in records)),
        'high_confidence_guard':{'configuration_id':kid,'high_confidence_allowed':not strong,
            'constraint':'reliable_configuration_local_strong_contradiction_only' if strong else None,
            'reason_codes':[r['reason_code'] for r in strong],'object_wide_cap':False,
            'supports_cannot_average_away_contradiction':True},'numeric_evidence_average':None}


def attach_evidence_states(payload,config=None):
    for k in payload['configurations']:k['evidence_states']=configuration_evidence_states(k,config)
    payload['evidence_state_contract']={'version':'configuration_evidence_states_v1','states':[s.value for s in EvidenceState],
        'MISSING_is_contradiction':False,'geometry_and_signal_are_correlated':True,
        'object_grade_from_max_K':False,'object_cap_from_any_K_conflict':False,'official_grade_emitted':False}
    return payload
