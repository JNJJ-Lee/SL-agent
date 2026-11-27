"""Formal V2 evidence path, independent of the legacy grader and target tables."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from .config import ReasoningConfig
from ..agents.configuration_local import build_configuration_local_evidence
from ..agents.evidence_preparation import prepare_evidence


def configuration_set_summary(configurations, cfg):
    member_sets=[frozenset(k['member_structure_ids']) for k in configurations]
    duplicates=Counter(member_sets)
    pair_count=overlap_count=0
    overlap_sum=0.
    for a,b in combinations(member_sets,2):
        value=len(a&b)/len(a|b)
        pair_count+=1;overlap_count+=int(value>0);overlap_sum+=value
    # These are measurement-quality descriptors, not grades/score votes.
    strong=[]
    for k in configurations:
        g=k['geometry_evidence']; members=g['members']
        strong.append(bool(members and all(s['integrated_snr'] >= cfg.candidate_grade_clear_snr for s in members)
            and g['tangential_member_count']==len(members)
            and g['radius_cv'] is not None and g['radius_cv']<=cfg.common_radius_cv_max))
    return {'total_K_count':len(configurations),'type_counts':dict(sorted(Counter(k['configuration_type'] for k in configurations).items())),
            'evidence_complete_K_count':sum(not k['missing_evidence'] for k in configurations),
            'strong_K_count':sum(strong),'weak_K_count':len(configurations)-sum(strong),
            'contradictory_K_count':sum(bool(k['contradictions']) for k in configurations),
            'duplicated_member_set_count':sum(n>1 for n in duplicates.values()),
            'duplicate_K_count':sum(n-1 for n in duplicates.values()),
            'member_overlap_pair_count':overlap_count,'total_K_pair_count':pair_count,
            'mean_member_overlap_jaccard':overlap_sum/pair_count if pair_count else None,
            'strong_weak_definition':'existing nominal clear SNR, tangential compatibility and radius CV; descriptive only',
            'selection_policy':'all_K_retained_type_then_member_id_display_order_no_max_grade_selection',
            'primary_configuration_id':None,'object_grade_from_max_K':False}


def build_v2_evidence_path(source, config=None):
    cfg=config or ReasoningConfig()
    canonical,preparation=prepare_evidence(source,cfg)
    payload=build_configuration_local_evidence(canonical,cfg,v2_semantics=True)
    payload.update(policy='v2_configuration_local_path_v1',used_for_reasoning=True,used_for_grading=False,
                   evidence_role='formal_v2_evidence_input_not_legacy_shadow',
                   configuration_set_summary=configuration_set_summary(payload['configurations'],cfg),
                   decision_status='direct_catalogue_ABC_target_no_object_grade_from_K_max',
                   official_target='catalogue_grade',expert_score_role='auxiliary_analysis_only',
                   consumed_global_grading_statistics=[],
                   quality_context={'usable':canonical.data_quality.usable,'finite_fraction':canonical.data_quality.finite_fraction,
                                    'foreground_model_success':canonical.data_quality.model_success},
                   canonical_structure_ids=[s.id for s in canonical.structures],
                   measurement_source_sha256=preparation['source_observation_sha256'])
    payload['limitations']=["Geometric hypotheses do not confirm lens truth or source identity.",
                           "All configurations retained; no max-over-K grading or target-driven primary selection.",
                           "Image quality/PSF and control contamination exclusion are shared measurement context, not external member votes."]
    from .evidence_states import attach_evidence_states
    from .gradability import GradabilityContract
    payload=attach_evidence_states(payload,cfg)
    payload['gradability']=GradabilityContract(cfg).evaluate(canonical,payload).to_dict()
    return payload


class V2EvidenceWorkflow:
    def __init__(self,config=None): self.config=config or ReasoningConfig()

    def run(self,source):
        return build_v2_evidence_path(source,self.config)
