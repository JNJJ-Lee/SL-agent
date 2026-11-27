"""Training-subset score averaging, never scientific-evidence replication."""
import numpy as np
from . import coherent_hypothesis_calibration as base

VERSION='same_hypothesis_subagged_calibration_v1'


def aggregate_scored(parts):
    if not parts:return []
    by=[{h['id']:h for h in p} for p in parts];result=[]
    for uid in sorted(set().union(*(set(p) for p in by))):
        entries=[p.get(uid) for p in by];first=next(h for h in entries if h is not None)
        if any(h is not None and h['members']!=first['members'] for h in entries):raise ValueError('Hypothesis membership drift between submodels')
        candidate=float(np.mean([h['candidate'] if h is not None else 0. for h in entries]))
        supported=any(h is not None and h['strong'] is not None for h in entries)
        strong=float(np.mean([h['strong'] if h is not None and h['strong'] is not None else 0. for h in entries])) if supported else None
        result.append(dict(**{k:v for k,v in first.items() if k not in ('candidate','strong','physical_identity_confirmed')},candidate=candidate,strong=strong,submodel_count=len(parts),
            ensemble_components=entries,evidence_component_scope='Displayed individual contributions are submodel0 diagnostics, not additive explanations of the averaged normalized score. Full components retained.',
            physical_identity_confirmed=False))
    return result


def score(row,profile):
    return aggregate_scored([base.scored_hypotheses(row,base.encode(row,p['reference']),p) for p in profile['models']])


def predict(row,profile):
    scored=score(row,profile);decision=base.decide_scored(scored,profile['cuts']);chosen=decision.get('selected_scores',{})
    return dict(**decision,candidate=chosen.get('candidate_evidence'),strong=chosen.get('strong_evidence'),A_cut=profile['cuts']['A_cut'],C_cut=profile['cuts']['C_cut'],
        observation_count=len(row['observation_ids']),T_observations=row['T_observations'],local_observations=row['local_observations'],
        untouched_observation_ids=[uid for uid in row['observation_ids'] if uid not in decision['selected_members']],intersecting_input_region_ids=decision['selected_members'],
        input_region_scope='Membership only intersects a proposed footprint, not confirmed identity.',known_limits=row['known_limits'],physical_identities_confirmed=False)
