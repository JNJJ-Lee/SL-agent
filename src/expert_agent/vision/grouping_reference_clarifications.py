"""Versioned human-reference corrections, for supervision/evaluation ONLY.

Never import a case's answers into proposal inference. These two object IDs
identify user-approved annotation amendments, not scientific object overrides.
Same observed ring structure is not a physical same-source certification.
"""
from copy import deepcopy
import hashlib
import json

VERSION = 'grouping_user_clarifications_20261102_v1'
SPECS = {
    '102021008_NEG569571426487440793': dict(
        observation='9666080e32855a756301841b24108540661b3c02cc7c9d46817f702e764f3feb',
        groups=[['P3.S1'], ['P4.S1']]),
    '102041657_NEG529209996299100136': dict(
        observation='6360c78476e0cf1e472e148cd87ba35e84298525bda65a7f49f86ff4829d37c1',
        groups=[['P2.S1', 'P2.S2'], ['P1.S1'], ['P3.S1', 'P4.S1']]),
}


def canonical(images):
    return tuple(sorted(tuple(sorted(g)) for g in images))


def signature():
    return hashlib.sha256(json.dumps(dict(version=VERSION, specs=SPECS), sort_keys=True).encode()).hexdigest()


def apply_clarifications(reference):
    result = deepcopy(reference)
    spec = SPECS.get(reference.get('case_id'))
    if spec is None:
        return result
    if reference['binding']['observation_sha256'] != spec['observation']:
        raise ValueError('Clarification source observation changed; review amendment before reuse')
    if 'clarification' in result:
        if result['clarification'].get('signature') != signature():
            raise ValueError('Clarification version changed')
        return result
    expected = {tuple(g) for g in canonical(spec['groups'])}
    groups = result['fragments']['image_groups']
    selected = [g for g in groups if tuple(sorted(g['atoms'])) in expected]
    if canonical(g['atoms'] for g in selected) != canonical(spec['groups']):
        raise ValueError('Clarification source grouping changed')
    old_ids = {g['id'] for g in selected}
    merged_id = selected[0]['id']
    merged_atoms = sorted(a for g in selected for a in g['atoms'])
    result['fragments']['image_groups'] = [
        dict(id=merged_id, atoms=merged_atoms) if g['id'] == merged_id else g
        for g in groups if g['id'] == merged_id or g['id'] not in old_ids]
    for system in result['systems']['accepted']:
        affected = old_ids.intersection(system['images'])
        if affected and affected != old_ids:
            raise ValueError('Clarification source system only uses part of amended ring')
        if affected:
            system['images'] = [i for i in system['images'] if i not in old_ids] + [merged_id]
    result['clarification'] = dict(version=VERSION, signature=signature(),
                                  original_groups=deepcopy(selected),
                                  amendment='same_observed_ring_segments',
                                  physical_same_source_confirmed=False)
    return result


def targets(reference):
    groups = {g['id']: g['atoms'] for g in reference['fragments']['image_groups']}
    return [canonical(groups[i] for i in h['images']) for h in reference['systems']['accepted']]


def score_candidate(images, reference):
    images = canonical(images)
    atoms = [a for g in images for a in g]
    if len(set(atoms)) != len(atoms):
        raise ValueError('An atom cannot occur twice in a candidate')
    if not images or any(not g for g in images):
        raise ValueError('Nonempty observed candidate groups required')
    expected = targets(reference)
    if not expected:
        return dict(membership='not_scorable', partition='not_scorable',
                    complete_shape=False, training_priority=None)
    records = []
    used = set(atoms)
    for target in expected:
        wanted = {a for g in target for a in g}
        if not used <= wanted:
            records.append(dict(membership='incompatible', partition='not_assigned',
                                complete_shape=False, training_priority=0))
            continue
        membership = 'complete' if used == wanted else 'compatible_partial'
        if images == target:
            partition, complete, priority = 'complete', True, 2
        elif all(g in target for g in images):
            partition, complete, priority = 'complete_for_members', False, 1
        elif all(any(set(g) <= set(t) for t in target) for g in images):
            partition, complete, priority = 'fragmented_reference_structure', False, 1
        else:
            partition, complete, priority = 'conflicting_merge', False, 0
        records.append(dict(membership=membership, partition=partition,
                            complete_shape=complete, training_priority=priority))
    return max(records, key=lambda r: (r['training_priority'], r['membership'] == 'complete'))
