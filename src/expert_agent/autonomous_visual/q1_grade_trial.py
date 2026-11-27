"""Conservative research-only Q1 visual proposal verification, without labels."""

from .runtime import tool_result_status


VERSION = 'q1_visual_grade_trial_20261122_v2'
FIELDS = frozenset({
    'hypothesis_id', 'scope_atom_ids', 'lens_feature', 'feature_description', 'feature_evidence',
    'visual_assessment', 'ordinary_explanation', 'ordinary_comparison', 'ordinary_evidence',
    'ordinary_discriminator', 'decisive_unknowns', 'confirmation_needed',
})


def _verified_measurement(tools, evidence, scope, *, require_residual):
    """Bind every declared witness to matched controls. Keep the scope explicit."""
    supported = {}
    for ref in evidence:
        if ref not in tools:
            continue
        event = tools[ref]
        name = event['call']['function']['name']
        result = event['result']
        if name != 'foreground_dependence' or tool_result_status(result) != 'measured':
            continue
        measured_atoms = set(result['atom_ids'])
        for member in result['members']:
            atom = member['atom_id']
            controls = member['controls']
            if (atom in measured_atoms & scope and len(controls) == 2
                    and all(c['status'] == 'measured' and c['contrasts']['raw'] > 0
                            and (not require_residual or c['contrasts']['residual'] > 0) for c in controls)):
                supported[atom] = ref
    return supported if supported.keys() == scope else {}


def _has_ordinary_scope(tools, refs, scope):
    covered = set()
    for ref in refs:
        if ref in tools and tools[ref]['call']['function']['name'] in ('geometry_coverage', 'foreground_dependence', 'robustness'):
            covered.update(tools[ref]['result'].get('atom_ids', []))
    return scope <= covered


def _verified_multi_image_system(tools, hypothesis, scope):
    for event in tools.values():
        if event['call']['function']['name'] != 'system_candidates':
            continue
        result = event['result']
        candidates = list(result.get('candidates', []))
        control = result.get('same_scope_partition_control')
        if control:
            candidates.append(control['candidate'])
        for row in candidates:
            if row['system_id'] not in hypothesis.get('system_ids', []):
                continue
            image_atoms = [set(atoms) for atoms in row['image_atoms']]
            if (len(image_atoms) >= 2 and all(scope & atoms for atoms in image_atoms)
                    and len(set.union(*image_atoms)) == sum(map(len, image_atoms))):
                return True
    return False


def _has_raw_observation_lineage(refs, tools, scope):
    if 'VIS' in refs:
        return True
    return any(ref in tools and tools[ref]['call']['function']['name'] == 'foreground_dependence'
               and set(tools[ref]['result'].get('atom_ids', [])) & scope for ref in refs)


def _relevant_open_checks(analysis, scope, hypothesis):
    relevant = []
    for check_id, item in analysis.get('decision_checks', {}).items():
        if item['status'] != 'unresolved':
            continue
        args = item['arguments'] or {}
        atoms = set(args.get('atom_ids', [])) | {atom for group in args.get('groups', []) for atom in group}
        images = set(args.get('image_ids', []))
        if (not atoms and not images) or atoms & scope or images & set(hypothesis.get('image_ids', [])):
            relevant.append(check_id)
    return relevant


def verify_proposal(analysis, proposal):
    """Check an explicit semantic proposal. This never verifies physical identity."""
    result = dict(version=VERSION, grade=None, status='unknown', evidence_verification='not_established',
                  scientific_agreement='not_adjudicated')
    if analysis['status'] != 'completed':
        return dict(result, reason='investigation_did_not_complete')
    if not isinstance(proposal, dict) or set(proposal) != FIELDS:
        return dict(result, reason='proposal_schema_invalid')
    if proposal['visual_assessment'] == 'insufficient':
        return dict(result, reason='visual_evidence_insufficient')
    texts = ('feature_description', 'ordinary_explanation', 'ordinary_discriminator')
    if any(not isinstance(proposal[key], str) or not proposal[key].strip() for key in texts):
        return dict(result, reason='feature_or_competitor_missing')
    list_fields = ('scope_atom_ids', 'feature_evidence', 'ordinary_evidence', 'decisive_unknowns')
    if any(not isinstance(proposal[key], list) or any(not isinstance(value, str) or not value.strip()
               for value in proposal[key]) for key in list_fields):
        return dict(result, reason='proposal_scope_or_refs_invalid')
    if proposal['lens_feature'] not in ('arc', 'ring', 'multiple_images', 'mixed'):
        return dict(result, reason='recognizable_lens_like_feature_missing')

    interpretations = {item['id']: item for item in analysis['final_interpretation']['interpretations']}
    hypothesis = interpretations.get(proposal['hypothesis_id']) if isinstance(proposal['hypothesis_id'], str) else None
    scope = set(proposal['scope_atom_ids'])
    if not hypothesis or not scope or not scope <= set(hypothesis['atom_ids']):
        return dict(result, reason='scope_not_bound_to_final_hypothesis')
    tools = {tool['evidence_id']: tool for event in analysis['events'] for tool in event['tools']
             if tool['returned_to_model'] and tool_result_status(tool['result']) in ('completed', 'measured')}
    if proposal['lens_feature'] == 'multiple_images' and not _verified_multi_image_system(tools, hypothesis, scope):
        return dict(result, reason='multiple_images_lack_a_verified_nonoverlapping_system')
    observations = {image['image_type'] for image in analysis['initial_images']}
    feature_evidence = set(proposal['feature_evidence'])
    ordinary_evidence = set(proposal['ordinary_evidence'])
    if ('VIS' not in observations or not (feature_evidence | ordinary_evidence) <= (observations | tools.keys())
            or not _has_raw_observation_lineage(feature_evidence, tools, scope)
            or not _has_raw_observation_lineage(ordinary_evidence, tools, scope)):
        return dict(result, reason='same_observation_or_successful_evidence_missing')
    visual, ordinary = proposal['visual_assessment'], proposal['ordinary_comparison']
    witnesses = _verified_measurement(tools, proposal['feature_evidence'], scope, require_residual=visual == 'clear')
    if not witnesses:
        return dict(result, reason='scoped_matched_raw_or_residual_measurement_missing')
    if not _has_ordinary_scope(tools, ordinary_evidence, scope):
        return dict(result, reason='ordinary_hypothesis_missing_scoped_observation_comparison')

    unknowns = proposal['decisive_unknowns']
    extra = proposal['confirmation_needed']
    open_checks = _relevant_open_checks(analysis, scope, hypothesis)
    if visual == 'clear' and ordinary == 'weaker' and not unknowns and not open_checks:
        grade, rule = 'A', 'clear_visible_feature_and_weaker_ordinary_explanation'
    elif (visual == 'probable' and ordinary == 'weaker' and unknowns
          and isinstance(extra, str) and extra.strip()):
        grade, rule = 'B', 'probable_and_specific_confirmation_needed'
    elif visual == 'lens_like' and ordinary == 'competitive':
        grade, rule = 'C', 'lens_like_feature_and_competitive_ordinary_explanation'
    else:
        return dict(result, reason='no_consistent_q1_visual_branch')
    return dict(result, grade=grade, status='graded', evidence_verification='scoped_references_and_semantic_branch_checked',
                hypothesis_id=hypothesis['id'], scope_atom_ids=sorted(scope), grade_rule=rule,
                measurement_by_atom=witnesses, open_checks=open_checks, rules=['D01', 'D11', 'D12', 'D15'])
