"""Scientific meanings and minimal ontology, independent of any case sample.

This module checks definition/type/application contracts. It is neither a pixel
measurement engine, a complete case-graph binder, nor a calibrated classifier.
"""
import json
from pathlib import Path
import re


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _nonempty_strings(value):
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) and v.strip() for v in value)


def load_foundation() -> dict:
    path = Path(__file__).resolve().parents[1]/'models/scientific_foundation_v1.json'
    value = json.loads(path.read_text(encoding='utf-8'))
    validate_foundation(value)
    return value


def validate_foundation(foundation: dict) -> dict:
    """Reject incomplete definitions and unsafe v1 semantic-policy changes."""
    f = foundation
    _require(isinstance(f, dict) and f.get('version') == 'scientific_foundation_20261029_v1',
             'Unsupported scientific foundation version')
    _require(f.get('status') == 'semantic_foundation_not_calibrated_classifier', 'Invalid foundation status')
    _require(f.get('parameter_policy', {}).get('active_empirical_values') == {},
             'This foundation does not activate empirical cuts or grades')
    policy = f.get('sample_policy', {})
    _require(policy.get('foundation_is_sample_independent') is True and
             policy.get('graph_bootstrap') == 'ordinary_cases_later' and
             policy.get('select_by_grade_or_rule_agreement') is False,
             'Foundation must be sample-independent; ordinary-case graphs come later')
    sources, rules = f.get('sources'), f.get('rules')
    ontology = f.get('ontology', {})
    _require(isinstance(ontology, dict), 'Ontology definition must be an object')
    terms, relations = ontology.get('terms'), ontology.get('relations')
    _require(isinstance(sources, dict) and bool(sources), 'Scientific sources required')
    _require(isinstance(rules, dict) and bool(rules), 'Scientific rule cards required')
    _require(isinstance(terms, dict) and bool(terms) and isinstance(relations, dict) and bool(relations),
             'Ontology terms and relations required')
    for source in sources.values():
        _require(isinstance(source, dict) and all(isinstance(source.get(k), str) and source[k].strip()
                 for k in ('kind', 'title', 'locator', 'supports')), 'Incomplete scientific source')
    epistemic = {'observed_record', 'computed_record', 'hypothesis', 'interpretation', 'definition', 'process_record'}
    for key, term in terms.items():
        _require(term.get('id') == key and isinstance(term.get('definition'), str) and
                 term['definition'].strip() and term.get('epistemic_kind') in epistemic,
                 'Incomplete ontology term')
        if key.endswith('Hypothesis') or key == 'AlternativeExplanation':
            _require(term['epistemic_kind'] == 'hypothesis', 'Hypothesis cannot be an observed physical fact')
    relation_modes = {'observed_relation', 'hypothesis', 'interpretation', 'definition', 'provenance', 'process'}
    for key, rel in relations.items():
        _require(rel.get('id') == key and rel.get('assertion_kind') in relation_modes,
                 'Invalid ontology relation mode')
        for field in ('source_kinds', 'target_kinds'):
            _require(_nonempty_strings(rel.get(field)) and set(rel[field]) <= set(terms),
                     'Unknown ontology relation endpoint')
        _require(isinstance(rel.get('meaning'), str) and rel['meaning'].strip(), 'Relation meaning required')
    for key in ('proposed_member_of', 'proposed_image_member', 'proposed_same_source',
                'partition_for', 'foreground_reference', 'competes_with'):
        _require(key in relations and relations[key]['assertion_kind'] == 'hypothesis',
                 'Proposed physical associations must remain hypotheses')
    _require(ontology.get('physical_identity_is_not_observed_from_processing') is True,
             'Processing is not physical identity')
    _require(set(ontology.get('unknown_categories', [])) == {
        'measurement_unavailable', 'condition_uncalibrated', 'physical_confirmation_not_tested'},
        'Three unknown categories must remain separate')
    kinds = {'calculation_contract', 'scientific_interpretation', 'process_constraint', 'grading_policy'}
    text_fields = ('version', 'title', 'statement', 'applicability', 'program_role',
                   'llm_role', 'unknown_policy', 'counterexample', 'numeric_policy')
    list_fields = ('subject_kinds', 'required_premises', 'allowed_propositions',
                   'forbidden_inferences', 'legacy_ids', 'source_ids')
    forbidden_propositions = {'physical_lens_identity', 'same_source_confirmed', 'physical_ring_confirmed',
        'independent_physical_image_count', 'grade_A', 'grade_B', 'grade_C', 'non_lens_confirmed'}
    for key, rule in rules.items():
        _require(re.fullmatch(r'SCI-[A-Z]+(?:-[A-Z]+)*', key) is not None and rule.get('id') == key,
                 'Invalid scientific rule ID')
        _require(rule.get('kind') in kinds, 'Invalid scientific rule kind')
        _require(all(isinstance(rule.get(k), str) and rule[k].strip() for k in text_fields),
                 'Incomplete scientific rule meaning')
        _require(all(_nonempty_strings(rule.get(k)) and len(rule[k]) == len(set(rule[k])) for k in list_fields),
                 'Incomplete or duplicate scientific rule contract')
        _require(set(rule['subject_kinds']) <= set(terms), 'Unknown rule subject kind')
        application_relation = relations.get('applies_to', {})
        _require('RuleApplication' in application_relation.get('source_kinds', []) and
                 set(rule['subject_kinds']) <= set(application_relation.get('target_kinds', [])),
                 'Declared rule subjects cannot be represented by the ontology')
        _require(set(rule['source_ids']) <= set(sources), 'Unknown scientific source')
        _require(not set(rule['allowed_propositions']) & forbidden_propositions,
                 'Foundation conditions cannot certify physical identity or grades')
        _require(all(re.fullmatch(r'R(?:0[1-9]|[1-4][0-9]|5[0-8])', r) for r in rule['legacy_ids']),
                 'Unknown legacy rule ID')
        _require(rule.get('permits_direct_ABC') is False and rule.get('permits_physical_confirmation') is False,
                 'Foundation cards cannot directly certify identity or grades')
    old = f.get('legacy_map', {})
    _require(set(old) == {f'R{i:02}' for i in range(1, 59)}, 'Incomplete legacy migration attribution')
    for key, entry in old.items():
        _require(_nonempty_strings(entry.get('rule_ids')) and set(entry['rule_ids']) <= set(rules),
                 'Unbound legacy migration rule')
        expected = {rid for rid, rule in rules.items() if key in rule['legacy_ids']}
        if key == 'R03':
            _require(entry.get('disposition') == 'frozen_visual_asset_not_backend_action',
                     'Foreground recovery remains a frozen visual asset')
        else:
            _require(set(entry['rule_ids']) == expected, 'Legacy attribution disagrees with rule cards')
    # Also reject unsupported/nonfinite values in otherwise unused metadata.
    try:
        json.dumps(f, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('Foundation must be finite JSON') from exc
    return dict(valid=True, scientific_rules=len(rules), ontology_terms=len(terms),
        ontology_relations=len(relations), legacy_rules=len(old),
        scientific_performance_validated=False, active_empirical_parameters=0)


def check_relation(foundation: dict, source_kind: str, relation: str, target_kind: str,
                   *, assertion_kind: str) -> dict:
    """Check a proposed typed relation; no individual case IDs are bound here."""
    validate_foundation(foundation)
    rel = foundation['ontology']['relations'].get(relation)
    _require(rel is not None, 'Unknown ontology relation')
    _require(source_kind in rel['source_kinds'] and target_kind in rel['target_kinds'],
             'Relation endpoint type mismatch')
    _require(assertion_kind == rel['assertion_kind'], 'Hypothesis/fact/interpretation relation mismatch')
    return dict(valid=True, relation=relation, assertion_kind=assertion_kind,
                individual_entities_bound=False)


def check_application(foundation: dict, rule_id: str, application: dict) -> dict:
    """Check declared application semantics, not the truth of its premises.

    The future case-graph layer must bind exact IDs/values/references and fill
    premise/condition states from program outputs before using this check.
    """
    validate_foundation(foundation)
    rule = foundation['rules'].get(rule_id)
    _require(rule is not None, 'Unknown scientific rule')
    a = application
    required = {'subject_kind', 'scope_members', 'applicability', 'premise_state', 'condition_state',
                'calibration_state', 'conclusion', 'stance', 'premises', 'reason'}
    _require(isinstance(a, dict) and set(a) == required, 'Application schema mismatch')
    _require(a['subject_kind'] in rule['subject_kinds'], 'Rule subject kind mismatch')
    members = a['scope_members']
    _require(isinstance(members, list) and all(isinstance(m, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', m)
             for m in members) and len(members) == len(set(members)), 'Invalid application member scope')
    member_subjects = {'LocalMeasurement', 'RelationFact', 'LensSystemHypothesis',
                       'SourcePartitionHypothesis', 'ImageGroupingHypothesis', 'AlternativeExplanation'}
    _require(bool(members) or a['subject_kind'] not in member_subjects, 'Member scope required')
    _require(a['applicability'] in {'applicable', 'not_applicable', 'undetermined'}, 'Unknown applicability')
    _require(a['premise_state'] in {'available', 'partial', 'unavailable'}, 'Unknown premise state')
    _require(a['condition_state'] in {'satisfied', 'contradicted', 'unknown'}, 'Unknown condition state')
    _require(a['calibration_state'] in {'descriptive', 'uncalibrated', 'calibrated'}, 'Unknown calibration state')
    _require(a['stance'] in {'supports', 'opposes', 'unknown', 'not_applicable'}, 'Unknown evidence stance')
    _require(isinstance(a['reason'], str) and bool(a['reason'].strip()), 'Application reason required')
    _require(a['conclusion'] == 'undetermined' or a['conclusion'] in rule['allowed_propositions'],
             'Rule cannot support this proposition')
    _require(isinstance(a['premises'], dict), 'Named program premises required')
    for premise in a['premises'].values():
        _require(isinstance(premise, dict) and set(premise) == {'status', 'refs'} and
                 premise['status'] in {'established', 'missing', 'not_applicable'} and
                 isinstance(premise['refs'], list) and all(isinstance(r, str) and r.strip() for r in premise['refs']),
                 'Invalid named premise')
        _require(premise['status'] != 'established' or bool(premise['refs']), 'Established premise needs references')
        for ref in premise['refs']:
            root = ref.split('.')[0]
            if re.fullmatch(r'M[0-9]+', root):
                _require(root in members, 'Measurement reference lies outside member scope')
    if a['calibration_state'] == 'calibrated':
        _require(bool(foundation['parameter_policy']['active_empirical_values']),
                 'No calibrated empirical profile exists in this foundation')
    definitive = a['stance'] in {'supports', 'opposes'}
    if definitive:
        _require(a['applicability'] == 'applicable' and a['premise_state'] == 'available' and
                 a['condition_state'] != 'unknown' and a['calibration_state'] != 'uncalibrated',
                 'Unknown/unavailable/uncalibrated condition cannot become evidence')
        _require(a['conclusion'] != 'undetermined', 'Definitive stance needs a specific proposition')
        _require(all(name in a['premises'] and a['premises'][name]['status'] == 'established'
                     for name in rule['required_premises']), 'Scientific applicability premises not established')
        _require(rule['numeric_policy'] != 'calibrated_profile_required',
                 'Grading requires a separately calibrated profile')
        _require(not (a['condition_state'] == 'contradicted' and a['stance'] == 'supports'),
                 'A contradicted positive condition cannot be rewritten as support')
    if a['applicability'] == 'not_applicable':
        _require(a['stance'] == 'not_applicable' and a['conclusion'] == 'undetermined',
                 'Not-applicable is distinct from support, opposition and unknown')
    else:
        _require(a['stance'] != 'not_applicable', 'Applicability/stance mismatch')
    return dict(valid=True, rule_id=rule_id, semantic_contract_checked=True,
        premise_truth_validated=False, exact_case_binding_validated=False, ABC_executed=False)
