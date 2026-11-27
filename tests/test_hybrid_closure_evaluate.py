"""Scientific evaluation must distinguish the pool, decisions and unknowns."""
from copy import deepcopy
import json
import numpy as np
import pytest


def fixture():
    masks = {'a': np.array([[1, 0, 0, 0]], bool),
             'b': np.array([[0, 1, 0, 0]], bool),
             'c': np.array([[0, 0, 1, 0]], bool),
             'u': np.array([[0, 0, 0, 1]], bool)}
    entry = {'status': 'submitted', 'record': {
        'usage': 'human_reference', 'fragments': {'coverage': 'partial',
            'image_groups': [{'id': 'R1', 'atoms': ['a', 'b']},
                             {'id': 'R2', 'atoms': ['c']}],
            'unknown_atoms': ['u'], 'excluded_atoms': []},
        'systems': {'coverage': 'partial', 'accepted': [{'images': ['R1', 'R2']}],
                    'unknown_images': [], 'excluded_images': []}}}
    state = {'version': 2, 'relations': {
        'images': {'I1': ['b', 'a'], 'I2': ['c'], 'IU': ['u']},
        'systems': {'H1': ['I2', 'I1'], 'Hsub': ['I1'], 'HU': ['IU']}},
        'nodes': {'stitch': {'version': 2, 'decision': {
            'outcome': 'selected', 'version': 2, 'ids': ['I2', 'I1']}},
            'system': {'version': 2, 'decision': {
                'outcome': 'selected', 'version': 2, 'ids': ['Hsub']}}}}
    return state, masks, entry


def evaluate(*args):
    from experiments.hybrid_line_b.closure_batch.evaluate import evaluate_state
    return evaluate_state(*args)


def test_pool_success_does_not_become_final_shortlist_success():
    state, masks, entry = fixture()
    result = evaluate(state, masks, entry, masks)
    assert result['stitch']['final_reference_groups_covered'] == 2
    assert result['stitch']['final_equivalent_on_reference_domain'] is True
    assert result['system']['candidate_pool_reference_covered'] == 1
    assert result['system']['final_reference_covered'] == 0
    assert result['system']['final_candidate_statuses'] == {'Hsub': 'valid_subset_not_negative'}


def test_group_and_system_order_and_identifiers_do_not_affect_equivalence():
    state, masks, entry = fixture()
    state['nodes']['system']['decision']['ids'] = ['H1']
    result = evaluate(state, masks, entry, masks)
    assert result['system']['final_reference_covered'] == 1
    assert result['system']['final_candidate_statuses'] == {'H1': 'accepted_reference'}


@pytest.mark.parametrize('change', ['draft', 'deferred', 'stale'])
def test_unsubmitted_or_unresolved_decisions_cannot_be_scored_as_selected(change):
    state, masks, entry = fixture()
    if change == 'draft': entry['status'] = 'draft'
    elif change == 'deferred': state['nodes']['system']['decision']['outcome'] = 'deferred'
    else: state['nodes']['system']['decision']['version'] = 1
    result = evaluate(state, masks, entry, masks)
    if change == 'draft':
        assert result['eligibility'] == 'not_eligible'
        assert result['system']['reference_count'] == 0
    else:
        assert result['system']['final_selection_status'] in ('deferred', 'stale')
        assert result['system']['final_reference_covered'] is None


def test_unknown_is_not_a_negative_system():
    state, masks, entry = fixture()
    state['nodes']['system']['decision']['ids'] = ['HU']
    result = evaluate(state, masks, entry, masks)
    assert result['system']['final_candidate_statuses'] == {'HU': 'unknown'}


def test_extra_unknown_is_separate_from_exact_reference_coverage():
    state, masks, entry = fixture()
    state['relations']['systems']['Hextra'] = ['I1', 'IU', 'I2']
    state['nodes']['system']['decision']['ids'] = ['Hextra']
    state['nodes']['stitch']['decision']['ids'].append('IU')
    result = evaluate(state, masks, entry, masks)
    assert result['system']['final_candidate_statuses'] == {'Hextra': 'reference_plus_unknown_not_negative'}
    assert result['system']['final_reference_covered'] == 0
    assert result['system']['final_compatible_reference_covered'] == 1
    assert result['stitch']['final_equivalent_on_reference_domain'] is True
    assert result['stitch']['final_exact_set_equivalent'] is False


def test_atom_omitted_from_partial_annotation_remains_unknown():
    state, masks, entry = fixture()
    entry['record']['fragments']['unknown_atoms'] = []
    state['nodes']['stitch']['decision']['ids'].append('IU')
    state['relations']['systems']['Hextra'] = ['I1', 'IU', 'I2']
    state['nodes']['system']['decision']['ids'] = ['Hextra']
    result = evaluate(state, masks, entry, masks)
    assert result['stitch']['final_candidate_statuses']['IU'] == 'unknown'
    assert result['stitch']['final_equivalent_on_reference_domain'] is True
    assert result['system']['final_candidate_statuses']['Hextra'] == 'reference_plus_unknown_not_negative'


def test_known_image_omitted_from_partial_system_annotation_remains_unknown():
    state, masks, entry = fixture()
    entry['record']['fragments']['unknown_atoms'] = []
    entry['record']['fragments']['image_groups'].append({'id': 'R3', 'atoms': ['u']})
    state['relations']['systems']['Hextra'] = ['I1', 'IU', 'I2']
    state['nodes']['system']['decision']['ids'] = ['Hextra']
    result = evaluate(state, masks, entry, masks)
    assert result['system']['final_candidate_statuses']['Hextra'] == 'reference_plus_unknown_not_negative'
    assert result['system']['final_reference_covered'] == 0
    assert result['system']['final_compatible_reference_covered'] == 1


def test_exact_excluded_atom_takes_precedence_over_unknown_in_mixed_image():
    state, masks, entry = fixture()
    source_masks = {k: np.pad(m, [(0, 0), (0, 1)]) for k, m in masks.items()}
    source_masks['e'] = np.array([[0, 0, 0, 0, 1]], bool)
    entry['record']['fragments']['excluded_atoms'] = ['e']
    state['relations']['images']['Ibad'] = ['u', 'e']
    state['relations']['systems']['Hbad'] = ['I1', 'I2', 'Ibad']
    state['nodes']['stitch']['decision']['ids'] = ['Ibad']
    state['nodes']['system']['decision']['ids'] = ['Hbad']
    result = evaluate(state, source_masks, entry, source_masks)
    assert result['stitch']['final_candidate_statuses']['Ibad'] == 'explicitly_excluded'
    assert result['system']['final_candidate_statuses']['Hbad'] == 'explicitly_excluded'
    assert result['system']['final_compatible_reference_covered'] == 0


def test_changed_support_is_not_comparable_but_exact_repartition_is():
    state, masks, entry = fixture()
    modified = deepcopy(masks)
    modified['a'] = masks['a'] | masks['b']
    state['relations']['images']['I1'] = ['a']
    assert evaluate(state, modified, entry, masks)['stitch']['final_reference_groups_covered'] == 2
    modified['a'] |= masks['u']
    result = evaluate(state, modified, entry, masks)
    assert result['stitch']['final_candidate_statuses']['I1'] == 'not_comparable'
    assert result['stitch']['final_reference_groups_covered'] == 1


def test_equal_union_with_wrong_image_partition_does_not_match_system():
    state, masks, entry = fixture()
    state['relations']['images'] = {'I1': ['a'], 'I2': ['b', 'c']}
    state['nodes']['system']['decision']['ids'] = ['H1']
    result = evaluate(state, masks, entry, masks)
    assert result['system']['final_reference_covered'] == 0


def test_batch_rejects_unsealed_and_mutated_predictions(tmp_path):
    from experiments.hybrid_line_b.closure_batch.evaluate import verify_seal
    with pytest.raises(ValueError, match='seal'):
        verify_seal(tmp_path)
    (tmp_path / 'state.json').write_text('{}')
    (tmp_path / 'predictions_sealed.json').write_text(json.dumps({'state.json': '0' * 64}))
    with pytest.raises(ValueError, match='changed'):
        verify_seal(tmp_path)


def test_new_prediction_files_after_sealing_are_rejected(tmp_path):
    from experiments.hybrid_line_b.closure_batch.evaluate import verify_seal
    import hashlib
    run = tmp_path / 'runs' / 'C006_r1'; run.mkdir(parents=True)
    (run / 'state.json').write_text('{}')
    (tmp_path / 'predictions_sealed.json').write_text(json.dumps({
        'runs/C006_r1/state.json': hashlib.sha256(b'{}').hexdigest()}))
    (run / 'later.json').write_text('{}')
    with pytest.raises(ValueError, match='unsealed'):
        verify_seal(tmp_path)
