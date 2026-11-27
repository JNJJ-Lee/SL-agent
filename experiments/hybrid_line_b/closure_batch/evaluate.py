"""Post-seal, offline comparisons to bound human grouping references.

Never imported by the prediction entry point. Partial references yield coverage,
not general accuracy; abstentions and changed pixel domains stay explicit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mask_hash(mask):
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def verify_seal(root):
    """Require the flat immutable file digest convention used by B reports."""
    root = Path(root).resolve()
    path = root / 'predictions_sealed.json'
    if not path.exists():
        raise ValueError('Predictions must be sealed before references are read')
    seal = _read(path)
    if not isinstance(seal, dict) or not seal:
        raise ValueError('Prediction seal must bind files')
    for relative, expected in seal.items():
        file = (root / relative).resolve()
        if not file.is_relative_to(root) or not isinstance(expected, str):
            raise ValueError('Invalid prediction seal path or digest')
        if not file.is_file() or _sha(file) != expected:
            raise ValueError('Sealed prediction changed: ' + relative)
    sealed_paths = {(root / relative).resolve() for relative in seal}
    if (root / 'runs').exists():
        unsealed = [str(p.relative_to(root)) for p in (root / 'runs').rglob('*')
                    if p.is_file() and p.resolve() not in sealed_paths]
        if unsealed:
            raise ValueError('Prediction has unsealed files: ' + ', '.join(unsealed[:5]))
    return seal


def _decision(state, node, known):
    row = state.get('nodes', {}).get(node, {})
    decision = row.get('decision', {})
    if row.get('version') != state['version'] or decision.get('version') != state['version']:
        return 'stale' if row else 'incomplete', []
    outcome = decision.get('outcome', 'incomplete')
    ids = decision.get('ids', [])
    if outcome not in ('selected', 'reused'):
        return outcome, []
    if not isinstance(ids, list) or len(set(ids)) != len(ids) or not set(ids) <= set(known):
        return 'invalid_ids', []
    return outcome, ids


def evaluate_state(state, masks, reference_entry, source_masks):
    """Compare explicit current decisions; never substitute generated pools.

    Images compare by exact native pixel unions. Repartitioning atoms is allowed
    only when those unions are identical; approximate overlap is not invented as
    a human annotation. Systems additionally require the same image partition.
    """
    reference = reference_entry['record']
    eligible = reference_entry.get('status') == 'submitted' and reference.get('usage') == 'human_reference'
    fragments = reference['fragments']; systems = reference['systems']
    expected_groups = fragments['image_groups'] if eligible else []
    expected_systems = systems['accepted'] if eligible else []
    reference_masks = {g['id']: np.logical_or.reduce([source_masks[a] for a in g['atoms']])
                       for g in expected_groups}
    reference_signatures = {gid: _mask_hash(mask) for gid, mask in reference_masks.items()}
    expected_images = set(reference_signatures.values())
    expected_shapes = {tuple(sorted(reference_signatures[i] for i in h['images'])) for h in expected_systems}
    images = state.get('relations', {}).get('images', {})
    hypotheses = state.get('relations', {}).get('systems', {})
    stitch_status, selected_images = _decision(state, 'stitch', images)
    system_status, selected_systems = _decision(state, 'system', hypotheses)
    shape = next(iter(source_masks.values())).shape
    known_union = np.logical_or.reduce(list(reference_masks.values())) if reference_masks else np.zeros(shape, bool)
    unknown_atoms = set(fragments.get('unknown_atoms', []))
    excluded_atoms = set(fragments.get('excluded_atoms', []))
    if fragments['coverage'] == 'partial':
        assigned_atoms = {a for g in fragments['image_groups'] for a in g['atoms']}
        unknown_atoms |= set(source_masks) - assigned_atoms - excluded_atoms
    atom_union = np.logical_or.reduce(list(source_masks.values()))
    image_sigs = {}; image_statuses = {}
    for iid, members in images.items():
        if (not members or len(members) != len(set(members)) or not set(members) <= set(masks)
                or any(np.asarray(masks[s]).shape != shape for s in members)):
            image_statuses[iid] = 'not_comparable'; continue
        mask = np.logical_or.reduce([np.asarray(masks[s], bool) for s in members])
        image_sigs[iid] = _mask_hash(mask)
        if not eligible:
            image_statuses[iid] = 'unconfirmed_reference'; continue
        if image_sigs[iid] in expected_images:
            image_statuses[iid] = 'accepted_reference'
        elif not mask.any() or (mask & ~atom_union).any():
            image_statuses[iid] = 'not_comparable'
        else:
            touched = [a for a, m in source_masks.items() if (mask & m).any()]
            exact_atoms = all(np.all(mask[m]) for a, m in source_masks.items() if a in touched)
            if not exact_atoms:
                image_statuses[iid] = 'not_comparable'
            elif set(touched) & excluded_atoms:
                # Complete explicitly excluded atoms remain excluded even when
                # the same proposed image also absorbs unjudged support.
                image_statuses[iid] = 'explicitly_excluded'
            elif set(touched) & unknown_atoms:
                # A changed positive image that absorbs unknown support cannot
                # be credited by projecting away those extra pixels.
                image_statuses[iid] = 'not_comparable' if (mask & known_union).any() else 'unknown'
            else:
                image_statuses[iid] = 'different_reference_grouping'
    system_sigs = {}; system_statuses = {}
    excluded_image_sigs = {reference_signatures[i] for i in systems.get('excluded_images', []) if i in reference_signatures}
    unknown_images = set(systems.get('unknown_images', []))
    if systems['coverage'] == 'partial':
        used_images = {i for h in systems['accepted'] for i in h['images']}
        unknown_images |= set(reference_signatures) - used_images - set(systems.get('excluded_images', []))
    unknown_image_sigs = {reference_signatures[i] for i in unknown_images if i in reference_signatures}
    unknown_image_sigs.update(image_sigs[i] for i, status in image_statuses.items() if status == 'unknown')
    compatible_shapes = {}
    for hid, members in hypotheses.items():
        if (not members or len(members) != len(set(members)) or any(i not in image_sigs for i in members)):
            system_statuses[hid] = 'not_comparable'; continue
        signatures = tuple(sorted(image_sigs[i] for i in members))
        system_sigs[hid] = signatures
        if not eligible:
            system_statuses[hid] = 'unconfirmed_reference'
        elif any(image_statuses[i] == 'not_comparable' for i in members):
            system_statuses[hid] = 'not_comparable'
        elif set(signatures) & excluded_image_sigs or any(image_statuses[i] == 'explicitly_excluded' for i in members):
            system_statuses[hid] = 'explicitly_excluded'
        elif signatures in expected_shapes:
            system_statuses[hid] = 'accepted_reference'
        elif any(set(signatures) < set(expected) for expected in expected_shapes):
            system_statuses[hid] = 'valid_subset_not_negative'
        elif any(set(expected) < set(signatures) and set(signatures) - set(expected) <= unknown_image_sigs for expected in expected_shapes):
            system_statuses[hid] = 'reference_plus_unknown_not_negative'
        elif systems['coverage'] == 'exhaustive' and expected_shapes:
            system_statuses[hid] = 'different_reference_system'
        else:
            system_statuses[hid] = 'unknown'
        compatible_shapes[hid] = {expected for expected in expected_shapes
            if set(expected) <= set(signatures) and set(signatures) - set(expected) <= unknown_image_sigs
            and system_statuses[hid] in ('accepted_reference', 'reference_plus_unknown_not_negative')}
    valid_stitch = stitch_status in ('selected', 'reused')
    valid_system = system_status in ('selected', 'reused')
    selected_sigs = {image_sigs[i] for i in selected_images if i in image_sigs}
    selected_shapes = {system_sigs[h] for h in selected_systems if h in system_sigs}
    selected_positive_sigs = {image_sigs[i] for i in selected_images
        if i in image_sigs and image_statuses[i] != 'unknown'}
    comparable_stitch = not any(image_statuses[i] == 'not_comparable' for i in selected_images)
    covered_groups = len(expected_images & selected_sigs) if valid_stitch and eligible else None
    return dict(eligibility='eligible_submitted_partial_reference' if eligible else 'not_eligible',
        reference_status=reference_entry.get('status'), reference_coverage=dict(fragments=fragments['coverage'], systems=systems['coverage']),
        draft_group_count=len(fragments['image_groups']) if not eligible else 0,
        scientific_accuracy=None, ABC_accuracy=None,
        stitch=dict(reference_count=len(expected_images),
            candidate_pool_reference_groups_covered=len(expected_images & set(image_sigs.values())) if eligible else None,
            final_reference_groups_covered=covered_groups,
            final_exact_set_equivalent=(expected_images == selected_sigs) if valid_stitch and eligible and expected_images and comparable_stitch else None,
            final_equivalent_on_reference_domain=(expected_images == selected_positive_sigs) if valid_stitch and eligible and expected_images and comparable_stitch else None,
            final_selection_status=stitch_status, final_ids=selected_images,
            final_candidate_statuses={i: image_statuses[i] for i in selected_images},
            pool_candidate_statuses=image_statuses),
        system=dict(reference_count=len(expected_shapes),
            candidate_pool_reference_covered=len(expected_shapes & set(system_sigs.values())) if eligible else None,
            final_reference_covered=len(expected_shapes & selected_shapes) if valid_system and eligible else None,
            candidate_pool_compatible_reference_covered=len(set().union(*compatible_shapes.values())) if eligible else None,
            final_compatible_reference_covered=len(set().union(*(compatible_shapes.get(h, set()) for h in selected_systems))) if valid_system and eligible else None,
            final_selection_status=system_status, final_ids=selected_systems,
            final_candidate_statuses={h: system_statuses[h] for h in selected_systems},
            pool_candidate_statuses=system_statuses),
        semantics='Coverage of explicit local positive references, not new-object accuracy; unknowns and valid subsets are not negatives; exact native support only.')


def load_reference(source_root, sample_id):
    """Read latest user revision and validate fresh observation/atom bindings."""
    from scripts.grouping_cohort_20261101 import active_inventory, bound_template
    from scripts.backend_foundation_contracts_20261101 import validate_bound_reference
    from expert_agent.vision.grouping_reference_clarifications import apply_clarifications
    source_root = Path(source_root).resolve()
    base = source_root / 'outputs/grouping_annotation_20261101'
    pointer = base / 'reviews' / sample_id / 'latest.json'
    meta = _read(pointer)
    if len(meta['revision']) != 32 or any(c not in '0123456789abcdef' for c in meta['revision']):
        raise ValueError('Invalid human revision identifier')
    revision = pointer.parent / 'versions' / (meta['revision'] + '.json')
    if _sha(revision) != meta['sha256']:
        raise ValueError('Human reference revision changed')
    entry = _read(revision)
    if entry['revision'] != meta['revision']:
        raise ValueError('Human pointer/revision mismatch')
    inventory = active_inventory(source_root)
    row = next(row for row in inventory['records'] if row['case_id'] == sample_id)
    template = bound_template(row, source_root)
    record = entry['record']; validate_bound_reference(record, template)
    observation = source_root / row['observation_path']; arrays = source_root / row['arrays_path']
    if _sha(observation) != row['observation_sha256'] or _sha(arrays) != row['arrays_sha256']:
        raise ValueError('Reference observation source changed')
    obs = _read(observation)
    if obs['supplementary_diagnostics']['structure_expression']['measurement_version_digest'] != record['binding']['boundary_digest']:
        raise ValueError('Reference boundary source changed')
    parts = obs['supplementary_diagnostics']['structure_expression']['parts']
    with np.load(arrays, allow_pickle=False) as z:
        labels = z['structure_signal_labels']
        masks = {p['id']: labels == p['label'] for p in parts}
    for atom in record['binding']['atoms']:
        mask = masks[atom['id']]
        if int(mask.sum()) != atom['pixels'] or _mask_hash(mask) != atom['footprint_sha256']:
            raise ValueError('Human reference pixel support changed')
    entry = dict(entry, record=apply_clarifications(record))
    cohort_pointer = base / 'cohort_pointer.json'
    inventory_path = source_root / _read(cohort_pointer)['path'] if cohort_pointer.exists() else source_root / 'outputs/backend_foundation_20261101/private/current_observation_inventory.json'
    template_path = source_root / row.get('template_path', 'outputs/backend_foundation_20261101/' + row.get('template', ''))
    paths = [pointer, revision, observation, arrays, inventory_path, template_path]
    if cohort_pointer.exists(): paths.append(cohort_pointer)
    return entry, masks, dict(sample_id=sample_id, status=entry['status'], revision=entry['revision'],
        sources={str(p): _sha(p) for p in paths}, observation_sha256=record['binding']['observation_sha256'],
        boundary_digest=record['binding']['boundary_digest'], clarification=entry['record'].get('clarification'))


def evaluate_batch(root, source_root, manifest_path):
    """Load references only after verifying every prediction input is sealed."""
    root = Path(root).resolve(); seal = verify_seal(root)
    manifest = _read(manifest_path)
    cases = {row['case']: row for row in manifest['cases']}
    results = []; reference_manifest = []
    for directory in sorted((root / 'runs').iterdir()):
        if not directory.is_dir(): continue
        state_path = directory / 'state.json'
        if not state_path.exists(): continue
        state = _read(state_path)
        mask_path = directory / 'masks' / f"V{state['version']:04d}.npz"
        input_binding = directory / 'input_binding.json'
        alias = directory.name.split('_')[0]
        for path in (state_path, mask_path, input_binding):
            if path.relative_to(root).as_posix() not in seal and str(path.relative_to(root)) not in seal:
                raise ValueError('Prediction file absent from seal: ' + str(path))
        record = cases[alias]; binding = _read(input_binding)
        if binding.get('case') != alias or binding.get('original', {}).get('bundle_sha256') != record['bundle_sha256']:
            raise ValueError('Sealed run/input manifest mismatch')
        bundle_path = Path(record['bundle_path'])
        if _sha(bundle_path) != record['bundle_sha256']:
            raise ValueError('Input bundle changed')
        bundle = _read(bundle_path)
        entry, source_masks, provenance = load_reference(source_root, bundle['sample_id'])
        registry = bundle['atom_registry']
        if any(a['source_observation_sha256'] != provenance['observation_sha256'] for a in registry):
            raise ValueError('Prediction/reference observation mismatch')
        with np.load(mask_path, allow_pickle=False) as z:
            masks = {key: z[key] for key in z.files}
        result = evaluate_state(state, masks, entry, source_masks)
        result.update(run=directory.name, case=alias, mask_version=state['version'], provenance=provenance)
        results.append(result); reference_manifest.append(dict(case=alias, **provenance))
    return dict(schema='b_closure_postseal_evaluation_v1', predictions_seal_sha256=_sha(root / 'predictions_sealed.json'),
        input_manifest_sha256=_sha(manifest_path), reference_manifest=reference_manifest, runs=results,
        system_reference_eligible_runs=sum(r['system']['reference_count'] > 0 for r in results),
        system_final_resolved_runs=sum(r['system']['reference_count'] > 0 and r['system']['final_reference_covered'] is not None for r in results),
        API=0, independent_validation=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_batch(args.root, args.source_root, args.manifest)
    out = args.root / 'evaluation'; out.mkdir(exist_ok=True)
    path = out / 'comparison.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(dict(result=str(path), runs=len(result['runs']), eligible=result['system_reference_eligible_runs'], API=0)))


if __name__ == '__main__':
    main()
