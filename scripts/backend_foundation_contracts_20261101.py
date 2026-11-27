"""Offline human-reference semantics; never a physical identity or ABC classifier."""
import re


def _unique(values, name):
    if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
        raise ValueError(f'{name}: nonempty string IDs required')
    if len(values) != len(set(values)):
        raise ValueError(f'{name}: duplicate IDs')
    return set(values)


def validate_annotation(record, purpose='review'):
    if purpose not in ('review', 'fragment_training', 'system_training'):
        raise ValueError('Unknown reference purpose')
    if record.get('schema') != 'backend_grouping_reference_v1':
        raise ValueError('Unknown schema')
    usage = record.get('usage')
    if usage not in ('human_reference', 'template', 'tutorial'):
        raise ValueError('Explicit reference usage required')
    if purpose != 'review' and usage != 'human_reference':
        raise ValueError('Templates/tutorials are not training labels')
    if not isinstance(record.get('case_id'), str) or not record['case_id']:
        raise ValueError('Case identity required locally')
    grade = record.get('local_expert_grade')
    if grade not in (None, 'A', 'B', 'C'):
        raise ValueError('Invalid local expert grade')
    if purpose == 'system_training' and grade != 'A':
        raise ValueError('First system training is A-only')
    binding = record['binding']
    if binding.get('atomic_basis') not in ('sampling_partition', 'connected_support'):
        raise ValueError('One exact, non-overlapping atomic basis required')
    for key in ('observation_sha256', 'boundary_digest'):
        if not re.fullmatch('[0-9a-f]{64}', str(binding.get(key, ''))):
            raise ValueError(f'Explicit {key} required')
    atoms = binding['atoms']
    universe = _unique([a['id'] for a in atoms], 'atoms')
    if not universe:
        raise ValueError('No observed atoms to annotate')
    for atom in atoms:
        if type(atom.get('pixels')) is not int or atom['pixels'] <= 0:
            raise ValueError('Positive actual atom pixel count required')
        if not re.fullmatch('[0-9a-f]{64}', str(atom.get('footprint_sha256', ''))):
            raise ValueError('Atom footprint binding required')
    f = record['fragments']
    if f['coverage'] not in ('partial', 'exhaustive'):
        raise ValueError('Explicit fragment coverage required')
    groups = f['image_groups']
    image_ids = _unique([g['id'] for g in groups], 'image_groups')
    assigned = set()
    for group in groups:
        members = _unique(group['atoms'], 'group atoms')
        if not members or not members <= universe or members & assigned:
            raise ValueError('Absent, empty or multiply assigned fragment')
        assigned |= members
    unknown = _unique(f['unknown_atoms'], 'unknown_atoms')
    excluded = _unique(f['excluded_atoms'], 'excluded_atoms')
    if not (unknown | excluded) <= universe or assigned & (unknown | excluded) or unknown & excluded:
        raise ValueError('Unknown/excluded atoms must be known and disjoint')
    if f['coverage'] == 'exhaustive' and assigned | unknown | excluded != universe:
        raise ValueError('Exhaustive fragment annotation must account for every atom')
    s = record['systems']
    if s['coverage'] not in ('partial', 'exhaustive'):
        raise ValueError('Explicit system coverage required')
    _unique([g['id'] for g in s['accepted']], 'system hypotheses')
    used = set()
    for hypothesis in s['accepted']:
        images = _unique(hypothesis['images'], 'hypothesis images')
        if not images or not images <= image_ids:
            raise ValueError('Unknown or empty image hypothesis')
        # Hypotheses may overlap: they are alternatives, not independent votes.
        used |= images
    unknown_images = _unique(s['unknown_images'], 'unknown_images')
    excluded_images = _unique(s['excluded_images'], 'excluded_images')
    if not (unknown_images | excluded_images) <= image_ids or used & (unknown_images | excluded_images) or unknown_images & excluded_images:
        raise ValueError('Conflicting system member labels')
    if s['coverage'] == 'exhaustive' and used | unknown_images | excluded_images != image_ids:
        raise ValueError('Exhaustive system annotation must account for every image')
    if purpose == 'fragment_training' and not groups:
        raise ValueError('No fragment reference groups')
    if purpose == 'system_training' and not s['accepted']:
        raise ValueError('No accepted system references')
    return record


def validate_bound_reference(record, fresh_template, purpose='review'):
    """Check against a template created from verified current observation files.

    The caller must obtain fresh_template from the audited source, never from
    the untrusted submitted reference itself. Semantic validation alone checks
    hash syntax, not that an observation or expert grade is authentic.
    """
    validate_annotation(fresh_template)
    validate_annotation(record, purpose=purpose)
    if record['case_id'] != fresh_template['case_id'] or record.get('local_expert_grade') != fresh_template.get('local_expert_grade'):
        raise ValueError('Wrong case or local expert grade binding')
    a, b = record['binding'], fresh_template['binding']
    for key in ('observation_sha256', 'boundary_digest', 'atomic_basis'):
        if a[key] != b[key]:
            raise ValueError(f'Wrong fresh reference {key}')
    def footprints(binding):
        return {x['id']:(x['footprint_sha256'],x['pixels']) for x in binding['atoms']}
    if footprints(a) != footprints(b):
        raise ValueError('Reference atoms do not match fresh observed footprints')
    return record


def classify_system_candidate(record, images):
    """Interpret local human reference, not truth about the universe."""
    validate_annotation(record)
    proposed = _unique(images, 'candidate images')
    known = {g['id'] for g in record['fragments']['image_groups']}
    if not proposed or not proposed <= known:
        raise ValueError('Candidate must address known images')
    s = record['systems']
    if proposed & set(s['unknown_images']):
        return 'unknown'
    accepted = [set(h['images']) for h in s['accepted']]
    if any(proposed == a for a in accepted):
        return 'accepted'
    if any(proposed < a for a in accepted):
        return 'subset_not_negative'
    if proposed & set(s['excluded_images']):
        return 'rejected'
    return 'rejected' if s['coverage'] == 'exhaustive' else 'unknown'
