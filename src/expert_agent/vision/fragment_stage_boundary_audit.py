"""Separate observed-fragment grouping from downstream system membership.

Reviewer declared every UI comment to be case-level. Stored atom tags therefore
remain raw history, never new atom/pair targets. This module does not retrain or
certify same physical source, nor reconstruct unobserved gaps.
"""


def retain_all(partition, observed_atoms):
    ids=set(observed_atoms);flat=[a for g in partition for a in g]
    if len(flat)!=len(set(flat)) or not set(flat)<=ids:raise ValueError('Invalid observed partition')
    return sorted([sorted(g) for g in partition]+[[a] for a in sorted(ids-set(flat))])


def structural_check(partition, reference):
    wanted={a for g in reference['fragments']['image_groups'] for a in g['atoms']}
    split=set(reference.get('needs_split_atoms',[]))
    unwanted=(set(reference['fragments']['unknown_atoms'])|set(reference['fragments']['excluded_atoms']))-split
    desired={tuple(sorted(g['atoms'])) for g in reference['fragments']['image_groups']}
    mixed=[list(g) for g in partition if set(g)&wanted and set(g)&unwanted]
    pure=[list(g) for g in partition if set(g) and set(g)<=unwanted]
    relevant={tuple(sorted(g)) for g in partition if set(g)&wanted}
    return dict(known_structure_exact=not mixed and relevant==desired,mixed_groups=mixed,
                independent_unwanted_groups=pure,reference_is_complete_for_unwanted_grouping=False)


def review_scope(record):
    return dict(whole_case_only=True,overall_accepted=bool(record.get('alternate_partition_accepted',False)),
                case_tags=list(record.get('tags',[])),notes=record.get('notes',''),atom_supervision=[],
                stored_atom_tags_not_used_as_targets=True)
