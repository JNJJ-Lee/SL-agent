"""Version-bound image-partition handoff. No pixels, scores or grades change."""

def retained_merges(state):
    node=state.get('nodes',{}).get('stitch',{});decision=node.get('decision',{})
    version=state['version'];active=set(state.get('active',[]));images=state.get('relations',{}).get('images',{})
    if node.get('version')!=version or node.get('status','completed')!='completed' or decision.get('version')!=version or decision.get('outcome') not in ('selected','reused'):
        return {}
    result={}
    for iid in decision.get('ids',[]):
        group=images.get(iid,[])
        if len(group)>1 and len(group)==len(set(group)) and set(group)<=active:
            result[iid]=tuple(sorted(group))
    return result

def partitions(members,singletons,merges,limit=8):
    """Bounded proposals: seed each merge, add disjoint retained merges.

    Competing overlaps get separate seeded hypotheses. This neutral-ID search
    is not exhaustive, not a scientific preference and never confirms a merge.
    Singleton fallback is supplied separately by the unchanged caller.
    """
    scope=set(members)
    eligible=[(iid,set(group)) for iid,group in sorted(merges.items()) if set(group)<=scope]
    result=[];seen=set()
    for seed,seed_members in eligible:
        chosen=[seed];used=set(seed_members)
        for iid,group in eligible:
            if iid!=seed and not used&group:chosen.append(iid);used|=group
        ids=tuple(sorted(chosen+[singletons[s] for s in sorted(scope-used)]))
        if ids not in seen:result.append(list(ids));seen.add(ids)
        if len(result)>=limit:break
    return result

def validate_partition(members,image_ids,images,active):
    if not isinstance(image_ids,list) or not image_ids or len(image_ids)!=len(set(image_ids)):
        raise ValueError('Distinct nonempty image IDs required')
    if len(members)!=len(set(members)) or not set(members)<=set(active):
        raise ValueError('Distinct current active members required')
    support=[]
    for iid in image_ids:
        group=images.get(iid)
        if not group or len(group)!=len(set(group)):raise ValueError('Unknown or invalid image partition')
        support.extend(group)
    if len(support)!=len(set(support)) or set(support)!=set(members):
        raise ValueError('Image partition must cover requested members exactly once')
    return list(image_ids)

def compare_partitions(first,second,images):
    groups=[sorted(tuple(sorted(images[i])) for i in ids) for ids in (first,second)]
    members=[{s for group in partition for s in group} for partition in groups]
    return dict(same_structure_members=members[0]==members[1],same_image_partition=groups[0]==groups[1],
        image_counts=[len(first),len(second)],structure_groups=[[list(g) for g in p] for p in groups],
        physical_image_count_confirmed=False,
        meaning='Working image partitions only. Equal total support is not equal image grouping; different partitions are not independent evidence.')
