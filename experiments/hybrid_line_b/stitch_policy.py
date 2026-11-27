"""Unmerged structures are default available images, never claimed as LLM merges."""
def normalize(ids,images,active):
    if len(ids)!=len(set(ids)) or not set(ids)<=set(images):raise ValueError('Unknown or repeated image IDs')
    defaults=[k for k,v in images.items() if len(v)==1 and v[0] in active]
    if {images[k][0] for k in defaults}!=set(active):raise ValueError('Register every current singleton before closing stitch')
    merges=[k for k in ids if len(images[k])>1]
    return dict(merge_ids=merges,implicit_singleton_ids=defaults,effective_ids=list(dict.fromkeys(merges+defaults)),
        submitted_singleton_ids=[k for k in ids if len(images[k])==1])

def group_display(rows):
    merges=[];singletons=[]
    for row in rows:
        groups=row.get('groups')
        if row.get('resolved') and groups and len(groups)==1 and len(groups[0])==1:singletons.append(row)
        else:merges.append(row)
    merged_members={s for row in merges for g in row.get('groups') or [] for s in g or []}
    alternative=[r for r in singletons if r['groups'][0][0] in merged_members]
    untouched=[r for r in singletons if r['groups'][0][0] not in merged_members]
    return dict(merge_proposals=merges,standalone_preserved=untouched,separate_alternatives=alternative)

def call_limit(node,n,version=0,revisited=False):
    normal={'visual':(6,7,8),'stitch':(4,5,6),'system':(5,6,7),'review':(3,4,5)}
    band=0 if n<=4 else 1 if n<=8 else 2
    value=normal[node][band]
    if version>0 and node in ('visual','system','review'):value+=1
    if revisited:value=max(3,value-1)
    return min(8,value)

def brief_decision(d):
    if not isinstance(d,dict):return d
    keys=('outcome','ids','merge_selected_ids','implicit_singleton_ids','version','actor','upstream_policy','reason_codes','implicit_origin')
    result={**{k:d[k] for k in keys if k in d},'reason':str(d.get('reason',''))[:500],
        'uncertainties':list(d.get('uncertainties',[]))[:4]}
    if d.get('stitch_policy')=='merges_plus_implicit_singletons':
        result['available_image_ids']=list(d.get('ids',[]));result['ids']=list(d.get('merge_selected_ids',[]))
        result['selection_semantics']='ids=model merge choices; implicit singletons=program availability only'
    return result
