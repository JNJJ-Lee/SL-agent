"""Native-grid human correction contracts; immutable parent runs remain read-only."""
import copy,json,re
from pathlib import Path
import numpy as np
from expert_agent.autonomous_visual.algorithms import file_sha


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def pixels(indices):
    if not isinstance(indices,list) or len(indices)>90000 or any(type(i) is not int or not 0<=i<90000 for i in indices):
        raise ValueError('invalid native pixel indices')
    if len(indices)!=len(set(indices)):raise ValueError('repeated native pixels')
    mask=np.zeros((300,300),bool);mask.flat[indices]=True;return mask


def apply_masks(base,edit,valid):
    if edit.get('scope') not in ('partial','replace'):raise ValueError('invalid modification scope')
    result={k:v.copy() for k,v in base.items()} if edit['scope']=='partial' else {}
    for k,indices in edit.get('masks',{}).items():
        if not re.fullmatch(r'S[1-9][0-9]{0,4}',k):raise ValueError('invalid structure ID')
        m=pixels(indices)
        if (m&~valid).any():raise ValueError('invalid observation pixels; nothing was silently clipped')
        if m.any():result[k]=m
        else:result.pop(k,None)
    if not result:raise ValueError('No structures remain; retain a candidate or save without running')
    union=np.zeros((300,300),bool)
    for m in result.values():
        if (union&m).any():raise ValueError('structure overlap; resolve pixel ownership')
        union|=m
    return result


def validate_groups(groups,active):
    if not isinstance(groups,list) or not groups or len(groups)>128:raise ValueError('Nonempty image groups required')
    seen=set();result=[]
    for group in groups:
        if not isinstance(group,list) or not group or any(not isinstance(s,str) for s in group) or len(group)!=len(set(group)) or not set(group)<=active or seen&set(group):
            raise ValueError('Unknown or repeated structure in image partition')
        seen.update(group);result.append(sorted(group))
    return result


def source(lane,identity):
    lane=Path(lane).resolve()
    if not isinstance(identity,str) or identity.count('::')!=1:raise ValueError('invalid run identity')
    dataset,name=identity.split('::')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',dataset) or not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('invalid run identity')
    run=lane/'outputs/hybrid_line_b'/dataset/'runs'/name
    run=run.resolve()
    if not run.is_relative_to(lane/'outputs/hybrid_line_b'):raise ValueError('outside B outputs')
    state=read(run/'state.json');binding=read(run/'input_binding.json')['original']
    bp=Path(binding['bundle_path']).resolve()
    if not bp.is_relative_to(lane/'outputs') or file_sha(bp)!=binding['bundle_sha256']:raise ValueError('bundle binding changed')
    bundle=read(bp);bundle['bundle_file']=str(bp)
    from expert_agent.autonomous_visual.evidence import load_context
    context=load_context(bundle)
    with np.load(run/'masks'/f"V{state['version']:04d}.npz",allow_pickle=False) as z:
        masks={k:z[k].astype(bool) for k in state['active']}
    if any(m.shape!=(300,300) for m in masks.values()):raise ValueError('native 300x300 required')
    raw=Path(bundle.get('raw_input',{}).get('path',''))
    if not raw.is_file() or file_sha(raw)!=binding['raw_fits_sha256']:raise ValueError('raw FITS binding unavailable or changed')
    token=dict(identity=identity,state_sha256=file_sha(run/'state.json'),mask_sha256=file_sha(run/'masks'/f"V{state['version']:04d}.npz"),bundle_sha256=binding['bundle_sha256'],raw_sha256=binding['raw_fits_sha256'])
    return dict(run=run,state=state,bundle=bundle,context=context,masks=masks,raw=raw,binding=binding,token=token)


def validate(lane,payload):
    original=source(lane,payload['source']['identity'])
    if original['token']!=payload['source']:raise ValueError('Parent version changed; reopen editor')
    p=copy.deepcopy(payload);modes=p.get('modes',{})
    allowed={'foreground':{'inherit','manual'},'structures':{'inherit','auto','manual'},'stitch':{'inherit','auto','manual','separate'},'system':{'inherit','auto','manual'}}
    if set(modes)!=set(allowed) or any(v not in allowed[k] for k,v in modes.items()):raise ValueError('invalid stage control')
    changed_fg=modes['foreground']=='manual';changed_masks=changed_fg or modes['structures'] in ('auto','manual')
    if changed_fg and modes['structures']=='inherit':raise ValueError('Changed foreground requires fresh or explicit manual structures')
    if changed_masks and modes['stitch']=='inherit':raise ValueError('Changed pixels require new stitching')
    if (changed_masks or modes['stitch']!='inherit') and modes['system']=='inherit':raise ValueError('Changed input requires new system interpretation')
    arrays=original['context']['arrays'];valid=np.isfinite(arrays['data'])&np.isfinite(arrays['rms'])&(arrays['rms']>0)
    masks=apply_masks(original['masks'],p.get('structures',{}),valid) if modes['structures']=='manual' else original['masks']
    if changed_fg:
        fg=p.get('foreground',{});seed=pixels(fg.get('extent',[]));center=fg.get('center')
        if not seed.any():raise ValueError('Draw a foreground extent before refitting')
        if not isinstance(center,list) or len(center)!=2 or any(type(x) not in (int,float) or not np.isfinite(x) or not 0<=x<300 for x in center):raise ValueError('valid native center required')
        for name in ('protection','exclude','region'):pixels(fg.get(name,[]))
    active=set(masks)
    if modes['stitch']=='manual':validate_groups(p.get('stitch',[]),active)
    if modes['system']=='manual':
        systems=p.get('systems')
        if not isinstance(systems,list) or not systems or len(systems)>16:raise ValueError('Supply at least one system')
        for groups in systems:
            checked=validate_groups(groups,active)
            if modes['stitch'] in ('manual','separate'):
                partition=validate_groups(p['stitch'],active) if modes['stitch']=='manual' else []
                assigned={s for g in partition for s in g}
                partition+= [[s] for s in sorted(active-assigned)]
                allowed={tuple(sorted(g)) for g in partition}
                if any(tuple(g) not in allowed for g in checked):raise ValueError('System image groups conflict with the explicit stitch partition')
    return original,p,masks
