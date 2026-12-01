"""Exact saved-pixel supplements, without expert labels or new inference calls."""
import hashlib,re
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .program_rating import FIELDS
from .program_rating_data import read,sha,measurement_sources
from .existing_rule_grading import make_document
from .scoped_rating import image_support


def load_saved(root,run_name):
    root=Path(root);run=root/'runs'/run_name
    state=read(run/'state.json');workflow=read(run/'workflow.json')
    if not workflow['workflow_completed']:raise ValueError('Incomplete saved workflow')
    original=read(run/'input_binding.json')['original'];bp=Path(original['bundle_path'])
    if sha(bp)!=original['bundle_sha256']:raise ValueError('Bundle drift')
    context=read(bp)['private_context'];cp=Path(context['path'])
    if sha(cp)!=context['sha256']:raise ValueError('Context drift')
    with np.load(cp,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('data','rms','model','residual')};center=z['center'].tolist();psf=float(z['psf_fwhm'])
    archive=run/'masks'/f"V{state['version']:04d}.npz"
    with np.load(archive,allow_pickle=False) as z:masks={k:z[k].astype(bool) for k in z.files}
    return run,state,workflow,original,arrays,center,psf,masks,archive


def measure(iid,members,arrays,center,psf,masks,method):
    mask=np.logical_or.reduce([masks[s] for s in members])
    doc,_=make_document(arrays,masks,center,{iid:members},psf,method)
    d=doc.structures[0].model_dump(mode='json')
    valid=np.isfinite(arrays['data'][mask])&np.isfinite(arrays['rms'][mask])&(arrays['rms'][mask]>0)&np.isfinite(arrays['residual'][mask])
    extra={'id','members','components','psf_fwhm','valid','mask_sha256'}
    return dict(id=iid,members=sorted(members),**{k:d[k] for k in FIELDS-extra},components=int(ndi.label(mask)[1]),psf_fwhm=psf,valid=bool(valid.all()),mask_sha256=hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest())


def extract(root,run_name,cached=None):
    run,state,workflow,original,arrays,center,psf,masks,archive=load_saved(root,run_name)
    images=state['relations']['images'];systems=state['relations']['systems']
    hs=[dict(id=h,images=systems[h]) for h in state['nodes']['system']['decision']['ids']]
    needed=sorted({i for h in hs for i in h['images']})
    binding=dict(raw_sha256=original['raw_fits_sha256'],state_sha256=sha(run/'state.json'),workflow_sha256=sha(run/'workflow.json'),
      mask_archive_sha256=sha(archive),bundle_sha256=original['bundle_sha256'],measurement_sources=measurement_sources(Path(__file__).resolve().parents[2]),
      extraction_sha256=sha(Path(__file__)),supplement_rule_sha256=sha(Path(__file__).with_name('scoped_rating.py')))
    if cached is not None:
        b=cached['binding']
        for k in ('raw_sha256','state_sha256','mask_archive_sha256','bundle_sha256','measurement_sources'):
            if b[k]!=binding[k]:raise ValueError('Cached original measurements drift: '+k)
        packet=cached['packet']
        if packet['hypotheses']!=hs:raise ValueError('Cached H drift')
    else:
        ims=[measure(i,images[i],arrays,center,psf,masks,original['foreground_method']) for i in needed]
        colours=[]
        for p in sorted((run/'colour').glob('*.json')):
            v=read(p);b=v.get('binding',{})
            if b.get('raw_sha256')!=original['raw_fits_sha256']:continue
            if any(s not in masks or hashlib.sha256(masks[s].astype('uint8').tobytes()).hexdigest()!=mh for s,mh in b.get('masks',{}).items()):continue
            colours.extend({k:e.get(k) for k in ('first','second','status','evidence_tier')} for e in v.get('relationship_audit',{}).get('component_pairs',[]) if e.get('evidence_tier')=='high_confidence')
        packet=dict(images=ims,hypotheses=hs,colours=colours)
    issues=[];unions=[];seen=set()
    # Bounded, canonical whole-H observed supports. No invented pixels or
    # physical I assignment; never search subsets until an A appears.
    candidates=[]
    for h in hs:
        members=tuple(sorted({s for i in h['images'] for s in images[i]}))
        if len(h['images'])>1:
            mask=np.logical_or.reduce([masks[s] for s in members]);digest=hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest()
            candidates.append((digest,members,h))
    for digest,members,h in sorted(candidates,key=lambda v:(v[0],v[2]['id'])):
        if digest in seen:continue
        seen.add(digest);iid='U'+str(len(unions)+1)
        im=measure(iid,members,arrays,center,psf,masks,original['foreground_method'])
        unions.append(dict(id=iid,parent_h=h['id'],source_images=h['images'],measurement=im))
        if len(unions)>=2:break
    for n,text in enumerate(workflow.get('grade',{}).get('unresolved',{}).get('system',[])):
        members=sorted(set(re.findall(r'(?<![A-Za-z0-9_])S[0-9]+(?![0-9A-Za-z_])',text))&set(masks))
        issues.append(dict(id='reported:'+str(n),kind='reported_question',members=members,status='unassessed',facts={},text=text))
    # At most six member removals per case, ordered before scoring outcomes.
    # Sensitivity is measured, not a claim that the member is ordinary origin.
    removals={};measurements={im['id']:im for im in packet['images']}
    measurements.update({u['id']:u['measurement'] for u in unions})
    member_snrs={}
    for im in measurements.values():
        if len(im['members'])<2:continue
        for s in sorted(im['members']):
            if s not in member_snrs:
                m=masks[s];rms=arrays['rms'][m];res=arrays['residual'][m]
                member_snrs[s]=float(res.sum()/np.sqrt((rms*rms).sum())) if np.isfinite(rms).all() and np.isfinite(res).all() and (rms>0).all() and len(rms) else None
            snr=member_snrs[s]
            if snr is not None and snr<=3.:
                removed_digest=hashlib.sha256(masks[s].astype('uint8').tobytes()).hexdigest()
                removals.setdefault((im['mask_sha256'],removed_digest),[]).append((s,im['id']))
    ablations=[]
    for key,aliases in sorted(removals.items())[:6]:
        s,iid=sorted(aliases)[0]
        im=measurements[iid];without=measure('ablation',[x for x in im['members'] if x!=s],arrays,center,psf,masks,original['foreground_method'])
        before=image_support(im)['scoped_support'];after=image_support(without)['scoped_support']
        facts=dict(before=before,without=after,member_snr=member_snrs[s]);ablations.append(dict(image=iid,member=s,**facts))
        if before is not None and after is not None and before-after>=.15 and after>=0:
            for s,iid in sorted(set(aliases)):
                issues.append(dict(id='dependency:'+iid+':'+s,kind='weak_member_dependency',members=[s],status='measured_tension',facts=facts,applies_to_image=iid))
    return dict(envelope=dict(observations=packet,issues=issues,observed_unions=unions),binding=binding,ablations=ablations,
      supplement_limits=dict(observed_unions=2,weak_member_ablations=6,unassessed_text_is_not_negative=True))
