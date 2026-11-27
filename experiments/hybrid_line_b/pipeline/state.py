"""Program-owned pixel versions, observations, assertions and node states."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from experiments.llm_first_arc_discovery.core import RawScene


class Workspace:
    def __init__(self,directory,arrays,masks,center,header):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        if (self.directory/'state.json').exists():raise ValueError('Workspace already exists; never reset a run')
        self.arrays=arrays;self.center=np.asarray(center);self.header=header
        self.scene=RawScene(arrays['data'],arrays['rms'],header,{'input':'verified B raw'})
        self.masks={k:np.asarray(v,bool).copy() for k,v in masks.items()}
        self.active=set(masks);self.version=0;self.consumed=set();self.receipts={};self.claims=[]
        self.nodes={};self.events=[];self.relations={'images':{},'systems':{}};self.revisits=[]
        self.snapshot('verified old recognition')

    def save(self):
        atomic_json(self.directory/'state.json',dict(version=self.version,active=sorted(self.active),
            structures=sorted(self.masks),relations=self.relations,nodes=self.nodes,events=self.events,
            receipts=self.receipts,claims=self.claims,revisits=self.revisits,ABC=None,
            scientific_acceptance=False,coordinate='native xy; array[y,x]; origin lower-left'))

    def snapshot(self,reason):
        out=self.directory/'masks';out.mkdir(exist_ok=True);stem=out/f'V{self.version:04d}'
        union=np.zeros((300,300),bool)
        for sid in self.active:union|=self.masks[sid]
        if stem.with_suffix('.npy').exists():raise ValueError('Immutable mask version exists')
        np.save(stem.with_suffix('.npy'),union)
        np.savez_compressed(stem.with_suffix('.npz'),**self.masks)
        header=self.header.copy();header['BUNIT']='mask'
        fits.PrimaryHDU(union.astype(np.uint8),header).writeto(stem.with_suffix('.fits'))
        self.scene.render(stem.with_suffix('.png'),mask=union)
        self.events.append(dict(operation='mask_version',version=self.version,reason=reason,
                                active=sorted(self.active),downstream_invalidated=self.version>0))
        self.save()

    def _advance(self,reason):
        self.version+=1;self.relations={'images':{},'systems':{}}
        self.nodes={};self.snapshot(reason)

    def change(self,sid,mask,reason):
        if not isinstance(reason,str) or not reason.strip():raise ValueError('Reason required')
        m=np.asarray(mask)
        if m.shape!=(300,300) or not np.isin(m,[0,1]).all() or not m.any():raise ValueError('Nonempty binary native mask required')
        if sid not in self.masks and sid!='new':raise ValueError('Unknown structure')
        m=m.astype(bool)&self.scene.valid
        if not m.any():raise ValueError('No valid pixels')
        for key,other in self.masks.items():
            if key!=sid and key in self.active and (m&other).any():raise ValueError('Structure overlaps another active structure')
        if sid=='new':sid='S'+str(max([int(k[1:]) for k in self.masks],default=0)+1)
        elif np.array_equal(m,self.masks[sid]):raise ValueError('Mask unchanged')
        self.masks[sid]=m;self.active.add(sid);self._advance(reason);return sid

    def set_active(self,sid,active,reason):
        if sid not in self.masks or type(active) is not bool:raise ValueError('Unknown structure or active flag')
        if (sid in self.active)==active:raise ValueError('Active state unchanged')
        if not reason.strip():raise ValueError('Reason required')
        if active:
            if any((self.masks[sid]&self.masks[x]).any() for x in self.active):raise ValueError('Restoration overlaps current structure')
            self.active.add(sid)
        else:self.active.remove(sid)
        self._advance(reason)

    def evidence(self,kind,value):
        eid='E'+str(len(self.receipts)+1)
        self.receipts[eid]=dict(version=self.version,kind=kind,value=value,consumed=False)
        self.save();return eid

    def resolve(self,eid):
        if eid not in self.receipts:raise ValueError('Unknown evidence')
        item=self.receipts[eid]
        if item['version']!=self.version:raise ValueError('stale evidence')
        return item

    def claim(self,node,subject,text,evidence):
        if not text.strip() or not evidence:raise ValueError('Claim needs text and evidence')
        known=self.active|set(self.relations['images'])|set(self.relations['systems'])|{'scene'}
        if subject not in known:raise ValueError('Unknown claim subject')
        for eid in evidence:
            row=self.resolve(eid)
            if row['kind']=='assertion':raise ValueError('Saved assertion is not independent evidence')
            if not row.get('consumed'):raise ValueError('Evidence not yet consumed by model')
            if node not in row.get('consumed_by',[]):raise ValueError('Current role has not consumed this evidence')
        self.claims.append(dict(node=node,subject=subject,text=text,evidence=evidence,version=self.version,
                                status='agent_assertion_not_scientifically_verified'))
        self.save()

    def consume_view(self,version):self.consumed.add(version)

    def finish(self,node,reason,uncertainties):
        if self.version not in self.consumed:raise ValueError('Current modified view must be consumed')
        if not isinstance(reason,str) or not reason.strip():raise ValueError('End reason required')
        if not isinstance(uncertainties,list) or any(not isinstance(x,str) for x in uncertainties):raise ValueError('Explicit uncertainty list required')
        self.nodes[node]=dict(version=self.version,reason=reason,uncertainties=uncertainties,status='completed')
        self.save()
