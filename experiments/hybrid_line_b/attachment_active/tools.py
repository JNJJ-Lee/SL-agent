import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi
from expert_agent.autonomous_visual.algorithms import file_sha
from experiments.hybrid_line_b.scoped_handoff.tools import ScopedTools
from experiments.hybrid_line_b.arc_attachments.tools import analyse

class ActiveTools(ScopedTools):
    final_phase_index=0
    phase_plan=[('visual',8),('stitch',8),('system',8),('review',6)]
    revisit_plan=[('visual',6),('stitch',6),('system',6),('review',4)]

    def definitions(self,node):
        definitions=super().definitions(node)
        if node=='stitch':
            for d in definitions:
                if d['function']['name'] in ('select','end_node'):
                    d['function']['parameters']['properties']['ids']['maxItems']=24
                if d['function']['name']=='end_node':
                    d['function']['parameters']['properties']['image_dispositions']['maxItems']=24
        return definitions

    def prompt(self,node):
        return super().prompt(node)+'''\n本轮每个Q单独成图，图头Q编号及绿/橙像素数是程序事实，不能互换。attachment方案只是工作分区；不必证明橙色全是噪声才允许separate_uncertain。不得为迎合某种外观而强选。根据当前可用view/measure/investigate工具提出本地可执行的补查，不能只要求新望远镜后弃选。原图与传统残差同源。先完成已有Q处置，再提出新的调查。联合轨迹使用了原目标远离query部分，属于敏感性检查，不能当独立验证。'''

    def _individual(self,pid,p):
        if p.get('individual_view'):return
        y,x=np.where(p['kept']|p['separated']);h,w=p['kept'].shape
        bounds=[max(0,int(x.min())-8),max(0,int(y.min())-8),min(w,int(x.max())+9),min(h,int(y.max())+9)]
        scale=max(2,min(10,450//max(bounds[2]-bounds[0],bounds[3]-bounds[1])))
        path=self.directory/(pid+'_single.png');raw=self.s.scene.render(self.directory/(pid+'_raw.png'),bounds=bounds,scale=scale,grid=True)
        rgb=np.asarray(Image.open(raw['path']).convert('RGB')).copy();x0,y0,x1,y1=bounds
        for mask,color in [(p['kept'],(85,225,145)),(p['separated'],(255,167,68))]:
            crop=mask[y0:y1,x0:x1];edge=crop&~ndi.binary_erosion(crop);display=np.repeat(np.repeat(np.flipud(edge),scale,0),scale,1);rgb[display]=color
        out=Image.new('RGB',(rgb.shape[1],rgb.shape[0]+40),(24,27,32));out.paste(Image.fromarray(rgb),(0,40))
        ImageDraw.Draw(out).text((5,10),f"{pid} GREEN {p['kept'].sum()} / ORANGE {p['separated'].sum()}",font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15),fill='white');out.save(path)
        p['source_evidence']=p['evidence'];p['image_path']=str(path);p['individual_view']=True
        p['evidence']=self.s.evidence('partition_view',dict(view=dict(path=str(path),sha256=file_sha(path),bounds=bounds),proposal=pid,
            counts=dict(kept=int(p['kept'].sum()),separated=int(p['separated'].sum())),source_evidence=p['source_evidence'],meaning='Exact mask counts, not source identity'))

    def execute(self,node,name,args):
        before=set(self.partitions)
        result=super().execute(node,name,args)
        if name!='investigate_arc':return result
        base=[p for k,p in self.partitions.items() if k not in before and p['version']==self.s.version and p['structure']==args['target'] and p['method']=='local_compact_shape_1.5']
        if base:
            p=base[-1];refs=np.logical_or.reduce([self.s.masks[k] for k in args['references']]) if args['references'] else np.zeros_like(p['kept'])
            study=analyse(self.s.arrays,self.s.masks[p['structure']],p['separated'],refs,args['point'],self._psf())
            result['attachment_status']=study['status']
            existing={q['separated'].tobytes() for q in self.partitions.values() if q['version']==self.s.version}
            for q in study['candidates']:
                if q['method']!='morphology_only':continue
                separated=q['compact']|q['attachment']
                if separated.tobytes() in existing:continue
                existing.add(separated.tobytes());pid='Q'+str(len(self.partitions)+1)
                new=dict(version=self.s.version,structure=p['structure'],references=args['references'],evidence=p['evidence'],
                    method='attachment_'+str(q['width_psf'])+'PSF',kept=q['kept'],separated=separated,
                    geometry=dict(external=study['geometry_external'],joint=study.get('geometry_joint')),attachment_counts=q['counts'],contamination_confirmed=False)
                for key in ('kept','separated'):
                    m=new[key];noise=float(np.sqrt(np.square(self.s.arrays['rms'][m]).sum()))
                    new[key+'_measurement']=dict(pixels=int(m.sum()),raw_sum=float(self.s.arrays['data'][m].sum()),residual_diagonal_snr=float(self.s.arrays['residual'][m].sum()/noise) if noise else None)
                self.partitions[pid]=new
                np.savez_compressed(self.directory/(pid+'.npz'),kept=new['kept'],separated=new['separated'])
        for pid,p in self.partitions.items():
            if p['version']==self.s.version:self._individual(pid,p)
        self.s.save();return result

    def packet(self,node):
        requested=[path for path in self.pending_images if self.pending_versions.get(path,self.s.version)==self.s.version][:2]
        p=super().packet(node)
        current=[(k,q) for k,q in self.partitions.items() if q['version']==self.s.version]
        current.sort(key=lambda row:node in self.reviewed.get(row[0],[]))
        history=[q['image_path'] for q in self.partitions.values() if q.get('applied_version')==self.s.version][-1:]
        shown=current[:4];p['images']=list(dict.fromkeys(p['images'][:2]+requested+history+[q['image_path'] for k,q in shown]))
        displayed=[eid for eid,receipt in self.s.receipts.items() if receipt['version']==self.s.version and isinstance(receipt.get('value'),dict) and receipt['value'].get('view',{}).get('path') in p['images']]
        eids=list(dict.fromkeys(p['evidence_ids']+[q['evidence'] for k,q in shown]+displayed))
        visible=[]
        for eid in eids:
            v=self.s.resolve(eid)['value'];required=v.get('view',{}).get('path') if isinstance(v,dict) else None
            if not required or required in p['images']:visible.append(eid)
        p['evidence_ids']=visible;self.offered_evidence=visible
        p['text']['recent_evidence']={k:v for k,v in p['text']['recent_evidence'].items() if k in visible}
        p['text']['available_evidence_now']=visible
        p['text']['candidate_display']=[dict(id=k,kept=int(q['kept'].sum()),separated=int(q['separated'].sum()),seen_now=True) for k,q in shown]
        self.next_presented=[k for k,q in shown]
        return p
