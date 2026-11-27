"""Stage-bound tools; exact pixels and full algorithm receipts remain program-owned."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import AtomEngine,file_sha
from expert_agent.autonomous_visual.evidence import mask_sha
from expert_agent.autonomous_visual.tools import spec,ToolRegistry
from expert_agent.vision.grouping_learning import describe_atom,ATOM_NAMES
from experiments.llm_first_arc_discovery.core import RawScene,box
from .context import compact

TEXT={'type':'string','minLength':1,'maxLength':1500}
IDS={'type':'array','items':{'type':'string'},'minItems':1,'maxItems':16,'uniqueItems':True}
BOUNDS={'type':'array','items':{'type':'integer'},'minItems':4,'maxItems':4}


def science_arguments(name,args,purpose):
    return {**args,'purpose':purpose}


def immutable_npz(path,arrays):
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if set(saved.files)!=set(arrays) or any(not np.array_equal(saved[k],v,equal_nan=True) for k,v in arrays.items()):
                raise ValueError('Same-version scientific archive changed')
    else:
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)


class NodeTools:
    def __init__(self,state,bundle,lane):
        self.s=state;self.bundle=bundle;self.lane=Path(lane)
        self.directory=state.directory/'tools';self.directory.mkdir(exist_ok=True)
        self.engine=None;self.engine_version=None;self.prepared=None;self.proposals={}
        self.pending_images=[];self.pending_versions={};self.view_version=None;self.view_paths=[]
        self.selections={'stitch':[],'system':[]};self.selection_versions={}
        self.offered_evidence=[]

    def definitions(self,node):
        common=[spec('inspect','查看原始局部图，附当前mask；需要时看传统残差或RMS。坐标原生xy、左下原点。',
                     {'bounds':BOUNDS,'plane':{'type':'string','enum':['raw','residual','rms']},'reason':TEXT}),
                spec('measure','按当前支持域测量。foreground比较原图/传统前景/残差；geometry测形态。',
                     {'structures':IDS,'kind':{'type':'string','enum':['geometry','foreground']},'reason':TEXT}),
                spec('knowledge','按当前疑问检索有来源科学知识。知识不是本例观测。',{'query':TEXT}),
                spec('read_evidence','重新读取同版本旧E的真实数据/图；field为空读取整体，可指定顶层字段。下次模型响应后才能引用。',
                     {'evidence':TEXT,'field':{'type':'string','maxLength':100}}),
                spec('record_claim','保存一条科学解释或无排名初判。evidence使用当前已看到的E编号。',
                     {'subject':{'type':'string','enum':sorted(self.s.active|set(self.s.relations['images'])|set(self.s.relations['systems'])|{'scene'})},'claim':TEXT,
                      'evidence':{**IDS,'items':{'type':'string','enum':self.offered_evidence or ['NO_EVIDENCE_REQUEST_INSPECTION']}}}),
                spec('end_node','完成当前节点；说明仍未解决的问题，不宣称科学准确率。',
                     {'reason':TEXT,'uncertainties':{'type':'array','items':TEXT,'maxItems':12}})]
        if node=='visual':
            common += [spec('restore_version','撤销像素修改：把历史版本重新发布为新版本，历史不覆盖。',
                         {'version':{'type':'integer','minimum':0},'reason':TEXT}),
                       spec('propose_region','在明确ROI内生成传统残差SNR连通域建议。算法建议不证明弧；必须先查看后选。',
                        {'bounds':BOUNDS,'snr':{'type':'number','minimum':1,'maximum':8},'reason':TEXT}),
                       spec('apply_region','使用已看过的区域提案：add增加新结构；replace替换指定结构。不能与其他有效结构重叠。',
                        {'proposal':TEXT,'structure':TEXT,'mode':{'type':'string','enum':['add','replace']},'reason':TEXT}),
                       spec('set_active','退出或恢复候选；历史像素不删除。',{'structure':TEXT,'active':{'type':'boolean'},'reason':TEXT}),
                       spec('split','把指定结构按矩形范围分成两个精确互斥子结构，不填空隙。',{'structure':TEXT,'bounds':BOUNDS,'reason':TEXT})]
        if node in ('stitch','system'):
            common += [spec('program_proposals','初判后查看旧算法提出的中性候选。隐藏排名，候选不代表真值。',{})]
        if node=='stitch':common += [spec('stitch','提出同一像假设；可重复调用保留竞争分组。间隙不填充。',{'structures':IDS,'reason':TEXT}),
                                            spec('select','选择当前节点首选/备选，可空表示无充分方案；不要求所有提议成立。',{'ids':{'type':'array','items':TEXT,'maxItems':8},'reason':TEXT})]
        if node=='system':common += [spec('system','提出一个透镜系统假设，由已注册I组成；内部不可共用S。',{'images':IDS,'reason':TEXT}),
                                            spec('select','保留一个或多个系统方案，可空弃权；不表示物理确认。',{'ids':{'type':'array','items':TEXT,'maxItems':8},'reason':TEXT})]
        if node in ('system','review'):common += [spec('revisit','提出一个影响结论的上游问题；全例最多一次回访。',
                                                                    {'target':{'type':'string','enum':['visual','stitch']},'reason':TEXT})]
        return common

    def members(self,ids):
        if not isinstance(ids,list) or not 1<=len(ids)<=16 or len(ids)!=len(set(ids)) or not set(ids)<=self.s.active:
            raise ValueError('Distinct active structure IDs required')
        return sorted(ids)

    def prepare_bundle(self):
        if not self.bundle:raise ValueError('No scientific bundle in synthetic workspace')
        if not self.s.active:raise ValueError('No active structures; report unresolved, do not invent')
        out=self.directory/f'context_V{self.s.version:04d}';out.mkdir(exist_ok=True)
        p=out/'atoms.npz';immutable_npz(p,{k:self.s.masks[k] for k in sorted(self.s.active)})
        full=np.logical_or.reduce([self.s.masks[k] for k in self.s.active])
        q=out/'context.npz'
        with np.load(self.bundle['private_context']['path'],allow_pickle=False) as z:ctx={k:z[k].copy() for k in z.files}
        ctx['full']=full;ctx['domain']=np.asarray(ctx['domain'],bool)|full
        immutable_npz(q,ctx)
        b=deepcopy(self.bundle);sid=b['sample_id']
        b['private_atoms']=dict(path=str(p),sha256=file_sha(p),sample_id=sid)
        b['private_context']=dict(path=str(q),sha256=file_sha(q),sample_id=sid)
        b['atom_registry']=[dict(atom_id=k,mask_key=k,sample_id=sid,pixels=int(self.s.masks[k].sum()),
                                 content_sha256=mask_sha(self.s.masks[k])) for k in sorted(self.s.active)]
        self.prepared=b;return b

    def ensure_engine(self):
        if self.engine is None or self.engine_version!=self.s.version:
            self.engine=AtomEngine(self.lane,self.prepare_bundle(),self.directory/f'algorithms_V{self.s.version:04d}')
            self.engine_version=self.s.version
            # Singletons are a neutral exhaustive fallback, never forced accepted groups.
            for sid in sorted(self.s.active):self.engine._register_image([sid],'node_singleton')
            self.engine._save()
        return self.engine

    def _image_rows(self):
        if not self.engine or self.engine_version!=self.s.version:return []
        return [dict(id=k,structures=v['atoms'],pixels=v['pixels']) for k,v in sorted(self.engine.images.items())]

    def _register_relations(self):
        e=self.ensure_engine()
        self.s.relations['images']={k:v['atoms'] for k,v in e.images.items()}
        self.s.relations['systems']={k:v['image_ids'] for k,v in e.system_candidates.items()};self.s.save()

    def packet(self,node):
        for key in ('stitch','system'):
            if self.selection_versions.get(key)!=self.s.version:self.selections[key]=[]
        if node in ('stitch','system') and self.s.active:self._register_relations()
        if self.view_version!=self.s.version:
            if self.view_version is not None:
                self.pending_images=[p for p in self.pending_images if self.pending_versions.get(p,self.view_version)==self.s.version]
            out=self.directory/f'views_V{self.s.version:04d}';out.mkdir(exist_ok=True)
            raw=self.s.scene.render(out/'raw.png',scale=2,grid=True)
            union=np.zeros((300,300),bool)
            for key in self.s.active:union|=self.s.masks[key]
            overlay=self.s.scene.render(out/'structures.png',scale=2,mask=union)
            im=Image.open(overlay['path']);draw=ImageDraw.Draw(im)
            for key in sorted(self.s.active):
                yy,xx=np.where(self.s.masks[key]);draw.text((int(xx.mean()*2),int((299-yy.mean())*2)),key,fill='yellow',stroke_width=1,stroke_fill='black')
            x,y=self.s.center;draw.ellipse((x*2-6,(299-y)*2-6,x*2+6,(299-y)*2+6),outline='cyan',width=2)
            im.save(overlay['path']);overlay['sha256']=file_sha(overlay['path'])
            eid=self.s.evidence('image',{'raw':raw,'overlay':overlay,'scope':'whole image and current structures'})
            self.view_paths=[raw['path'],overlay['path']];self.view_eid=eid;self.view_version=self.s.version
        structures=[]
        for k in sorted(self.s.active):
            yy,xx=np.where(self.s.masks[k]);structures.append(dict(id=k,pixels=len(xx),bounds=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]))
        recent=[(k,v) for k,v in self.s.receipts.items() if v['version']==self.s.version][-6:]
        text=dict(node=node,mask_version=self.s.version,target_center_xy=self.s.center.tolist(),
            coordinates='native xy integer pixels 0..299; lower-left; array[y,x]; display y reversed',
            structures=structures,excluded=sorted(set(self.s.masks)-self.s.active),image_evidence=self.view_eid,
            recent_evidence={k:dict(kind=v['kind'],value=compact(v['value'])) for k,v in recent},
            observations=[c for c in self.s.claims if c['version']==self.s.version][-5:],
            images=(self._image_rows() if node in ('system','review') or
                    any(c['node']=='stitch' and c['version']==self.s.version for c in self.s.claims) else []),
            systems=[dict(id=k,images=v) for k,v in sorted(self.s.relations['systems'].items())] if node in ('system','review') else [],
            upstream_nodes=self.s.nodes,selection=self.selections,
            pending_revisit=[r for r in self.s.revisits if r['status']=='requested'],
            instruction='Default views: raw then S overlay; cyan target marker. Extra views follow. Initial judgement before program_proposals. End using end_node.')
        extra=self.pending_images[:2];self.pending_images=self.pending_images[2:]
        paths=self.view_paths+extra;visible=[self.view_eid]
        for key,value in recent:
            view=value['value'].get('view',{}) if isinstance(value['value'],dict) else {}
            required=view.get('path')
            if not required or required in paths:visible.append(key)
        self.offered_evidence=list(dict.fromkeys(visible))
        text['recent_evidence']={k:v for k,v in text['recent_evidence'].items() if k in self.offered_evidence}
        # Keep queryable raw values on disk; cap per-receipt display rather than silently dropping evidence.
        for key,value in text['recent_evidence'].items():
            encoded=json.dumps(value,ensure_ascii=False)
            if len(encoded)>2400:text['recent_evidence'][key]={'excerpt':encoded[:2400],'truncated':True,'read_more':'read_evidence('+key+', field)'}
        text['available_evidence_now']=self.offered_evidence
        text['upstream_nodes']={k:{**v,'reason':v['reason'][:500],'uncertainties':[x[:250] for x in v['uncertainties'][:4]]} for k,v in self.s.nodes.items()}
        text['observations']=[{**c,'text':c['text'][:700]} for c in text['observations']]
        return dict(text=text,images=paths,version=self.s.version,evidence_ids=self.offered_evidence)

    def execute(self,node,name,args):
        definition=next((d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name),None)
        if definition is None:raise ValueError('Tool not allowed at this node')
        ToolRegistry._validate(args,definition)
        if name=='record_claim':
            if not set(args['evidence'])<=set(self.offered_evidence):raise ValueError('Use currently offered evidence IDs, or read_evidence first')
            self.s.claim(node,args['subject'],args['claim'],args['evidence']);return {'status':'saved','assertion_not_verified':True}
        if name=='end_node':
            self.s.finish(node,args['reason'],args['uncertainties']);return {'status':'completed','node':node}
        if name=='revisit':
            if self.s.revisits:raise ValueError('Revisit allowed once per case')
            self.s.revisits.append(dict(target=args['target'],reason=args['reason'],status='requested',from_node=node))
            self.s.save();return {'status':'requested','target':args['target']}
        if name=='select':
            key='images' if node=='stitch' else 'systems'
            if len(set(args['ids']))!=len(args['ids']) or not set(args['ids'])<=set(self.s.relations[key]):raise ValueError('Unknown/repeated selection')
            self.selections[node]=args['ids'];self.selection_versions[node]=self.s.version
            self.s.events.append(dict(operation='select',node=node,ids=args['ids'],reason=args['reason'],version=self.s.version));self.s.save()
            return {'status':'saved','preferred':args['ids'],'not_physical_confirmation':True}
        if name=='inspect':
            bounds=list(box(args['bounds']));plane=args['plane'];out=self.directory/f'inspect_{len(self.s.receipts)+1}.png'
            scene=self.s.scene if plane!='residual' else RawScene(self.s.arrays['residual'],self.s.arrays['rms'],self.s.header,{})
            union=np.zeros((300,300),bool)
            for k in self.s.active:union|=self.s.masks[k]
            view=scene.render(out,bounds=bounds,scale=min(6,max(1,600//max(bounds[2]-bounds[0],bounds[3]-bounds[1]))),
                              mask=union,plane='rms' if plane=='rms' else 'flux',grid=True)
            self.pending_images.append(view['path']);self.pending_versions[view['path']]=self.s.version
            return self.return_evidence('image',dict(view=view,plane=plane))
        if name=='read_evidence':
            old=self.s.resolve(args['evidence']);value=old['value']
            if args['field']:
                if not isinstance(value,dict) or args['field'] not in value:raise ValueError('Unknown top-level evidence field')
                value={args['field']:value[args['field']]}
            if isinstance(value,dict) and isinstance(value.get('view'),dict):
                path=value['view']['path'];self.pending_images.append(path);self.pending_versions[path]=self.s.version
            return self.return_evidence(old['kind'],value)
        if name=='measure':
            ids=self.members(args['structures'])
            if args['kind']=='geometry':
                rows={}
                for sid in ids:
                    features=describe_atom(self.s.masks[sid],self.s.arrays,self.s.center,float(self._psf()))
                    rows[sid]={ATOM_NAMES[i]:compact(float(features[i])) for i in (1,3,4,5,6,8,11,15)}
                result=dict(structures=rows,limitations='Geometry and nominal diagonal RMS; no source identity or foreground-fit uncertainty')
            else:
                from expert_agent.autonomous_visual.science import ScienceTools
                from expert_agent.autonomous_visual.knowledge import KnowledgeConfig
                sci=ScienceTools(self.lane,self.prepare_bundle(),self.directory/'science',knowledge_config=KnowledgeConfig(profile='reviewed',max_response_chars=4000,max_sections=1))
                result=compact(sci.execute('foreground_dependence',science_arguments('foreground_dependence',{'atom_ids':ids},args['reason'])))
            return self.return_evidence('measurement',result)
        if name=='knowledge':
            from expert_agent.autonomous_visual.science import ScienceTools
            from expert_agent.autonomous_visual.knowledge import KnowledgeConfig
            sci=ScienceTools(self.lane,self.bundle,self.directory/'knowledge',knowledge_config=KnowledgeConfig(profile='reviewed',max_response_chars=4000,max_sections=1))
            result=sci.execute('knowledge_search',science_arguments('knowledge_search',{'query':args['query']},args['query']))
            # Keep source-bound result on disk. Bounded text in active context.
            return self.return_evidence('knowledge',compact(result))
        if name in ('propose_region','apply_region','set_active','split','restore_version'):return self.region_action(name,args)
        if name=='program_proposals':
            if not any(c['node']==node and c['version']==self.s.version for c in self.s.claims):raise ValueError('Save initial judgement before program proposals')
            e=self.ensure_engine()
            if node=='stitch':result=e.query()
            else:
                ids=self.selections['stitch'] if self.selection_versions.get('stitch')==self.s.version else []
                if not ids:ids=sorted(e.images)[:16]
                result=e.systems(ids,generate=True,width=4)
            self._register_relations()
            # Neutral ID order; retain complete original ranking only in local archive.
            raw=self.directory/f'algorithm_receipt_{len(self.s.receipts)+1}.json';atomic_json(raw,result)
            values=self._image_rows() if node=='stitch' else [dict(id=k,images=v) for k,v in sorted(self.s.relations['systems'].items())]
            return self.return_evidence('proposal',{'candidates':values[:16],'count':len(values),'more_available':'ask specific stitch/system; all IDs in current registry','physical_probability':False})
        if name=='stitch':
            e=self.ensure_engine();result=e.stitch([self.members(args['structures'])]);self._register_relations()
            row=result['images'][0];return self.return_evidence('proposal',{'id':row['image_id'],'structures':row['atoms'],'support':'exact union; gaps not filled'})
        if name=='system':
            e=self.ensure_engine();result=e.systems(args['images'],generate=False,width=1);self._register_relations()
            row=result['requested_candidate'];return self.return_evidence('proposal',{'id':row['system_id'],'images':row['image_ids'],'physical_identity':'unconfirmed'})
        raise ValueError('Unknown action')

    def _psf(self):
        if not self.bundle:return 2.
        with np.load(self.bundle['private_context']['path'],allow_pickle=False) as z:return float(z['psf_fwhm'])

    def return_evidence(self,kind,result):
        eid=self.s.evidence(kind,result)
        return dict(status='returned',evidence=eid,kind=kind,result=compact(result))

    def region_action(self,name,args):
        if self.s.version>=3:raise ValueError('At most three pixel/active revisions per case')
        if name=='restore_version':
            version=args['version']
            if not 0<=version<self.s.version:raise ValueError('Need an earlier version')
            entry=next(x for x in self.s.events if x['operation']=='mask_version' and x['version']==version)
            with np.load(self.s.directory/f'masks/V{version:04d}.npz',allow_pickle=False) as z:
                self.s.masks={k:z[k].astype(bool) for k in z.files}
            self.s.active=set(entry['active']);self.s._advance(args['reason'])
            return {'status':'restored','version':self.s.version,'must_reinspect':True}
        if name=='set_active':
            self.s.set_active(args['structure'],args['active'],args['reason']);return {'status':'changed','version':self.s.version,'must_reinspect':True}
        if name=='propose_region':
            x0,y0,x1,y1=box(args['bounds']);roi=np.zeros((300,300),bool);roi[y0:y1,x0:x1]=True
            signal=np.divide(self.s.arrays['residual'],self.s.arrays['rms'],out=np.zeros((300,300)),where=self.s.scene.valid)
            labels,count=ndi.label(roi&self.s.scene.valid&(signal>=args['snr']),np.ones((3,3)))
            ids=sorted(range(1,count+1),key=lambda i:-int((labels==i).sum()))[:6]
            rows=[]
            for i in ids:
                pid='P'+str(len(self.proposals)+1);m=labels==i
                self.proposals[pid]=dict(mask=m,version=self.s.version)
                rows.append(dict(id=pid,pixels=int(m.sum())))
            path=self.directory/f'proposals_{len(self.s.receipts)+1}.png'
            overlay=self.s.scene.render(path,bounds=[x0,y0,x1,y1],scale=4,mask=np.isin(labels,ids))
            im=Image.open(path);draw=ImageDraw.Draw(im)
            for row in rows:
                yy,xx=np.where(self.proposals[row['id']]['mask']);draw.text(((xx.mean()-x0)*4,(y1-1-yy.mean())*4),row['id'],fill='yellow')
            im.save(path);overlay['sha256']=file_sha(path);self.pending_images.append(str(path));self.pending_versions[str(path)]=self.s.version
            return self.return_evidence('region_proposal',dict(candidates=rows,view=overlay,threshold=args['snr'],
                limitation='ROI-constrained residual/RMS connected components; selection bias; no foreground covariance; not lens identity'))
        if name=='apply_region':
            p=self.proposals.get(args['proposal'])
            if not p or p['version']!=self.s.version:raise ValueError('Unknown or stale region proposal')
            # Must be delivered before it can be acted on.
            if not any(r['kind']=='region_proposal' and r['consumed'] and any(x['id']==args['proposal'] for x in r['value']['candidates']) for r in self.s.receipts.values()):raise ValueError('Inspect proposed mask before applying')
            sid=self.s.change('new' if args['mode']=='add' else args['structure'],p['mask'],args['reason'])
            return {'status':'changed','structure':sid,'version':self.s.version,'must_reinspect':True}
        if name=='split':
            sid=args['structure']
            if sid not in self.s.active:raise ValueError('Unknown active structure')
            x0,y0,x1,y1=box(args['bounds']);inside=np.zeros((300,300),bool);inside[y0:y1,x0:x1]=True
            a=self.s.masks[sid]&inside;b=self.s.masks[sid]&~inside
            if not a.any() or not b.any():raise ValueError('Split needs two nonempty pieces')
            self.s.masks[sid]=a;new='S'+str(max(int(k[1:]) for k in self.s.masks)+1)
            self.s.masks[new]=b;self.s.active.add(new);self.s._advance(args['reason'])
            return {'status':'changed','structures':[sid,new],'version':self.s.version,'must_reinspect':True}
