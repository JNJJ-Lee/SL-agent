"""Reference hypotheses and pinned, per-role candidate review in the whole chain."""
from expert_agent.portable_fonts import portable_font
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from expert_agent.autonomous_visual.tools import spec,ToolRegistry
from experiments.hybrid_line_b.pipeline.tools import NodeTools,TEXT
from experiments.hybrid_line_b.pipeline.prompts import COMMON,ROLE
from experiments.hybrid_line_b.arc_deblend.tools import DeblendTools
from experiments.hybrid_line_b.arc_deblend.render import diagnostic
from .geometry import investigate

GUIDANCE='''本批研究多弧段参照调查。S是旧识别像素，不是物理像真值；初步I/H也只是竞争假设。
怀疑某个S混有亮峰时，investigate_arc明确target和其他可信references（可多次调查不同参照假设），必须说明参照理由及竞争解释。
整个target不进入轨迹拟合；其他弧段不默认同源。工具拟合观测形态带，不是透镜质量模型/临界曲线，不保证预测全部反像。
若没有可信参照，references可空，此时只调查亮度分区，报告几何不适用；不能为了拟合乱并结构。
Q图绿=保留、橙=分出，橙不等于污染。先看图再逐Q选择。分区合理但身份不清时优先考虑separate_uncertain：拆成两个S且都保留，后续拼接/组合再比较；不要求先证明亮斑无关。
keep也必须指出方案边界问题或缺失证据。exclude仅退出分出部分，须更强证据。不要因身份未知而自动维持混合，也不能强制拆分。
距离注明两端：距拟合轨迹不是距前景中心。未约束几何不能作排除依据。原图/残差/模型同曝光相关，局部负对比不证明过减。
当前未决Q保持图片与测量；不要重复同一查看，除非说明新增信息。任何修改后必须看新版本；旧I/H失效，后续重新提出。
每个Q须显式处置才能结束视觉/复核。复核先比较当前原样与Q图，不能复述上游结论；若需像素修改用revisit回访visual，至多一次。ABC待校准，不生成正式等级。
收尾只保存当前新增结论：end_node reason尽量500字内、uncertainties最多4条；不要复写所有历史测量。每回复最多四项工具操作，必须为end_node留一项。
'''


class JointTools(DeblendTools):
    final_decision_actions={'choose_partition','select','revisit'}
    def __init__(self,*args):
        super().__init__(*args);self.reviewed={};self.history_evidence={}

    def prompt(self,node):return COMMON+ROLE[node]+GUIDANCE

    def definitions(self,node):
        result=NodeTools.definitions(self,node)
        # No unreviewed rectangle split or separate single-S peak path.
        result=[d for d in result if d['function']['name'] not in ('split',)]
        ids=sorted(self.s.active)
        if node=='visual':
            result.append(spec('investigate_arc','用其他弧段约束待查S；references是待检验参照假设，可空做独立分区。',
                {'target':{'type':'string','enum':ids or ['NONE']},
                 'references':{'type':'array','items':{'type':'string','enum':ids or ['NONE']},'uniqueItems':True,'maxItems':6},
                 'point':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2},'reason':TEXT}))
        if node in ('visual','review') and any(p['version']==self.s.version for p in self.partitions.values()):
            result.append(spec('choose_partition','先看Q图再选择；separate_uncertain拆开都保留。review仅keep，需修改请revisit visual。',
                {'proposal':{'type':'string','enum':[k for k,p in self.partitions.items() if p['version']==self.s.version]},
                 'decision':{'type':'string','enum':['keep','separate_uncertain','exclude'] if node=='visual' else ['keep']},'reason':TEXT}))
        return result

    def packet(self,node):
        if node in ('stitch','system','review') and self.bundle and self.s.active:self._register_relations()
        packet=super().packet(node)
        packet['text']['images']=self._image_rows()[:24]
        packet['text']['systems']=[dict(id=k,images=v) for k,v in list(self.s.relations['systems'].items())[:24]]
        packet['text']['task']='Follow node role; investigate target using OTHER explicitly chosen arc references; no automatic same-source assumption.'
        current=[(k,p) for k,p in self.partitions.items() if p['version']==self.s.version]
        # Small bounded candidate set, pinned even after generic recent-evidence window moves on.
        pinned=[]
        for pid,p in current:
            if p['image_path'] not in pinned:pinned.append(p['image_path'])
            eid=p['evidence']
            if eid not in packet['evidence_ids']:packet['evidence_ids'].append(eid)
            if eid not in self.offered_evidence:self.offered_evidence.append(eid)
        # A changed partition is historical, but reviewers must still see its rationale/boundary.
        for pid,p in list(self.partitions.items())[-4:]:
            if p.get('applied_version')!=self.s.version:continue
            key=(self.s.version,pid)
            if key not in self.history_evidence:
                self.history_evidence[key]=self.s.evidence('version_comparison',dict(view=dict(path=p['image_path'],sha256=file_sha(p['image_path'])),
                    original_version=p['version'],current_version=self.s.version,proposal=pid,
                    meaning='Historical proposed split; compare with current S overlay. Old Q cannot be applied again.'))
            eid=self.history_evidence[key];pinned.append(p['image_path'])
            packet['evidence_ids'].append(eid);self.offered_evidence.append(eid)
        packet['text']['changed_partition_history']=[dict(proposal=pid,original_version=p['version'],decision=p.get('decision'),
            current_version=self.s.version,evidence=self.history_evidence[(self.s.version,pid)]) for pid,p in self.partitions.items() if p.get('applied_version')==self.s.version]
        packet['images']=list(dict.fromkeys(packet['images'][:2]+pinned+packet['images'][2:]))[:6]
        # Generic pending images may be displaced by pinned Qs: never mark their receipts consumed.
        visible=[]
        for eid in dict.fromkeys(packet['evidence_ids']):
            value=self.s.resolve(eid)['value']
            required=value.get('view',{}).get('path') if isinstance(value,dict) else None
            if not required or required in packet['images']:visible.append(eid)
        packet['evidence_ids']=visible;self.offered_evidence=visible
        packet['text']['recent_evidence']={k:v for k,v in packet['text']['recent_evidence'].items() if k in visible}
        packet['text']['candidate_review']=[dict(id=k,target=p['structure'],references=p['references'],method=p['method'],
            kept=p['kept_measurement'],separated=p['separated_measurement'],
            decision=p.get('decision'),reviewed_by=self.reviewed.get(k,[]),evidence=p['evidence']) for k,p in current]
        self.next_presented=[k for k,p in current if p['image_path'] in packet['images']]
        packet['text']['available_evidence_now']=list(self.offered_evidence)
        packet['text']['evidence_top_level_fields']={eid:list(self.s.resolve(eid)['value']) for eid in self.offered_evidence if isinstance(self.s.resolve(eid)['value'],dict)}
        packet['text']['closeout_requirements']='Before end_node, explicitly choose each pending Q for this role. Final call still allows decision saving; no new investigation. keep may preserve uncertainty. A final-call pixel change cannot close before new view.'
        return packet

    def execute(self,node,name,args):
        if name in ('apply_region','set_active') and self.s.version>=2:
            raise ValueError('At most two pixel revisions; retain uncertainty or restore a historical version')
        if name=='end_node' and node in ('visual','review'):
            pending=[k for k,p in self.partitions.items() if p['version']==self.s.version and node not in self.reviewed.get(k,[])]
            if pending:raise ValueError('Explicit per-role Q review required: '+','.join(pending))
        if name=='choose_partition':
            schema=next((d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name),None)
            if schema is None:raise ValueError('Partition tool unavailable at current mask version; inspect new version before deciding again')
            ToolRegistry._validate(args,schema)
            result=self.choose(args,node)
            self.partitions[args['proposal']]['decision']=args['decision']
            if result['status']=='changed':self.partitions[args['proposal']]['applied_version']=self.s.version
            self.reviewed.setdefault(args['proposal'],[]).append(node)
            atomic_json(self.directory/'partition_review.json',self.reviewed)
            return result
        if name!='investigate_arc':return NodeTools.execute(self,node,name,args)
        schema=next(d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name)
        ToolRegistry._validate(args,schema)
        if len(self.diagnostics)>=3:raise ValueError('At most three reference investigations per case including revisit')
        target=args['target'];refs=args['references']
        if target in refs:raise ValueError('Target cannot be its own reference')
        reference=np.logical_or.reduce([self.s.masks[k] for k in refs]) if refs else np.zeros((300,300),bool)
        result=investigate(self.s.masks[target],reference,args['point'],self.s.arrays,self._psf())
        if getattr(self,'enable_peak_shape',False):
            from experiments.hybrid_line_b.peak_shape.tools import analyse
            blocked=np.logical_or.reduce([m for sid,m in self.s.masks.items() if sid in self.s.active and sid!=target]) if len(self.s.active)>1 else np.zeros_like(self.s.masks[target])
            shape=analyse(self.s.arrays,self.s.masks[target],args['point'],self._psf(),
                distance_map=result.get('distance_map'),extrapolated=bool(result['geometry'].get('point_outside_observed_track')),blocked=blocked)
            result['geometry']['shape_fit_status']=shape['status']
            result['geometry']['shape_fit_measurements']={k:v['measurement'] if v is not None else None for k,v in shape['fits'].items()}
            for p in shape['candidates']:
                proposal=dict(method='local_compact_shape_'+str(p['contour_sigma']),kept=p['arc'],separated=p['compact'],
                    interpretation='Shape partition even if reference extrapolated; both pieces remain source-identity unknown. Prefer separate_uncertain. Recovery is a separate conditional experiment.',
                    shape_counts=p['counts'],contamination_confirmed=False)
                for key in ('kept','separated'):
                    mask=proposal[key];noise=float(np.sqrt(np.square(np.asarray(self.s.arrays['rms'])[mask]).sum()))
                    proposal[key+'_measurement']=dict(pixels=int(mask.sum()),raw_sum=float(np.asarray(self.s.arrays['data'])[mask].sum()),
                        residual_diagonal_snr=float(np.asarray(self.s.arrays['residual'])[mask].sum()/noise) if noise else None)
                result['proposals'].append(proposal)
            result['geometry']['shape_partition_count']=len(shape['candidates'])
        result['geometry']['reference_ids']=refs;result['geometry']['reference_reason']=args['reason']
        result['geometry']['point_to_foreground_reference_psf']=float(np.linalg.norm(np.asarray(args['point'])-self.s.center)/self._psf())
        eid='E'+str(len(self.s.receipts)+1)
        for q in result['proposals']:
            q['id']='Q'+str(len(self.partitions)+1)
            self.partitions[q['id']]=dict(**q,version=self.s.version,structure=target,references=refs,evidence=eid)
        out=self.directory/f'diagnostic_{len(self.diagnostics)+1}.png'
        view=diagnostic(self.s,target,result,out)
        # Also render the precise reference supports, separate from target, in the same scene.
        refpath=self.directory/f'references_{len(self.diagnostics)+1}.png'
        union=reference|self.s.masks[target];y,x=np.where(union)
        bounds=[max(0,int(x.min())-8),max(0,int(y.min())-8),min(300,int(x.max())+9),min(300,int(y.max())+9)]
        self.s.scene.render(refpath,mask=reference,bounds=bounds,scale=max(2,min(8,480//max(bounds[2]-bounds[0],bounds[3]-bounds[1]))),grid=True)
        left=Image.open(out).convert('RGB');right=Image.open(refpath).convert('RGB');right.thumbnail((480,480))
        canvas=Image.new('RGB',(left.width+500,max(left.height,right.height+70)),(24,27,32));canvas.paste(left,(0,0));canvas.paste(right,(left.width+10,65))
        d=ImageDraw.Draw(canvas);f=portable_font('C:/Windows/Fonts/arial.ttf',14)
        d.text((left.width+10,10),'REFERENCE SUPPORTS: '+(','.join(refs) or 'NONE'),font=f,fill='white')
        d.text((left.width+10,32),'Same-source hypothesis; not confirmed. Native xy.',font=f,fill='white')
        canvas.save(out);view['sha256']=file_sha(out)
        view['reference_view']=str(refpath)
        public=[{k:v for k,v in q.items() if k not in ('kept','separated')} for q in result['proposals']]
        self.return_evidence('deblend_diagnostic',dict(structure=target,references=refs,point=args['point'],geometry=result['geometry'],proposals=public,view=view))
        for q in result['proposals']:
            p=self.partitions[q['id']];p['image_path']=view['path'];p['reference_image']=str(refpath)
            with (self.directory/(q['id']+'.npz')).open('xb') as f:np.savez_compressed(f,kept=q['kept'],separated=q['separated'])
        self.pending_images.extend([str(out),str(refpath)])
        self.pending_versions[str(out)]=self.s.version;self.pending_versions[str(refpath)]=self.s.version
        self.diagnostics.append(dict(version=self.s.version,structure=target,references=refs,geometry=result['geometry'],
            proposal_ids=[q['id'] for q in public],view=view))
        atomic_json(self.directory/'deblend_diagnostics.json',self.diagnostics)
        return dict(status='returned',evidence=eid,geometry=result['geometry'],proposals=public,
                    next='Compare Q figure; explicitly keep or split while retaining both if identity is unknown')
