"""Opt-in pixel deblend tools, consumed proposals and reversible exact partitions."""
import json
from pathlib import Path
import numpy as np
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from expert_agent.autonomous_visual.tools import spec,ToolRegistry
from experiments.hybrid_line_b.pipeline.tools import NodeTools,TEXT
from experiments.hybrid_line_b.pipeline.context import compact
from experiments.hybrid_line_b.mask_views import render_views
from .geometry import analyse,peak_candidates
from .render import diagnostic

PROMPT='''你研究的是旧结构支持域内部可能混合的紧致峰与延展弧。S是像素支持，不是物理像。
先在高清分S图自主检查是否混合；看到紧致亮峰可investigate_peak，但不强制每例修改。使用原生xy坐标，图中y向上。
几何工具排除所指峰邻域后拟合其他像素，不以它证明自己；圆/局部曲线是形态工具，不是临界曲线，也不能预测所有反像。
偏离弧带只能削弱“属于这段弧”，不能证明前景；弧上亮结、独立紧致像、径向结构、多个背景源均须保留可能。
几何未约束时不得照黄线删；原图/残差同曝光非独立证据。若需测量，measure；需要知识，knowledge。
诊断图依次显示RAW、原S、黄色拟合带、Q方案（绿=保留，橙=分出）；橙不等于污染。先看实际方案再choose_partition。
选择exclude会把分出子结构退出透镜候选但历史保留；separate_uncertain只拆分不排除；keep不改变像素。
选择需要具体理由和竞争解释。改后必须再看到新图再结束；若误伤用restore_version撤销。最多两次修改，拒绝强制造出干净Mask。
每次用工具保存record_claim及未决。结束节点只表示预算内调查完成，不表示分离正确。无可辨别信息可未决。
任何当前Q均须显式choose_partition；证据不足可keep并说明未决理由，不必修改像素。距离表明确两端实体：离弧带的距离不是离前景中心的距离。
'''


class DeblendTools(NodeTools):
    closeout_actions={'choose_partition','restore_version'}
    def __init__(self,*args):
        super().__init__(*args);self.partitions={};self.presented_proposals=set();self.diagnostics=[];self.overview_version=None

    def prompt(self,node):
        return PROMPT+('你负责独立复核。先看原图和当前分S，检查拆分是否损伤弧、是否应恢复；不要把主角色同意当证据。' if node=='review' else '你负责视觉调查和局部修订。')

    def definitions(self,node):
        allowed={'inspect','measure','knowledge','read_evidence','record_claim','end_node','restore_version'}
        result=[d for d in super().definitions('visual') if d['function']['name'] in allowed]
        ids=sorted(self.s.active)
        result += [spec('investigate_peak','查询指定S内一个峰及其与延展部分的几何/分割竞争。point为原生xy点，不能输入图上放大坐标。',
                   {'structure':{'type':'string','enum':ids or ['NONE']},
                    'point':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2},'reason':TEXT}),
                  spec('choose_partition','选择已经看到的Q：keep保留原样；separate_uncertain分出仍保留；exclude退出分出部分（保留历史）。',
                   {'proposal':{'type':'string','enum':sorted(self.partitions) or ['NONE']},
                    'decision':{'type':'string','enum':['keep','separate_uncertain','exclude']},'reason':TEXT})]
        return result

    def packet(self,node):
        packet=super().packet('visual')
        if self.overview_version!=self.s.version:
            view=render_views(self.s.arrays['data'],self.s.masks,sorted(self.s.active),self.s.center)
            path=self.directory/f'clear_V{self.s.version:04d}.png';view['all']['local']['outline'].save(path)
            # Update the whole-view receipt to the actual enhanced figure sent now.
            self.clear_path=str(path);self.overview_version=self.s.version
            self.s.receipts[self.view_eid]['value']['overlay']={'path':str(path),'sha256':file_sha(path),'bounds':view['local_bounds'],'mode':'individually colored exact mask'}
        packet['images'][1]=self.clear_path
        if self.view_eid in packet['text']['recent_evidence']:
            packet['text']['recent_evidence'][self.view_eid]={'kind':'image','value':compact(self.s.receipts[self.view_eid]['value'])}
        packet['text']['node']=node
        packet['text']['task']='Check mixture inside S; do not equate high total SNR or connectedness with single physical image.'
        packet['text']['local_peaks']={sid:peak_candidates(self.s.masks[sid],self.s.arrays,self._psf(),3) for sid in sorted(self.s.active)}
        packet['text']['diagnostics']=[x for x in self.diagnostics if x['version']==self.s.version][-2:]
        packet['text']['partition_dispositions']={pid:p.get('decision','pending_explicit_decision') for pid,p in self.partitions.items() if p['version']==self.s.version}
        self.next_presented=[]
        for pid,p in self.partitions.items():
            if p['version']==self.s.version and p['image_path'] in packet['images']:
                self.next_presented.append(pid)
        return packet

    def after_consumed(self,node,packet):
        self.presented_proposals.update(self.next_presented)

    def execute(self,node,name,args):
        if name=='end_node':
            pending=[pid for pid,p in self.partitions.items() if p['version']==self.s.version and not p.get('decision')]
            if pending:raise ValueError('Explicit disposition required for '+','.join(pending)+': choose keep with uncertainty reason, or a seen partition; no forced pixel edit')
        if name not in ('investigate_peak','choose_partition'):return super().execute('visual' if name=='restore_version' else node,name,args)
        schema=next(d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name)
        ToolRegistry._validate(args,schema)
        if name=='choose_partition':return self.choose(args,node)
        if len(self.diagnostics)>=3:raise ValueError('At most three local peak investigations per case')
        sid=args['structure']
        if sid not in self.s.active:raise ValueError('Unknown current structure')
        result=analyse(self.s.masks[sid],args['point'],self.s.arrays,self._psf())
        result['geometry']['distance_definitions']={
            'point_to_foreground_reference':dict(from_xy=args['point'],to_xy=self.s.center.tolist(),
                pixels=float(np.linalg.norm(np.asarray(args['point'])-self.s.center)),
                PSF_units=float(np.linalg.norm(np.asarray(args['point'])-self.s.center)/self._psf())),
            'point_to_selected_fitted_track':dict(pixels=result['geometry'].get('peak_distance_px'),
                PSF_units=result['geometry'].get('peak_distance_psf'),reference='leave-out fitted track, NOT foreground reference center')}
        eid='E'+str(len(self.s.receipts)+1)
        for proposal in result['proposals']:
            proposal['id']='Q'+str(len(self.partitions)+1)
            self.partitions[proposal['id']]=dict(**proposal,version=self.s.version,structure=sid,evidence=eid)
        out=self.directory/f'diagnostic_{len(self.diagnostics)+1}.png';view=diagnostic(self.s,sid,result,out)
        public=[{k:v for k,v in p.items() if k not in ('kept','separated')} for p in result['proposals']]
        receipt=self.return_evidence('deblend_diagnostic',dict(structure=sid,point=args['point'],geometry=result['geometry'],proposals=public,view=view))
        assert receipt['evidence']==eid
        for proposal in result['proposals']:
            p=self.partitions[proposal['id']];p['image_path']=view['path']
            archive=self.directory/(proposal['id']+'.npz')
            with archive.open('xb') as f:np.savez_compressed(f,kept=proposal['kept'],separated=proposal['separated'])
        self.pending_images.append(view['path']);self.pending_versions[view['path']]=self.s.version
        self.diagnostics.append(dict(version=self.s.version,structure=sid,geometry=result['geometry'],proposal_ids=[p['id'] for p in public],view=view))
        atomic_json(self.directory/'deblend_diagnostics.json',self.diagnostics)
        return dict(status='returned',evidence=eid,geometry=result['geometry'],proposals=public,
                    next='View diagnostic image in next response before choose_partition')

    def choose(self,args,node):
        p=self.partitions.get(args['proposal'])
        if not p:raise ValueError('Unknown proposal')
        if p['version']!=self.s.version:raise ValueError('stale partition')
        if args['proposal'] not in self.presented_proposals:raise ValueError('Proposal must be seen before selection')
        evidence=self.s.resolve(p['evidence'])
        if not evidence['consumed'] or node not in evidence.get('consumed_by',[]):raise ValueError('Proposal evidence must be seen by current role')
        decision=args['decision']
        if decision=='keep':
            p['decision']='keep'
            self.s.events.append(dict(operation='keep_partition',proposal=args['proposal'],reason=args['reason'],version=self.s.version));self.s.save()
            return {'status':'kept_original','version':self.s.version}
        if self.s.version>=2:raise ValueError('At most two revisions; restore if needed')
        sid=p['structure'];original=self.s.masks[sid]
        if not np.array_equal(p['kept']|p['separated'],original) or (p['kept']&p['separated']).any():raise ValueError('Partition conservation failed')
        new='S'+str(max(int(k[1:]) for k in self.s.masks)+1)
        self.s.masks[sid]=p['kept'].copy();self.s.masks[new]=p['separated'].copy()
        if decision=='separate_uncertain':self.s.active.add(new)
        self.s.events.append(dict(operation='choose_partition',proposal=args['proposal'],decision=decision,
            parent_structure=sid,separated_structure=new,reason=args['reason'],parent_version=self.s.version,
            physical_identity='unresolved; excluded from this arc candidate is not proof of foreground'))
        self.s._advance(args['reason'])
        return dict(status='changed',version=self.s.version,retained=sid,separated=new,decision=decision,
                    next='Must inspect new mask and retain or restore; all previous relations invalidated')
