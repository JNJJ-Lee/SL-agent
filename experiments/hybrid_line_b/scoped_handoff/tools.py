from copy import deepcopy
from experiments.hybrid_line_b.closure_batch.tools import ClosureTools
from experiments.hybrid_line_b.joint_arc.tools import JointTools
from experiments.hybrid_line_b.pipeline.tools import TEXT

class ScopedTools(ClosureTools):
    enable_peak_shape=True
    phase_plan=[('stitch',4),('system',4),('visual',8),('stitch',8),('system',10),('review',6)]
    revisit_plan=[('visual',8),('stitch',8),('system',10),('review',6)]
    def __init__(self,*args):
        super().__init__(*args);self.authored=[];self.pending_drafts={}

    def definitions(self,node):
        ds=super().definitions(node)
        for d in ds:
            if 'bounds' in d['function']['parameters'].get('properties',{}):d['function']['parameters']['properties']['bounds']['description']='[x_min,y_min,x_max,y_max]，不是x范围接y范围；例如[10,20,30,40]。最小值须小于最大值，范围0..300。'
            if d['function']['name']!='end_node':continue
            p=d['function']['parameters']
            p['properties']['image_dispositions']={'type':'array','maxItems':8,'items':{'type':'object','additionalProperties':False,
                'properties':{'image_id':TEXT,'disposition':{'type':'string','enum':['single_independent','assembled_complete','unresolved']},'reason':TEXT},
                'required':['image_id','disposition','reason']}}
            d['function']['description']='保留多个假设或明确暂缓；image_dispositions逐I区分单块独立、已拼好不再合并、未决。理由范围不影响其他有效I。'
        return ds

    def prompt(self,node):
        return JointTools.prompt(self,node)+'''\n本批收尾：end_node提交outcome/ids/reason_codes/reason/uncertainties/upstream_policy。
保留多个竞争方案用selected；这只是保留工作假设，不是物理确认或唯一赢家。deferred仅用于当前没有值得保留的候选、或无法完成必要比较；理由必须具体。
拼接用image_dispositions逐个I记录：single_independent=该I是一个单独S；assembled_complete=该I由多个S组成且暂不再合并；unresolved=此I分组仍有疑问。可以在同次selected中混用。不要把局部无需拼接写成全局no_stitch_needed。
reused须同版本旧决定；incomplete明确预算/工具/模型原因。系统用selected_or_reused说明承接上游，或exploratory解释为何探索未选I。
系统比较的是当前数据下值得保留的形态/成员假设，允许保留A和B并具体注明缺少什么证据。physical_identity=unconfirmed只是候选类型，不是拒选指令；缺少红移/质量模型本身不禁止保留形态假设，也不保证其正确。
I表达同一幅像的碎片归属；H表达来自共同背景源的多像竞争解释。互相独立的源/系统分别写H，不能因为并列保留就塞入同一H。
visual/review收尾的ids必须为空；这两节点完成检查可用selected+investigation_complete，不表示选中I/H。bounds固定[x_min,y_min,x_max,y_max]，不要传[x_min,x_max,y_min,y_max]。
investigate_arc即使几何外推也可返回local_compact_shape候选，基于局部亮斑轮廓；橙色不等于污染，优先把两块分别保留供比较。扣除局部成分后的恢复候选不是原始观测，不可当作新确认弧。
不能因必须给答案而强选。若形态假设没有数据支持、普通前景解释占优或必要区分尚未完成，仍可暂缓；指出具体候选、反例和缺失测量。上游暂缓不禁止本节点做exploratory比较。
收尾预留最后两回合；剩余3回合时优先提交决定，有错误及时修正，不重复无新增信息的检查。
'''

    def packet(self,node):
        p=super().packet(node)
        p['text']['bounds_order']='[x_min,y_min,x_max,y_max]; x_min<x_max, y_min<y_max; limits 0..300. Do not concatenate x-range and y-range.'
        current=[x for x in self.authored if x['version']==self.s.version]
        p['text']['model_requested_hypotheses']=current[-12:]
        if 'task' in p['text']:p['text']['task']='Review current '+node+' hypotheses; preserve uncertainty, retain supported alternatives, distinguish image and system membership.'
        # Fresh-context packets must not forget model's own proposals behind a pool cap.
        hids=list(dict.fromkeys(self.selections.get('system',[])+[x['id'] for x in reversed(current) if x['kind']=='system']))
        pin=[dict(id=h,images=self.s.relations['systems'][h],origin='model_requested_or_selected') for h in hids if h in self.s.relations['systems']]
        p['text']['systems']=(pin+[r for r in p['text'].get('systems',[]) if r['id'] not in hids])[:32]
        iids=list(dict.fromkeys(self.selections.get('stitch',[])+[i for h in hids for i in self.s.relations['systems'].get(h,[])]+[x['id'] for x in reversed(current) if x['kind']=='stitch']))
        ipins=[dict(id=i,structures=self.s.relations['images'][i],pixels=int(sum(self.s.masks[s].sum() for s in self.s.relations['images'][i])),origin='model_requested_or_selected') for i in iids if i in self.s.relations['images']]
        p['text']['images']=(ipins+[r for r in p['text'].get('images',[]) if r['id'] not in iids])[:32]
        draft=self.pending_drafts.get(node)
        if draft and draft['version']==self.s.version:p['text']['pending_decision_draft']=draft
        p['text']['closeout_requirements']='end_node saves multiple work hypotheses, not confirmed identity. Use per-I image_dispositions; preserve valid selections and explain deferral specifically. Last two calls are for closeout/repair.'
        return p

    def execute(self,node,name,args):
        if name!='end_node':
            result=super().execute(node,name,args)
            if name in ('stitch','system') and result.get('status')=='returned':
                identifier=result.get('result',{}).get('id')
                if identifier:self.authored.append(dict(id=identifier,kind=name,version=self.s.version,evidence=result.get('evidence')))
            return result
        submitted=deepcopy(args);canonical=deepcopy(args);warnings=[]
        registry=self.s.relations['images' if node=='stitch' else 'systems'] if node in ('stitch','system') else {}
        rawids=args.get('ids',[]);valid=[i for i in rawids if isinstance(i,str) and i in registry] if isinstance(rawids,list) else []
        dispositions=canonical.pop('image_dispositions',[])
        codes=canonical.get('reason_codes',[])
        if node in ('visual','review') and isinstance(rawids,list) and rawids:
            warnings.append('视觉/复核收尾中的IDs仅留原文，不发布为I/H选择；这两个节点只记录调查结论。')
            canonical['ids']=[]
        if node=='system' and isinstance(rawids,list) and rawids and set(rawids)<=set(registry):
            upstream=self.s.nodes.get('stitch',{}).get('decision',{})
            approved=set(upstream.get('ids',[])) if upstream.get('outcome') in ('selected','reused') and upstream.get('version')==self.s.version else set()
            members={i for h in rawids for i in registry[h]}
            if canonical.get('upstream_policy')=='none' and members<=approved:
                warnings.append('所选H的I均来自上游保留集合，程序按成员事实标为selected_or_reused；原标记保留。')
                canonical['upstream_policy']='selected_or_reused'
            elif canonical.get('upstream_policy') in ('none','selected_or_reused') and not members<=approved:
                warnings.append('所选H使用上游未保留I；程序按真实成员关系标为exploratory，不冒称上游认可。模型原交接标记保留，探索理由须结合原文审查。')
                canonical['upstream_policy']='exploratory'
        if node=='system' and rawids==[] and canonical.get('upstream_policy')!='none':
            warnings.append('没有保留系统，交接策略仅作调查历史，当前已选交接记为none。')
            canonical['upstream_policy']='none'
        if isinstance(codes,list) and 'no_stitch_needed' in codes:
            warnings.append('旧全局no_stitch_needed未用于限制整组选择；局部无需拼接与已拼好须按I分别说明。')
            canonical['reason_codes']=[c for c in codes if c!='no_stitch_needed'] or ['investigation_complete']
        accepted_details=[]
        if isinstance(dispositions,list):
            for row in dispositions:
                if not isinstance(row,dict) or row.get('image_id') not in self.s.relations['images'] or row.get('disposition') not in ('single_independent','assembled_complete','unresolved') or not isinstance(row.get('reason'),str) or not row['reason'].strip():
                    warnings.append('部分逐像说明格式或编号不匹配，原始内容已保存，未影响合法选择。');continue
                if row['disposition']=='single_independent' and len(self.s.relations['images'][row['image_id']])!=1:
                    warnings.append(row['image_id']+'含多个S，不能标为单块独立；此项说明待澄清，选择仍保留。');continue
                if row['disposition']=='assembled_complete' and len(self.s.relations['images'][row['image_id']])==1:
                    warnings.append(row['image_id']+'只有一个S，已拼好标签需澄清；选择仍保留。');continue
                accepted_details.append(row)
        else:warnings.append('逐像说明不是列表，原始内容已保存。')
        try:result=super().execute(node,name,canonical)
        except (ValueError,KeyError,TypeError) as exc:
            draft=dict(operation='decision_draft',node=node,version=self.s.version,valid_ids=list(dict.fromkeys(valid)),
                invalid_ids=[i for i in rawids if i not in valid] if isinstance(rawids,list) else [],submitted_arguments=submitted,error=str(exc),status='not_final')
            self.pending_drafts[node]=draft;self.s.events.append(draft);self.s.save();raise
        d=self.s.nodes[node]['decision']
        d.update(submitted_arguments=submitted,validation_warnings=warnings,image_dispositions=accepted_details,
            support_facts=[dict(image_id=i,structures=self.s.relations['images'][i],support_kind='single_structure' if len(self.s.relations['images'][i])==1 else 'multi_structure') for i in valid if node=='stitch'])
        self.closed[node]=deepcopy(d);self.pending_drafts.pop(node,None);self.s.save()
        return {**result,'decision':d}
