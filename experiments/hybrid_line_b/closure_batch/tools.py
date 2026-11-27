from copy import deepcopy
from experiments.hybrid_line_b.joint_arc.tools import JointTools
from experiments.hybrid_line_b.pipeline.tools import TEXT
from expert_agent.autonomous_visual.tools import spec,ToolRegistry

CODES=['evidence_insufficient','no_stitch_needed','reuse_previous','budget_exhausted','tool_error','model_error','investigation_complete','no_supported_candidate']

class ClosureTools(JointTools):
    atomic_closeout=True
    def __init__(self,*args):
        super().__init__(*args);self.closed={}

    def definitions(self,node):
        definitions=super().definitions(node)
        definitions=[d for d in definitions if d['function']['name']!='end_node']
        definitions.append(spec('end_node','原子收尾：明确决定与原因；ids可多选，暂不选择须空。沿用须与上次同版本决定一致。',{
            'outcome':{'type':'string','enum':['selected','deferred','reused','incomplete']},
            'ids':{'type':'array','items':TEXT,'maxItems':8,'uniqueItems':True},
            'reason_codes':{'type':'array','items':{'type':'string','enum':CODES},'minItems':1,'maxItems':4,'uniqueItems':True},
            'reason':TEXT,'uncertainties':{'type':'array','items':TEXT,'maxItems':8},
            'upstream_policy':{'type':'string','enum':['selected_or_reused','exploratory','none']}}))
        return definitions

    def prompt(self,node):
        return super().prompt(node)+'''\n收尾必须end_node同时提交outcome、ids、reason_codes、reason、uncertainties、upstream_policy，不再把select与结束分成两个必需回合。
stitch/system可selected多个方案，也可deferred明确暂不选。无需拼接时selected单块I并标no_stitch_needed。
reused只能明确沿用上次同版本已提交方案，标reuse_previous；没有旧决定不能假装沿用。
预算/工具/服务问题导致未做完用incomplete，区分budget_exhausted/tool_error/model_error；证据不足用deferred+evidence_insufficient。不要把未完成写成科学否定。
system须说明upstream_policy：selected_or_reused只用上游明确保留I，exploratory允许探索未保留I但必须在reason说明为何越过上游未决。多方案不要求唯一答案。视觉/复核ids空，正常完成用selected+investigation_complete。
'''

    def packet(self,node):
        packet=super().packet(node)
        packet['text']['previous_decision']=self.closed.get(node)
        packet['text']['upstream_decision']=self.s.nodes.get('stitch',{}).get('decision') if node=='system' else None
        packet['text']['closeout_requirements']='end_node atomically saves explicit outcome/ids/reason_codes/reason/uncertainties/upstream_policy; multiple or deferred allowed. No implicit reuse.'
        return packet

    def record_interruption(self,node,code,reason):
        self.s.nodes[node]=dict(version=self.s.version,status='incomplete',reason=reason,uncertainties=['No completed model closeout'],
            decision=dict(outcome='incomplete',ids=[],reason_codes=code if isinstance(code,list) else [code],reason=reason,version=self.s.version,actor='program',upstream_policy='none'))
        self.selections[node]=[];self.selection_versions.pop(node,None);self.s.save()

    def execute(self,node,name,args):
        if name!='end_node':return super().execute(node,name,args)
        definition=next(d['function']['parameters'] for d in self.definitions(node) if d['function']['name']==name)
        ToolRegistry._validate(args,definition)
        ids=args['ids'];codes=args['reason_codes'];outcome=args['outcome']
        if 'no_stitch_needed' in codes and (node!='stitch' or outcome not in ('selected','reused') or not ids):raise ValueError('no_stitch_needed requires explicit singleton selection at stitch')
        if 'reuse_previous' in codes and outcome!='reused':raise ValueError('reuse_previous requires reused outcome')
        if 'no_supported_candidate' in codes and outcome!='deferred':raise ValueError('no_supported_candidate requires deferred outcome')
        if not args['reason'].strip():raise ValueError('Explicit reason required')
        if outcome in ('deferred','incomplete') and ids:raise ValueError('Deferred/incomplete must not publish selected IDs')
        if outcome=='deferred' and not set(codes)&{'evidence_insufficient','no_supported_candidate'}:raise ValueError('Deferred scientific reason required')
        if outcome=='incomplete' and not set(codes)&{'budget_exhausted','tool_error','model_error'}:raise ValueError('Incomplete operational reason required')
        if outcome=='reused':
            previous=self.closed.get(node)
            if not previous or previous['version']!=self.s.version or not previous['ids'] or set(previous['ids'])!=set(ids) or 'reuse_previous' not in codes:
                raise ValueError('No matching previous current-version decision')
        if node in ('stitch','system'):
            registry=self.s.relations['images' if node=='stitch' else 'systems']
            if not set(ids)<=set(registry) or len(ids)!=len(set(ids)):raise ValueError('Unknown/repeated decision IDs')
            if outcome in ('selected','reused') and not ids:raise ValueError('Selected/reused needs IDs; use deferred for none')
            if node=='stitch' and 'no_stitch_needed' in codes and any(len(registry[i])!=1 for i in ids):raise ValueError('No stitch requires singleton images')
            if node=='system' and ids:
                upstream=self.s.nodes.get('stitch',{}).get('decision',{})
                members={i for h in ids for i in registry[h]}
                approved=set(upstream.get('ids',[])) if upstream.get('outcome') in ('selected','reused') and upstream.get('version')==self.s.version else set()
                if args['upstream_policy']=='none':raise ValueError('System must state upstream handoff policy')
                if args['upstream_policy']=='selected_or_reused' and not members<=approved:raise ValueError('System uses unapproved upstream hypotheses; explicitly mark exploratory and explain')
        elif ids:raise ValueError('Visual/review decision IDs must be empty')
        # Parent validates pending Q review and consumption before any selection is published.
        result=super().execute(node,name,args)
        decision=dict(**deepcopy(args),version=self.s.version,actor='llm')
        if outcome=='reused':decision['reused_from']=deepcopy(self.closed[node])
        self.closed[node]=decision
        self.s.nodes[node]['decision']=decision
        self.s.nodes[node]['status']='incomplete' if outcome=='incomplete' else 'completed'
        if node in ('stitch','system'):
            self.selections[node]=list(ids);self.selection_versions[node]=self.s.version
        self.s.events.append(dict(operation='node_decision',node=node,version=self.s.version,decision=decision))
        self.s.save();return {**result,'status':self.s.nodes[node]['status'],'decision':decision}
