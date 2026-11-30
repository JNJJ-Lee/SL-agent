"""Execute a user-owned correction in a NEW B run, using current scientific tools."""
import json,time,copy,shutil
from pathlib import Path
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json,BudgetLedger
from expert_agent.autonomous_visual.evidence import load_context
from expert_agent.autonomous_visual.algorithms import file_sha
from .human_guidance import validate,pixels,validate_groups
from .science_tools import ScienceTools


class GuidedTools(ScienceTools):
    def __init__(self,*args,guidance,parent,**kwargs):
        super().__init__(*args,**kwargs);self.guidance=guidance;self.parent=parent
        self.allowed_images=None

    def definitions(self,node):
        # Human pixels and partitions are authoritative. Read/measurement still work.
        blocked={'revisit'}
        if self.guidance['modes']['structures']!='auto':
            blocked.update({'apply_region','set_active','split','restore_version','choose_partition'})
        if self.guidance['modes']['stitch'] in ('manual','separate','inherit'):
            blocked.update({'propose_global_system'})
        return [d for d in super().definitions(node) if d['function']['name'] not in blocked]

    def prompt(self,node):
        return super().prompt(node)+'\nHuman-assisted execution: explicit masks and human upstream group assignments are fixed inputs, not proof of lensing. Do not change them. Use measured data to propose/select systems; no ABC label was supplied.'

    def global_candidates(self):
        rows=super().global_candidates()
        if self.allowed_images is not None:
            filtered=[r for r in rows if set(r.get('image_partition',[]))<=self.allowed_images]
            if len(filtered)!=len(rows):
                self.global_rows=filtered
                from .global_tools import brief
                self.global_evidence=self.s.evidence('human_partition_candidates',dict(candidates=[brief(r) for r in filtered],
                    meaning='Only hypotheses compatible with the explicit human image partition are offered; full registered alternatives remain in history.'))
            return self.global_rows
        return rows

    def packet(self,node):
        packet=super().packet(node)
        if self.allowed_images is not None and node=='system':
            text=packet['text'];text['images']=[r for r in text.get('images',[]) if r.get('id') in self.allowed_images]
            text['systems']=[r for r in text.get('systems',[]) if set(r.get('images',[]))<=self.allowed_images]
            text['human_fixed_image_partition']=sorted(self.allowed_images)
        return packet

    def execute(self,node,name,args):
        if name=='revisit':raise ValueError('Human version is fixed; request another human version rather than silently replacing it')
        if node=='system' and self.allowed_images is not None:
            if name=='system' and not set(args['images'])<=self.allowed_images:raise ValueError('Use only the human-prescribed image partition')
            if name in ('select','end_node'):
                for hid in args.get('ids',[]):
                    if not set(self.s.relations['systems'].get(hid,[]))<=self.allowed_images:raise ValueError('System contradicts human image partition')
        return super().execute(node,name,args)

    def human_node(self,node):
        mode=self.guidance['modes'][{'visual':'structures','stitch':'stitch','system':'system'}[node]]
        if mode=='auto':return None
        ids=[];actor='inherited' if mode=='inherit' else 'human'
        if node in ('stitch','system'):
            engine=self.ensure_engine()
            def image(group):return engine._register_image(group,'human_guidance')['image_id']
            if node=='stitch':
                if mode=='manual':groups=self.guidance['stitch']
                elif mode=='separate':groups=[[s] for s in sorted(self.s.active)]
                else:
                    old=self.parent['state'];oldids=old.get('nodes',{}).get('stitch',{}).get('decision',{}).get('ids',[])
                    groups=[old['relations']['images'][i] for i in oldids]
                assigned={s for g in groups for s in g}
                groups=groups+[[s] for s in sorted(self.s.active-assigned)]
                ids=list(dict.fromkeys(image(g) for g in groups))
                if mode in ('manual','separate'):self.allowed_images=set(ids)
            else:
                if mode=='manual':groupsets=self.guidance['systems']
                else:
                    old=self.parent['state'];preferred=old.get('nodes',{}).get('system',{}).get('decision',{}).get('ids',[])
                    groupsets=[[old['relations']['images'][i] for i in old['relations']['systems'][h]] for h in preferred]
                for groups in groupsets:
                    iids=[image(g) for g in validate_groups(groups,self.s.active)]
                    if self.allowed_images is not None and not set(iids)<=self.allowed_images:raise ValueError('Human system conflicts with specified stitch partition; edit the stitch step too')
                    ids.append(engine.systems(iids,generate=False,width=1)['requested_candidate']['system_id'])
            engine._save();self._register_relations()
            self.selections[node]=ids;self.selection_versions[node]=self.s.version
        decision=dict(actor=actor,outcome='selected' if ids or node=='visual' else 'deferred',ids=ids,version=self.s.version,
                      reason='Explicit user correction' if actor=='human' else 'Unchanged hash-bound parent version',
                      reason_codes=['investigation_complete'],upstream_policy='selected_or_reused',uncertainties=[])
        status='completed';uncertainties=[]
        if mode=='inherit':
            previous=self.parent['state'].get('nodes',{}).get(node,{})
            inherited=copy.deepcopy(previous.get('decision',{}))
            decision={**inherited,**{k:decision[k] for k in ('actor','ids','version')}}
            decision['inherited_from']=self.parent.get('token',{}).get('identity')
            decision.setdefault('reason','Inherited unchanged hash-bound parent input')
            status=previous.get('status','incomplete');uncertainties=copy.deepcopy(previous.get('uncertainties',inherited.get('uncertainties',[])))
            decision['uncertainties']=uncertainties
        self.s.nodes[node]=dict(version=self.s.version,status=status,uncertainties=uncertainties,reason=decision['reason'],decision=decision)
        self.s.events.append(dict(operation='human_guidance',node=node,version=self.s.version,mode=mode,ids=ids,actor=actor));self.s.save()
        return dict(node=node,status=status,calls=0,errors=0,seconds=0,actor=actor,final_version=self.s.version,records=[])


def execute(lane,payload,output,progress=lambda value:None):
    lane=Path(lane).resolve();output=Path(output).resolve()
    if not output.is_relative_to(lane/'outputs/hybrid_line_b') or output.exists():raise ValueError('Use a new B output directory')
    parent,p,masks=validate(lane,payload);started=time.monotonic();output.mkdir(parents=True)
    atomic_json(output/'guidance.json',p);modes=p['modes'];bundle=copy.deepcopy(parent['bundle']);method=parent['binding'].get('foreground_method','traditional')
    def step(text):progress(dict(status='running',current=text))
    step('核验原图、人工像素与版本')
    if modes['foreground']=='manual':
        from expert_agent.vision.foreground_review import ForegroundOverride
        from .portable import prepare_input
        fg=p['foreground'];exclude=pixels(fg.get('exclude',[]))|pixels(fg.get('protection',[]));region=pixels(fg.get('region',[]))
        if region.any():exclude|=~region
        override=ForegroundOverride(tuple(fg['center']),pixels(fg['extent']),exclude,p['source']['raw_sha256'])
        step('按人工指导重新拟合前景，并使用原有识别模型')
        extra=dict(manual_masks=masks,manual_psf=parent['context']['psf']) if modes['structures']=='manual' else {}
        obs,bundle=prepare_input(parent['raw'],output/'prepared',foreground_override=override,**extra)
        if bundle is None:raise ValueError('新前景下没有自动结构；请指定人工结构后重试')
        method=obs.data_quality.model_method
    ctx=load_context(bundle)
    base=parent['masks'] if modes['foreground']=='inherit' else {'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
    final_masks=masks if modes['structures']=='manual' else base
    with fits.open(parent['raw'],memmap=False) as h:header=h['VIS_FLUX'].header.copy()
    from .pipeline.state import Workspace
    run=output/'runs/C001_r1';state=Workspace(run,ctx['arrays'],base,ctx['center'],header)
    if modes['structures']=='manual':
        state.masks={k:v.copy() for k,v in final_masks.items()};state.active=set(final_masks);state._advance('human native-pixel correction; no automatic boundary recrop')
    program=(output/'prepared/program') if modes['foreground']=='manual' else parent['run']/'program'
    if program.is_dir():shutil.copytree(program,run/'program')
    binding=dict(bundle_path=bundle['bundle_file'],bundle_sha256=file_sha(bundle['bundle_file']),raw_fits_sha256=p['source']['raw_sha256'],foreground_method=method,fresh_foreground=modes['foreground']=='manual')
    atomic_json(run/'input_binding.json',dict(original=binding,human_guidance=dict(source=p['source'],file=str(output/'guidance.json'),sha256=file_sha(output/'guidance.json'))))
    from .live_batch import scientific_sources
    atomic_json(run/'executed_sources.json',scientific_sources(lane))
    tools=GuidedTools(state,bundle,lane,parent['raw'],method,modes['foreground']=='manual',guidance=p,parent=parent)
    from .environment import LaneClient
    from expert_agent.visual_workflow.client import VisionConfig
    cfg=VisionConfig(enabled=True,budget_rmb=20,max_calls=8,max_output_tokens=4096,timeout=120,experiment_id='human-'+output.name)
    from .portable_runtime import credentials_root
    credentials=credentials_root(lane)
    def client(node):step('自动'+{'visual':'结构调查','stitch':'拼接','system':'系统组合'}[node]);return LaneClient(cfg,output/'llm',credentials_root=credentials)
    from .joint_arc.run import orchestrate
    result=orchestrate(state,tools,client,run/'nodes',grade_enabled=True)
    calls=sum(r.get('calls',0) for rs in result['nodes'].values() for r in rs)
    cost=BudgetLedger(cfg,output/'llm').used()
    summary=dict(run=run.name,file=parent['raw'].name,workflow_completed=result['workflow_completed'],human_assisted=True,
                 status='completed' if result['workflow_completed'] else 'incomplete',seconds=time.monotonic()-started,model_calls=calls,estimated_RMB=cost,
                 grade=result.get('shadow_grade',{}).get('shadow_grade'),parent=p['source'])
    summary['statistics']=dict(calls=calls,cost_rmb=cost)
    atomic_json(run/'run_summary.json',summary)
    atomic_json(output/'summary.json',dict(target='human_guidance',runs=[summary],estimated_RMB=cost))
    atomic_json(output/'predictions_sealed.json',{str(f.relative_to(output)):file_sha(f) for f in sorted((output/'runs').rglob('*')) if f.is_file()})
    step('生成本人工版本的结果HTML')
    from .dashboard import collect_data,render_html,fingerprint
    data=collect_data(lane,dataset=output)
    page=render_html(data,{**fingerprint(lane),'meaning':'人工辅助结果；原自动记录保留；非自动准确率验证'})
    (output/'流程.html').write_text(page,encoding='utf8')
    summary['report_ready']=True;atomic_json(output/'completed.json',summary);progress(dict(status=summary['status'],current='人工版本重算完成',result=summary))
    return summary
