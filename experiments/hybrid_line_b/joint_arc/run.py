"""Authorized whole-chain batch; default offline, shared20RMB only with --live."""
import argparse
import json
from pathlib import Path
from dataclasses import replace
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from experiments.hybrid_line_b.environment import open_batch,LaneClient
from experiments.hybrid_line_b.arc_deblend.run import sources as prior_sources,workspace
from experiments.hybrid_line_b.pipeline.runner import node_loop
from .tools import JointTools

BATCH='b-joint-arc-20261126-01'
CASES=('C104','C030','C048','C250','C006')
LIMITS=dict(stitch=5,system=5,visual=8,review=5)


def orchestrate(state,tools,client_factory,directory,*,grade_enabled=True):
    directory=Path(directory);results={};counter=0;revisited=False;preliminary=[];final_system_completed=False
    review_enabled=getattr(tools,'review_enabled',True)
    required_nodes=('visual','stitch','system','review') if review_enabled else ('visual','stitch','system')
    phases=list(enumerate(getattr(tools,'phase_plan',[('stitch',3),('system',3),('visual',8),('stitch',5),('system',5),('review',5)])))
    phases=[(index,phase) for index,phase in phases if review_enabled or phase[0]!='review']
    final_phase_index=getattr(tools,'final_phase_index',3)
    while True:
        for index,(node,limit) in phases:
            if hasattr(tools,'call_limit'):limit=tools.call_limit(node,limit,revisited)
            if (not revisited and index==final_phase_index) or (revisited and node=='stitch'):
                for key in ('stitch','system'):tools.selections[key]=[];tools.selection_versions.pop(key,None)
            state.nodes.pop(node,None)
            state.active_node=node
            human=tools.human_node(node) if hasattr(tools,'human_node') else None
            if human is not None:
                result=human;results.setdefault(node,[]).append(result)
                target=directory/(str(counter)+'_'+node);target.mkdir(parents=True,exist_ok=False)
                atomic_json(target/'result.json',result);counter+=1
                if node=='system':final_system_completed=result['status']=='completed'
                state.save();continue
            client=client_factory(node)
            result=node_loop(state,tools,client,node,directory/(str(counter)+'_'+node),limit if getattr(tools,'atomic_closeout',False) else max(1,limit-1))
            counter+=1;results.setdefault(node,[]).append(result)
            # Reserve one of the ORIGINAL allowed calls for actual model closeout.
            # Decisions and closing are separate turns; never auto-invent an end reason.
            if result['status']=='bounded_stop':
                saved=tools.final_decision_actions;tools.final_decision_actions=set()
                try:result=node_loop(state,tools,client,node,directory/(str(counter)+'_'+node),1)
                finally:tools.final_decision_actions=saved
                counter+=1;results[node].append(result)
            if not revisited and index<min(2,final_phase_index):preliminary.append(dict(node=node,version=state.version,status=result['status']))
            if node=='system' and (revisited or index>=final_phase_index):final_system_completed=result['status']=='completed'
            print(state.directory.name,node,result['status'],'V',state.version,flush=True)
            if result['status']=='model_error' or (state.nodes.get(node,{}).get('decision',{}).get('actor')=='program' and 'model_error' in state.nodes[node]['decision'].get('reason_codes',[])):break
        requests=[r for r in state.revisits if r['status']=='requested']
        if result['status']=='model_error' or (state.nodes.get(node,{}).get('decision',{}).get('actor')=='program' and 'model_error' in state.nodes[node]['decision'].get('reason_codes',[])) or not requests or revisited:break
        request=requests[0];request['status']='investigating';revisited=True;state.save()
        final_system_completed=False
        phases=list(enumerate(getattr(tools,'revisit_plan',[('visual',8),('stitch',5),('system',5),('review',5)])))
        phases=[(index,phase) for index,phase in phases if review_enabled or phase[0]!='review']
        for node in ('visual','stitch','system','review'):state.nodes.pop(node,None)
    for r in state.revisits:
        if r['status']=='investigating':r['status']='investigated'
    complete=all(n in state.nodes and state.nodes[n]['version']==state.version and state.nodes[n].get('status')=='completed' for n in required_nodes)
    grade=dict(ABC=None,status='awaiting_calibration' if complete else 'upstream_incomplete',mask_version=state.version,
        preferred_systems=tools.selections['system'] if final_system_completed and tools.selection_versions.get('system')==state.version else [],
        unresolved={n:v['uncertainties'] for n,v in state.nodes.items()},meaning='Evidence handoff only; no formal ABC or physical confirmation')
    if not grade_enabled:grade['status']='disabled_by_user'
    final=dict(nodes=results,workflow_completed=complete,preliminary=preliminary,revisit_executed=revisited,
        target='reference_guided_whole_chain',grade=grade,required_nodes=list(required_nodes),
        review=dict(status='enabled' if review_enabled else 'disabled',
            reason='独立LLM争议复核暂时关闭；上游工具校验及回访保留。' if not review_enabled else '本次协议包含独立争议复核。',
            model_calls=sum(r.get('calls',0) for r in results.get('review',[]))))
    state.save();atomic_json(directory.parent/'workflow.json',final);atomic_json(directory.parent/'grading_input.json',grade)
    if grade_enabled and hasattr(tools,'finalize_grade'):
        final['shadow_grade']=tools.finalize_grade(grade,complete)
        atomic_json(directory.parent/'workflow.json',final)
    return final


def sources(lane):
    bound=prior_sources(lane)
    files=list((lane/'experiments/hybrid_line_b/joint_arc').glob('*.py'))+list((lane/'experiments/hybrid_line_b/pipeline').glob('*.py'))
    files+=list((lane/'experiments/hybrid_line_b').glob('*.py'))
    files += [lane/p for p in ('src/expert_agent/vision/structure_measurement.py','src/expert_agent/vision/curved_geometry.py')]
    bound.update({str(p.relative_to(lane)):file_sha(p) for p in files})
    return bound


def prepare(lane,root):
    previous=lane/'outputs/hybrid_line_b/arc_deblend_20261126/inputs_manifest.json'
    manifest=json.loads(previous.read_text(encoding='utf8'))
    for p,h in manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Source input changed')
    rows=[next(r for r in manifest['cases'] if r['case']==alias) for alias in CASES]
    out=dict(cases=rows,source_files=manifest['source_files'],prior_manifest_sha256=file_sha(previous),
        known_development_cases=True,selection='mixed C104; previously gated C030/C048/C006; compact/small-support C250; no ABC selection',
        reference_policy='Known historical partial references from prior batch; not blind; no human drawings supplied to model')
    path=root/'inputs_manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=out:raise ValueError('Frozen inputs changed')
    else:atomic_json(path,out)
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--case')
    parser.add_argument('--attempt',type=int,choices=(1,2,3,4),default=1);args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3];root=lane/'outputs/hybrid_line_b/joint_arc_20261126';root.mkdir(exist_ok=True)
    if (root/'predictions_sealed.json').exists():raise ValueError('Sealed batch: no prediction after evaluation')
    manifest=prepare(lane,root)
    if not args.live:print(json.dumps(dict(cases=CASES,API=0,budget=20,expected_cost_rmb='3-8')));return
    binding=dict(purpose='reference-guided arc investigation and whole workflow',cohort=list(CASES),
        input_manifest=file_sha(root/'inputs_manifest.json'),budget=20,limits=LIMITS,max_reference_investigations=3,max_edits=2,max_revisit=1)
    base=open_batch(lane,BATCH,binding,max_calls=8)
    hashes=sources(lane);revision=digest(hashes)[:12];snapshot=root/'executed_sources'/revision
    protocol=root/f'protocol_{revision}.json';record=dict(binding=binding,sources=hashes)
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Protocol changed')
    else:
        atomic_json(protocol,record)
        for rel,h in hashes.items():
            out=snapshot/rel;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((lane/rel).read_bytes())
            if file_sha(out)!=h:raise ValueError('Source snapshot failed')
    chosen=[r for r in manifest['cases'] if args.case is None or args.case==r['case']]
    if not chosen:raise ValueError('Not in cohort')
    for r in chosen:
        out=root/'runs'/(r['case']+'_r'+str(args.attempt))
        state,oldtools=workspace(lane,r,out);tools=JointTools(state,oldtools.bundle,lane)
        atomic_json(out/'executed_sources.json',hashes)
        atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(protocol),shared_batch=BATCH))
        def factory(node):return LaneClient(replace(base.config,max_output_tokens=4096),base.root,credentials_root=base.credentials_root)
        try:
            result=orchestrate(state,tools,factory,out/'nodes')
            print('DONE',r['case'],result['workflow_completed'],'V',state.version,flush=True)
        except Exception as exc:
            atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:1200]));state.save()
            print('FAILED',r['case'],type(exc).__name__,str(exc)[:250],flush=True)


if __name__=='__main__':main()
