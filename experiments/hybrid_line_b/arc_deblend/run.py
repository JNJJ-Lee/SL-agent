"""Explicitly authorized new20RMB batch. Defaults to offline preparation."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from expert_agent.autonomous_visual.evidence import load_context
from experiments.hybrid_line_b.environment import open_batch,LaneClient,validate_bundle
from experiments.hybrid_line_b.pipeline.state import Workspace
from experiments.hybrid_line_b.pipeline.runner import node_loop
from .prepare import prepare
from .tools import DeblendTools

BATCH='b-arc-deblend-20261126-01'


def sources(lane):
    files=list((lane/'experiments/hybrid_line_b/arc_deblend').glob('*.py'))
    files += [lane/'experiments/hybrid_line_b/pipeline'/name for name in ('state.py','runner.py','tools.py','context.py','prompts.py')]
    files += [lane/'experiments/hybrid_line_b/mask_views.py',lane/'experiments/hybrid_line_b/process_records.py',lane/'experiments/hybrid_line_b/environment.py',lane/'src/expert_agent/visual_workflow/client.py']
    files += [lane/p for p in ('experiments/llm_first_arc_discovery/core.py',
        'src/expert_agent/core/llm_client.py','scripts/infer_system_proposals_20261102.py',
        'src/expert_agent/vision/grouping_learning.py','src/expert_agent/vision/system_proposal_learning.py',
        'src/expert_agent/vision/group_relation_measurements.py',
        'outputs/grouping_learning_20261102/run01/models.json',
        'outputs/system_proposal_learning_20261102/run01/model_all_final.json',
        'outputs/system_proposal_learning_20261102/run01/runtime_numeric_binding.json')]
    files += list((lane/'src/expert_agent/autonomous_visual').glob('*.py'))
    return {str(p.relative_to(lane)):file_sha(p) for p in files}


def workspace(lane,record,out):
    bundle=json.loads(Path(record['bundle_path']).read_text(encoding='utf8'))
    if file_sha(record['bundle_path'])!=record['bundle_sha256']:raise ValueError('Input bundle changed')
    validate_bundle(bundle);context=load_context(bundle)
    masks={'S'+str(i):context['masks'][key] for i,key in enumerate(sorted(context['masks']),1)}
    state=Workspace(out,context['arrays'],masks,context['center'],fits.Header())
    atomic_json(out/'input_binding.json',dict(case=record['case'],original=record,
        structure_map={'S'+str(i):key for i,key in enumerate(sorted(context['masks']),1)},baseline='old verified response and exact native supports'))
    return state,DeblendTools(state,bundle,lane)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--case')
    parser.add_argument('--repeat',type=int,choices=(1,2,3),default=1);args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3];manifest=prepare(lane)
    root=lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    if not args.live:
        print(json.dumps({'cases':[r['case'] for r in manifest['cases']],'skipped':manifest['skipped'],'API':0},ensure_ascii=False));return
    if (root/'predictions_sealed.json').exists():raise ValueError('Batch sealed; no prediction after evaluation')
    selected=[r for r in manifest['cases'] if args.case is None or r['case']==args.case]
    if not selected:raise ValueError('Case not in frozen cohort')
    binding=dict(purpose='leave-peak-out local arc geometry and reversible deblend',cohort=[r['case'] for r in manifest['cases']],
        input_manifest=file_sha(root/'inputs_manifest.json'),budget=20,limits=dict(visual=8,review=4),max_edits=2)
    base=open_batch(lane,BATCH,binding,max_calls=8)
    source=sources(lane);revision=digest(source)[:12];snapshot=root/'executed_sources'/revision
    protocol=root/f'protocol_{revision}.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))!=dict(binding=binding,sources=source):raise ValueError('Frozen protocol changed')
    else:
        atomic_json(protocol,dict(binding=binding,sources=source))
        for rel,h in source.items():
            target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((lane/rel).read_bytes())
            if file_sha(target)!=h:raise ValueError('Snapshot mismatch')
    for record in selected:
        alias=record['case'];out=root/'runs'/f'{alias}_r{args.repeat}'
        state,tools=workspace(lane,record,out)
        atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(protocol),shared_batch=BATCH))
        atomic_json(out/'executed_sources.json',source)
        results={}
        try:
            for node,limit in [('visual',8),('review',4)]:
                client=LaneClient(replace(base.config,max_output_tokens=2048),base.root,credentials_root=base.credentials_root)
                result=node_loop(state,tools,client,node,out/'nodes'/('0_'+node),limit)
                results[node]=[result]
                print(alias,node,result['status'],'V',state.version,flush=True)
                if result['status']=='model_error':break
            # Geometry changes force an exact fresh downstream candidate registry. No grading inference.
            bridge={'status':'no_active_support'}
            if state.active:
                engine=tools.ensure_engine();tools._register_relations()
                singletons=[k for k,v in engine.images.items() if len(v['atoms'])==1][:12]
                systems=engine.systems(singletons,generate=True,width=3);tools._register_relations()
                bridge=dict(status='rebuilt',version=state.version,images=len(engine.images),systems=len(systems['candidates']),
                            meaning='program-only downstream replay; no LLM physical system selection')
            atomic_json(out/'downstream_replay.json',bridge)
            result=dict(nodes=results,workflow_completed=all(n in state.nodes for n in ('visual','review')),
                        target='local_deblend_only',grade=dict(ABC=None,preferred_systems=[],status='not_in_scope'),downstream=bridge)
            atomic_json(out/'workflow.json',result);state.save()
            print('DONE',alias,'version',state.version,'partitions',len(tools.partitions),'diagnostics',len(tools.diagnostics),flush=True)
        except Exception as exc:
            atomic_json(out/'failure.json',{'type':type(exc).__name__,'error':str(exc)[:1000]});raise


if __name__=='__main__':main()
