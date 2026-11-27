"""Authorized B batch entrypoint. Default offline; --live explicitly enables model calls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.evidence import load_context
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from experiments.hybrid_line_b.environment import open_batch, LaneClient,validate_bundle
from .state import Workspace
from .tools import NodeTools
from .runner import node_loop

ORDER=('visual','stitch','system','review')
LIMITS=dict(visual=5,stitch=4,system=4,review=3)
BATCH='b-nodes-20261126-01'
CASES=('C006','C104','C250')


def require_open_batch(root):
    if (Path(root)/'predictions_sealed.json').exists():raise ValueError('Batch sealed; prediction after reference evaluation forbidden')


def orchestrate(state,tools,client_factory,directory,limits=None):
    limits=limits or LIMITS;directory=Path(directory);results={};revisited=False;attempt=0;start=0
    while True:
        for node in ORDER[start:]:
            state.nodes.pop(node,None)
            result=node_loop(state,tools,client_factory(node),node,directory/(str(attempt)+'_'+node),limits[node])
            results.setdefault(node,[]).append(result)
        requests=[r for r in state.revisits if r['status']=='requested']
        if not requests or revisited:break
        r=requests[0];r['status']='investigating';state.save()
        revisited=True;attempt+=1;start=ORDER.index(r['target'])
        # Invalidate decisions about the revisited scope even when its pixels stay unchanged.
        for node in ORDER[start:]:state.nodes.pop(node,None)
        for key in ('stitch','system'):
            if ORDER.index(key)>=start:tools.selections[key]=[];tools.selection_versions.pop(key,None)
    for r in state.revisits:
        if r['status']=='investigating':r['status']='investigated'
    complete=all(n in state.nodes and state.nodes[n]['version']==state.version for n in ORDER)
    grade=dict(ABC=None,status='awaiting_calibration' if complete else 'upstream_incomplete',
        preferred_systems=tools.selections['system'] if tools.selection_versions.get('system')==state.version else [],
        mask_version=state.version,unresolved={n:v['uncertainties'] for n,v in state.nodes.items()},
        meaning='Structured grading input only. Completion is not lens confirmation or scientific accuracy.')
    result=dict(nodes=results,revisit_executed=revisited,workflow_completed=complete,grade=grade)
    state.save();atomic_json(directory.parent/'workflow.json',result);atomic_json(directory.parent/'grading_input.json',grade)
    return result


def inputs(lane,alias,out):
    manifest=json.loads((lane/'outputs/hybrid_line_b/input_manifest.json').read_text(encoding='utf8'))
    record=next(x for x in manifest['cases'] if x['case']==alias)
    for p,h in manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Original source changed: '+p)
    if file_sha(record['bundle_path'])!=record['bundle_sha256']:raise ValueError('Bundle changed')
    bundle=json.loads(Path(record['bundle_path']).read_text(encoding='utf8'));validate_bundle(bundle)
    context=load_context(bundle)
    raw=next(p for p,h in manifest['source_files'].items() if h==record['raw_fits_sha256'])
    with fits.open(raw,memmap=False) as h:
        if not np.array_equal(h['VIS_FLUX'].data,context['arrays']['data'],equal_nan=True):raise ValueError('Raw flux changed')
        header=h['VIS_FLUX'].header.copy()
    masks={'S'+str(i):context['masks'][key] for i,key in enumerate(sorted(context['masks']),1)}
    state=Workspace(out,context['arrays'],masks,context['center'],header)
    atomic_json(out/'input_binding.json',dict(case=alias,original=record,
        structure_map={'S'+str(i):key for i,key in enumerate(sorted(context['masks']),1)},
        baseline='verified old recognition exact sampling partition; not physical image labels',
        decomposition=False))
    return state,NodeTools(state,bundle,lane)


def source_binding(lane):
    files=list((lane/'experiments/hybrid_line_b/pipeline').glob('*.py'))
    files += [lane/'experiments/hybrid_line_b/environment.py',lane/'src/expert_agent/autonomous_visual/algorithms.py',
              lane/'experiments/hybrid_line_b/process_records.py',
              lane/'src/expert_agent/visual_workflow/client.py']
    return {str(p.relative_to(lane)):file_sha(p) for p in files}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--case',choices=CASES)
    parser.add_argument('--repeat',type=int,default=1,choices=(1,2));args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3]
    root=lane/'outputs/hybrid_line_b/node_workflow';root.mkdir(exist_ok=True)
    if not args.live:
        checks=[]
        for alias in CASES:
            attempt=1
            while (root/'offline'/f'{alias}_a{attempt}').exists():attempt+=1
            state,tools=inputs(lane,alias,root/'offline'/f'{alias}_a{attempt}')
            packet=tools.packet('stitch');e=tools.ensure_engine()
            singletons=[k for k,v in sorted(e.images.items()) if len(v['atoms'])==1][:8]
            result=e.systems(singletons,generate=True,width=3)
            first=sorted(state.active)[:1]
            fg=tools.execute('visual','measure',{'structures':first,'kind':'foreground','reason':'offline matched-support adapter check'})
            knowledge=tools.execute('visual','knowledge',{'query':'foreground subtraction uncertainty and arc morphology'})
            checks.append(dict(case=alias,atoms=len(state.active),images=len(e.images),systems=len(result['candidates']),
                initial_context_chars=len(json.dumps(packet['text'],ensure_ascii=False)),image_count=len(packet['images']),
                foreground_status=fg['status'],knowledge_status=knowledge['status'],source_masks_verified=True,API=0))
        atomic_json(root/'offline_check.json',checks);print(json.dumps(checks,ensure_ascii=False));return
    require_open_batch(root)
    binding=dict(purpose='complete node workflow plus compact action interface',sources=source_binding(lane),
                 cohort=list(CASES),limits=LIMITS,budget=20)
    # A bounded engineering revision shares the original allocation; exact executed sources
    # are separately frozen. Never rewrite the first protocol or reset its budget ledger.
    batch_file=lane/'.lensagent_llm/batches'/BATCH/'batch.json'
    allocation=binding
    if batch_file.exists():
        allocation=json.loads(batch_file.read_text(encoding='utf8'))['binding']
        for key in ('purpose','cohort','budget'):
            if allocation[key]!=binding[key]:raise ValueError('Batch scope changed')
    base=open_batch(lane,BATCH,allocation,max_calls=8)
    revision=digest(binding['sources'])[:12]
    protocol=root/('protocol_'+revision+'.json')
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))!=binding:raise ValueError('Frozen batch protocol changed')
    else:
        atomic_json(protocol,binding)
        for rel,h in binding['sources'].items():
            target=root/'executed_sources'/revision/rel;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((lane/rel).read_bytes())
            if file_sha(target)!=h:raise ValueError('Source snapshot mismatch')
    # Output capacity is a transport limit, never a new allocation or reset of the shared ledger.
    def factory(role):return LaneClient(replace(base.config,max_output_tokens=2048),base.root,credentials_root=base.credentials_root)
    for alias in ([args.case] if args.case else CASES):
        out=root/'runs'/f'{alias}_r{args.repeat}'
        state,tools=inputs(lane,alias,out)
        atomic_json(out/'executed_sources.json',binding['sources'])
        atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(protocol),shared_batch=BATCH))
        try:
            result=orchestrate(state,tools,factory,out/'nodes')
            print(alias,'completed',result['workflow_completed'],'version',state.version,flush=True)
        except Exception as exc:
            atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:1000]))
            print(alias,'failed',type(exc).__name__,str(exc)[:200],flush=True)
            raise


if __name__=='__main__':main()
