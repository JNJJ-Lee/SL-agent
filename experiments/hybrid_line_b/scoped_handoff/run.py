"""Authorized scoped handoff batch; originals read-only, shared20RMB including failures."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from experiments.hybrid_line_b.environment import open_batch,LaneClient
from experiments.hybrid_line_b.arc_deblend.run import workspace
from experiments.hybrid_line_b.joint_arc.run import sources,orchestrate
from .tools import ScopedTools

BATCH='b-scoped-handoff-20261126-01'
CASES=('C104','C250','C006')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--live',action='store_true');ap.add_argument('--attempt',type=int,choices=(1,2),default=1);args=ap.parse_args()
    lane=Path(__file__).resolve().parents[3];root=lane/'outputs/hybrid_line_b'/('scoped_handoff_20261126' if args.attempt==1 else 'scoped_handoff_retry_20261126');root.mkdir(exist_ok=True)
    if (root/'predictions_sealed.json').exists():raise ValueError('Sealed batch; no further predictions')
    prior=lane/'outputs/hybrid_line_b/joint_arc_20261126/inputs_manifest.json'
    old=json.loads(prior.read_text(encoding='utf8'))
    for p,h in old['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Source input changed')
    rows=[next(r for r in old['cases'] if r['case']==case) for case in CASES]
    manifest=dict(cases=rows,source_files=old['source_files'],parent_sha256=file_sha(prior),known_development_cases=True,
        reference_policy='Known development references from earlier tasks; no labels or human images given to model; evaluate only after sealing all predictions')
    path=root/'inputs_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=manifest:raise ValueError('Input manifest changed')
    atomic_json(path,manifest)
    if not args.live:print(json.dumps(dict(cases=CASES,API=0,expected_RMB='4-10',cap_RMB=20,phases=ScopedTools.phase_plan)));return
    hashes=sources(lane)
    hashes['src/expert_agent/visual_workflow/client.py']=file_sha(lane/'src/expert_agent/visual_workflow/client.py')
    hashes.update({str(p.relative_to(lane)):file_sha(p) for folder in ('closure_batch','scoped_handoff') for p in (lane/'experiments/hybrid_line_b'/folder).glob('*.py')})
    revision=digest(hashes)[:12]
    binding=dict(purpose='scoped dispositions, retained hypotheses and bounded system investigation',cohort=list(CASES),
        budget=20,input_manifest=file_sha(path),revision=revision,phases=ScopedTools.phase_plan,revisit=ScopedTools.revisit_plan)
    budget_binding=binding
    if args.attempt==2:
        budget_binding=json.loads((lane/'.lensagent_llm/batches'/BATCH/'batch.json').read_text(encoding='utf8'))['binding']
        if budget_binding['cohort']!=binding['cohort'] or budget_binding['input_manifest']!=binding['input_manifest']:raise ValueError('Retry scope changed')
    base=open_batch(lane,BATCH,budget_binding,max_calls=12)
    atomic_json(root/'protocol.json',dict(binding=binding,sources=hashes))
    for rel,h in hashes.items():
        dest=root/'executed_sources'/revision/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((lane/rel).read_bytes());assert file_sha(dest)==h
    for row in rows:
        out=root/'runs'/(row['case']+'_r1')
        if out.exists():raise ValueError('Never overwrite a run')
        state,oldtools=workspace(lane,row,out);tools=ScopedTools(state,oldtools.bundle,lane)
        atomic_json(out/'executed_sources.json',hashes)
        atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(root/'protocol.json'),shared_batch=BATCH))
        def factory(node):return LaneClient(replace(base.config,max_output_tokens=4096),base.root,credentials_root=base.credentials_root)
        try:result=orchestrate(state,tools,factory,out/'nodes')
        except Exception as exc:
            tools.record_interruption(getattr(state,'active_node','visual'),'budget_exhausted' if 'budget' in str(exc).lower() else 'tool_error',str(exc)[:600])
            atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:600]));raise
        errors=[e.get('error') for rs in result['nodes'].values() for r in rs for e in r.get('records',[])]
        if set(errors)&{'budget_exhausted','connection_error','missing_api_key'}:
            print('STOP: budget/service error; unfinished cases remain explicit',flush=True);break
    seal={str(p.relative_to(root)):file_sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
    atomic_json(root/'predictions_sealed.json',seal)
    print(json.dumps(dict(sealed_files=len(seal),batch=BATCH),ensure_ascii=False))
if __name__=='__main__':main()
