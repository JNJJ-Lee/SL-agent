"""New authorized batch; shared20RMB, no reference content in model inputs."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from experiments.hybrid_line_b.environment import open_batch,LaneClient
from experiments.hybrid_line_b.arc_deblend.run import workspace
from experiments.hybrid_line_b.joint_arc.run import orchestrate,sources
from .tools import ClosureTools

BATCH='b-closure-20261126-01'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--retry-transport',action='store_true');parser.add_argument('--final-protocol',action='store_true');args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3];root=lane/'outputs/hybrid_line_b'/('closure_batch_v2_20261126' if args.final_protocol else 'closure_batch_retry_20261126' if args.retry_transport else 'closure_batch_20261126');root.mkdir(exist_ok=True)
    if (root/'predictions_sealed.json').exists():raise ValueError('Sealed: no further predictions')
    prior=lane/'outputs/hybrid_line_b/joint_arc_20261126/inputs_manifest.json'
    m=json.loads(prior.read_text(encoding='utf8'))
    for p,h in m['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Source input changed')
    manifest=dict(cases=m['cases'],source_files=m['source_files'],parent_sha256=file_sha(prior),known_development_cases=True,
        reference_policy='No human references in input packet; score only after all predictions sealed')
    atomic_json(root/'inputs_manifest.json',manifest)
    if not args.live:print(json.dumps(dict(cases=[r['case'] for r in m['cases']],expected_cost_RMB='3-8',cap_RMB=20,API=0)));return
    hashes=sources(lane)
    hashes.update({str(p.relative_to(lane)):file_sha(p) for p in (lane/'experiments/hybrid_line_b/closure_batch').glob('*.py') if p.name!='evaluate.py'})
    revision=digest(hashes)[:12];binding=dict(purpose='explicit closeout and handoff',budget=20,input_manifest=file_sha(root/'inputs_manifest.json'),
        max_calls_per_node=8,cohort=[r['case'] for r in m['cases']],revision=revision,development_only=True)
    budget_binding=binding
    if args.retry_transport or args.final_protocol:
        # Same account ledger and ceiling; never reset failed reservation charges.
        budget_binding=json.loads((lane/'.lensagent_llm/batches'/BATCH/'batch.json').read_text(encoding='utf8'))['binding']
        if budget_binding['cohort']!=binding['cohort'] or budget_binding['input_manifest']!=binding['input_manifest']:raise ValueError('Retry scope changed')
    base=open_batch(lane,BATCH,budget_binding,max_calls=8)
    atomic_json(root/'protocol.json',dict(binding=binding,sources=hashes))
    for rel,h in hashes.items():
        dest=root/'executed_sources'/revision/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((lane/rel).read_bytes())
        assert file_sha(dest)==h
    for record in m['cases']:
        if args.final_protocol and record['case'] not in ('C104','C250','C006'):continue
        out=root/'runs'/(record['case']+'_r1')
        if out.exists():raise ValueError('Never overwrite or retry evaluated run')
        state,old=workspace(lane,record,out);tools=ClosureTools(state,old.bundle,lane)
        atomic_json(out/'executed_sources.json',hashes)
        atomic_json(out/'executed_protocol.json',dict(revision=revision,shared_batch=BATCH,protocol=str(root/'protocol.json')))
        def factory(node):return LaneClient(replace(base.config,max_output_tokens=4096),base.root,credentials_root=base.credentials_root)
        try:orchestrate(state,tools,factory,out/'nodes')
        except Exception as exc:
            tools.record_interruption(getattr(state,'active_node','visual'),'budget_exhausted' if 'budget' in str(exc).lower() else 'tool_error',str(exc)[:600])
            atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:600]))
        if any(v.get('decision',{}).get('actor')=='program' and 'model_error' in v.get('decision',{}).get('reason_codes',[]) for v in state.nodes.values()):
            print('STOP: service/transport error; no further cases',flush=True);break
    seal={str(p.relative_to(root)):file_sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
    atomic_json(root/'predictions_sealed.json',seal)
    print(json.dumps(dict(sealed_files=len(seal),batch=BATCH),ensure_ascii=False))

if __name__=='__main__':main()
