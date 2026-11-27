"""Shared-budget opt-in expanded B-line validation; default prepares offline."""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
from expert_agent.core.llm_client import atomic_json,BudgetLedger
from expert_agent.autonomous_visual.algorithms import file_sha,digest
from experiments.hybrid_line_b.environment import open_batch,LaneClient
from experiments.hybrid_line_b.arc_deblend.prepare import prepare
from experiments.hybrid_line_b.arc_deblend.run import workspace
from experiments.hybrid_line_b.joint_arc.run import sources,orchestrate
from .tools import ActiveTools

BATCH='b-attachment-active-20261127-01'
BINDING=dict(purpose='blind attachment choice, reversible tool integration and expanded workflow validation',budget=20,date='2026-11-27',reference_policy='no user preference or human masks to model',max_cohort=20)

def prepare_cohort(lane,root):
    manifest=root/'inputs_manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text(encoding='utf8'))
        for p,h in m['source_files'].items():
            if file_sha(p)!=h:raise ValueError('Frozen input changed')
        return m
    rows=[];skips=[];bound={}
    aliases=list(dict.fromkeys(['C104','C006','C250','C030','C048']+['C'+str(i).zfill(3) for i in range(1,51)]))
    for alias in aliases:
        if len(rows)>=20:break
        try:
            m=prepare(lane,aliases=[alias],output=root/'inputprep'/alias)
            rows+=m['cases'];skips+=m['skipped'];bound.update(m['source_files'])
        except (ValueError,KeyError,FileNotFoundError) as exc:
            skips.append(dict(case=alias,error=type(exc).__name__,reason=str(exc)[:400]));print('SKIP',alias,str(exc)[:120],flush=True)
    result=dict(cases=rows,skipped=skips,source_files=bound,selection='C104/C006/C250/C030/C048 then ascending C001..C050, first20 passing raw and old-network checks; no expert-grade selection',known_development_cases=True,
        foreground='reused hash-bound traditional fit, not raw-to-end re-fit',reference_policy='No human references or grades supplied; evaluate only after all predictions sealed',decomposition_network=False)
    atomic_json(manifest,result);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--live',action='store_true');ap.add_argument('--attempt',type=int,choices=(1,2,3),default=1);args=ap.parse_args()
    lane=Path(__file__).resolve().parents[3];basepath=lane/'outputs/hybrid_line_b'
    root=basepath/({1:'attachment_active_20261127',2:'attachment_active_retry_20261127',3:'attachment_active_v3_20261127'}[args.attempt]);root.mkdir(exist_ok=True)
    if (root/'predictions_sealed.json').exists():raise ValueError('Predictions sealed; do not reopen')
    if args.attempt>=2 and not (root/'inputs_manifest.json').exists():
        atomic_json(root/'inputs_manifest.json',json.loads((lane/'outputs/hybrid_line_b/attachment_active_20261127/inputs_manifest.json').read_text(encoding='utf8')))
    m=prepare_cohort(lane,root)
    if not args.live:print(json.dumps(dict(cases=[r['case'] for r in m['cases']],skipped=len(m['skipped']),expected_RMB='12-20 inclusive of earlier probes; stop at20',cap_RMB=20)));return
    base=open_batch(lane,BATCH,BINDING,max_calls=8);bound=sources(lane)
    for name in ('global_consensus.py','global_tools.py','target_context.py','stitch_policy.py'):
        p=lane/'experiments/hybrid_line_b'/name;bound[str(p.relative_to(lane))]=file_sha(p)
    for folder in ('attachment_active','arc_attachments','peak_shape','scoped_handoff','closure_batch'):
        bound.update({str(p.relative_to(lane)):file_sha(p) for p in (lane/'experiments/hybrid_line_b'/folder).glob('*.py')})
    revision=digest(bound)[:12];record=dict(binding=BINDING,sources=bound,phases=ActiveTools.phase_plan,revisit=ActiveTools.revisit_plan,input_manifest_sha256=file_sha(root/'inputs_manifest.json'))
    protocol=root/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Executed protocol changed')
    atomic_json(protocol,record)
    for rel,h in bound.items():
        dest=root/'executed_sources'/revision/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((lane/rel).read_bytes());assert file_sha(dest)==h
    inherited=[]
    if args.attempt==3:
        for p in (basepath/'attachment_active_retry_20261127/runs').glob('*/workflow.json'):
            if json.loads(p.read_text(encoding='utf8')).get('workflow_completed'):inherited.append(p.parent.name.split('_')[0])
        atomic_json(root/'inherited_completed.json',dict(cases=inherited,source='attachment_active_retry_20261127',meaning='Previous protocol completed runs, not copied/relabelled as new protocol'))
    stop=None
    for row in m['cases']:
        if row['case'] in inherited:continue
        if BudgetLedger(base.config,base.root).used()>=19.5:stop='budget_reserve_for_current_case';break
        out=root/'runs'/(row['case']+'_r1')
        if out.exists():raise ValueError('Never overwrite a model run')
        state,old=workspace(lane,row,out);tools=ActiveTools(state,old.bundle,lane)
        atomic_json(out/'executed_sources.json',bound);atomic_json(out/'executed_protocol.json',dict(revision=revision,protocol=str(protocol),shared_batch=BATCH))
        def factory(node):return LaneClient(replace(base.config,max_output_tokens=4096),base.root,credentials_root=base.credentials_root)
        try:
            result=orchestrate(state,tools,factory,out/'nodes')
            errors=[e.get('error') for rs in result['nodes'].values() for r in rs for e in r.get('records',[])]
            if any(e in {'budget_exhausted','connection_error','missing_api_key'} for e in errors):stop='budget_or_service_error';break
        except Exception as exc:
            tools.record_interruption(getattr(state,'active_node','visual'),'tool_error',str(exc)[:500]);atomic_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)[:500]));stop='program_error';break
        print('FINISHED',row['case'],result['workflow_completed'],'budget_used',BudgetLedger(base.config,base.root).used(),flush=True)
    seal={str(p.relative_to(root)):file_sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
    atomic_json(root/'predictions_sealed.json',seal);atomic_json(root/'execution_stop.json',dict(reason=stop,used_RMB=BudgetLedger(base.config,base.root).used(),cap_RMB=20))
    print('SEALED',len(seal),'STOP',stop,flush=True)

if __name__=='__main__':main()
