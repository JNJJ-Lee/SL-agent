"""Bounded, recorded cold-start expression acceptance. No grading or human reference."""
import gzip
import json
from pathlib import Path
import time
from expert_agent.core.llm_client import atomic_json, BudgetLedger
from expert_agent.autonomous_visual.runtime import Agent, sha, digest
from expert_agent.autonomous_visual.knowledge import KnowledgeConfig
from .environment import open_batch, validate_bundle, LaneClient
from .registry import Registry

BATCH='b-hybrid-20261126-01'


class RecordedClient(LaneClient):
    def __init__(self, client, directory, identity):
        super().__init__(client.config, client.root, credentials_root=client.credentials_root)
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.identity=identity;self.records=[]

    def complete(self,messages,tools=None,tool_choice='auto'):
        request=dict(messages=messages,tools=tools,tool_choice=tool_choice)
        text=json.dumps(request,ensure_ascii=False,allow_nan=False)
        if self.identity in text:raise ValueError('Private catalogue identity in request')
        index=len(self.records)+1;path=self.directory/f'request_{index:02}.json.gz'
        with path.open('xb') as f:f.write(gzip.compress(text.encode()))
        row=dict(index=index,request_sha256=sha(path));self.records.append(row)
        start=time.monotonic()
        try:
            reply,metadata=super().complete(messages,tools=tools,tool_choice=tool_choice)
            atomic_json(self.directory/f'reply_{index:02}.json',dict(reply=reply,metadata=metadata))
            row.update(status='replied',metadata=metadata)
            return reply,metadata
        except Exception as exc:
            row.update(status='failed',error_type=type(exc).__name__,reason=str(exc))
            raise
        finally:
            row['seconds']=time.monotonic()-start
            atomic_json(self.directory/'receipts.json',self.records)


def run(lane, attempt='v1'):
    if attempt not in ('v1','v2'):raise ValueError('Unknown frozen attempt')
    lane=Path(lane).resolve();base=lane/'outputs/hybrid_line_b'
    out=base if attempt=='v1' else base/'expression_v2'
    out.mkdir(parents=True,exist_ok=True)
    manifest_path=base/'input_manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    for p,h in manifest['source_files'].items():
        if sha(p)!=h:raise ValueError('Frozen input changed: '+p)
    binding=dict(input_manifest_sha256=sha(manifest_path),purpose='B environment and gated three-stage acceptance',budget_rmb=20)
    client=open_batch(lane,BATCH,binding)
    source_names=['experiments/hybrid_line_b/'+n for n in ('catalog.py','registry.py','system.md','environment.py','live_expression.py')]
    source_names += ['src/expert_agent/autonomous_visual/'+n for n in ('runtime.py','tools.py','hypotheses.py','evidence_refs.py')]
    protocol=dict(input_binding=binding,sources={p:sha(lane/p) for p in source_names},
        order=[['C250',1],['C104',1],['C250',2],['C104',2]],analysis_rounds=5,repair_rounds=1,max_tools=16,
        knowledge_profile='reviewed',experiment='engineering only, no ABC, no reference loading',batch=BATCH)
    protocol_path=out/'expression_protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf8'))!=protocol:raise ValueError('Expression protocol changed')
    else:atomic_json(protocol_path,protocol)
    results=[]
    for alias,repeat in protocol['order']:
        directory=out/'expression'/f'{alias}_r{repeat}'
        final=directory/'result.json'
        if final.exists():
            results.append(json.loads(final.read_text(encoding='utf8')));continue
        if directory.exists():raise ValueError('Unfinished run: inspect before retry, no automatic replay')
        case=next(x for x in manifest['cases'] if x['case']==alias)
        if sha(case['bundle_path'])!=case['bundle_sha256']:raise ValueError('Bundle changed')
        bundle=json.loads(Path(case['bundle_path']).read_text(encoding='utf8'));validate_bundle(bundle)
        directory.mkdir(parents=True)
        current=RecordedClient(open_batch(lane,BATCH,binding),directory/'provider',bundle['sample_id'])
        registry=Registry(lane,bundle,directory/'analysis/tools',knowledge_config=KnowledgeConfig(profile='reviewed'))
        agent=Agent(lane,bundle,directory/'analysis',current,registry=registry,max_rounds=5,max_repair_rounds=1,max_tools=16)
        agent.prompt_path=Path(__file__).with_name('system.md')
        print('START',alias,repeat,flush=True);start=time.monotonic();error=None
        try:state=agent.run()
        except Exception as exc:
            error=dict(type=type(exc).__name__,reason=str(exc))
            state=json.loads((directory/'analysis/analysis.json').read_text(encoding='utf8')) if (directory/'analysis/analysis.json').exists() else {'status':'failed','events':[]}
        row=dict(case=alias,repeat=repeat,status=state['status'],error=error,
            requests=len(current.records),replies=sum(x['status']=='replied' for x in current.records),
            tools=state.get('tool_count',0),validation_errors=[e['final_validation_error'] for e in state['events'] if e.get('final_validation_error')],
            seconds=time.monotonic()-start,scientific_accuracy_not_evaluated=True,ABC=None,
            batch_used_rmb=BudgetLedger(client.config,client.root).used(),protocol_sha256=sha(protocol_path))
        atomic_json(final,row);results.append(row);print('RESULT',json.dumps(row,ensure_ascii=False),flush=True)
        if error:break
    atomic_json(out/'expression_summary.json',dict(results=results,completed=sum(x['status']=='completed' for x in results),
        planned=4,batch_used_rmb=BudgetLedger(client.config,client.root).used(),batch_ceiling_rmb=20,
        model='deepseek-flash',scientific_acceptance=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',default='v1',choices=['v1','v2'])
    run(Path(__file__).resolve().parents[2],parser.parse_args().attempt)
