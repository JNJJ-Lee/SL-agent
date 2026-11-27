"""Offline accounting includes interrupted/failed runs, not only finished workflows."""
from pathlib import Path
import json
import gzip
import sqlite3


def read(path,default=None):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def collect_runs(root):
    rows=[];total=dict(calls=0,tools=0,errors=0,prompt_tokens=0,completion_tokens=0,cost_rmb=0.,seconds=0.)
    for directory in sorted((Path(root)/'runs').iterdir()):
        if not directory.is_dir():continue
        state=read(directory/'state.json',{'version':0,'claims':[]})
        workflow=read(directory/'workflow.json',{})
        stats={k:0 for k in total};tools={};chars=[];images=[]
        events=[read(p) for p in sorted((directory/'nodes').rglob('reply_*.json'))]
        requests=list((directory/'nodes').rglob('request_*.json.gz'))
        stats['calls']=max(len(requests),len(events))
        for event in events:
            meta=event.get('metadata',{});usage=meta.get('usage',{})
            for key in ('prompt_tokens','completion_tokens'):stats[key]+=usage.get(key,0)
            stats['cost_rmb']+=meta.get('estimated_cost_rmb',meta.get('reserved_cost_rmb',0))
            for action in event.get('actions',[]):
                stats['tools']+=1;name=action['name'];tools[name]=tools.get(name,0)+1
                if action['result'].get('status')=='rejected':stats['errors']+=1
        for p in (directory/'nodes').rglob('result.json'):
            result=read(p);stats['seconds']+=result.get('seconds',0)
            # Result catches model errors / unexecuted overflow; do not drop them.
            for rec in result.get('records',[]):
                if 'error' in rec:
                    meta=rec.get('metadata',{})
                    for key in ('prompt_tokens','completion_tokens'):stats[key]+=meta.get('usage',{}).get(key,0)
                    stats['cost_rmb']+=meta.get('estimated_cost_rmb',meta.get('reserved_cost_rmb',0))
        result_errors=sum(read(p).get('errors',0) for p in (directory/'nodes').rglob('result.json'))
        stats['errors']=max(stats['errors'],result_errors)
        for p in requests:
            request=json.loads(gzip.decompress(p.read_bytes()))
            blocks=request['messages'][-1]['content']
            chars.append(sum(len(b.get('text','')) for b in blocks));images.append(sum(b['type']=='image_url' for b in blocks))
        statuses={k:[x['status'] for x in v] for k,v in workflow.get('nodes',{}).items()}
        row=dict(run=directory.name,workflow_completed=workflow.get('workflow_completed',False),
            mask_version=state['version'],node_status=statuses,statistics=stats,tools=tools,
            context_chars=dict(min=min(chars,default=0),max=max(chars,default=0),mean=sum(chars)/len(chars) if chars else 0),
            images_per_request=images,saved_claims=len(state.get('claims',[])),
            selected=workflow.get('grade',{}).get('preferred_systems',[]),ABC=None,
            protocol=read(directory/'executed_protocol.json',{'revision':'initial_unlabelled'}),
            failure=read(directory/'failure.json'),
            engine_rebuilt_versions=[p.name for p in (directory/'tools').glob('algorithms_V*')])
        rows.append(row)
        for k in total:total[k]+=stats[k]
    return rows,total


def ledger_usage(lane,batch):
    p=Path(lane)/'.lensagent_llm/batches'/batch/'budget.sqlite'
    # The lane runner deliberately rejects SQLite URI filenames; this is a local
    # ledger and SELECT-only accounting, so use its guarded plain path.
    with sqlite3.connect(p) as db:
        amount,count=db.execute('SELECT COALESCE(SUM(COALESCE(charged,reserved)),0),COUNT(*) FROM calls WHERE experiment=?',('B-'+batch,)).fetchone()
    return dict(estimated_or_reserved_rmb=amount,requests=count,ceiling_rmb=20,invoice=False)
