"""Bounded fresh-context action loop; raw requests persist, model sees only current packet."""
import gzip
import json
import time
from pathlib import Path
from expert_agent.core.llm_client import atomic_json, LLMServiceError
from expert_agent.visual_workflow.client import image_block
from .prompts import COMMON,ROLE
from experiments.hybrid_line_b.process_records import record_event


def node_loop(state,tools,client,node,directory,limit):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    records=[];errors=0;last=[];started=time.monotonic();status='bounded_stop';progress=[]
    adaptive=hasattr(tools,'extension_reason')
    for index in range(8 if adaptive else limit):
        if index>=limit:break
        if adaptive and index==limit-2 and limit<8:
            reason=tools.extension_reason(node,records)
            if reason:
                previous=limit;limit=min(8,limit+2)
                state.events.append(dict(operation='budget_extension',node=node,from_calls=previous,to_calls=limit,reason=reason,actor='program',version=state.version));state.save()
        packet=tools.packet(node)
        closing=index==limit-1
        content=[{'type':'text','text':json.dumps({'current':packet['text'],'last_actions':last,
            'investigations_already_executed':progress[-12:],'remaining_calls':limit-index,
            'closeout_now':closing,'closeout_instruction':'Save judgements and uncertainties using tools, then end_node. No further investigation tools in last call.' if closing else 'Use evidence already returned; avoid repeating same inspection.'},ensure_ascii=False,allow_nan=False)}]
        content += [image_block(p) for p in packet['images']]
        prompt=tools.prompt(node) if hasattr(tools,'prompt') else COMMON+ROLE[node]
        messages=[{'role':'system','content':prompt}, {'role':'user','content':content}]
        definitions=tools.definitions(node)
        if closing:
            permitted={'end_node'}|set(getattr(tools,'final_decision_actions',()))
            definitions=[d for d in definitions if d['function']['name'] in permitted]
        elif index==limit-2 and limit>2:
            permitted={'record_claim','select','stitch','system','revisit','end_node'}
            permitted.update(getattr(tools,'closeout_actions',()))
            definitions=[d for d in definitions if d['function']['name'] in permitted]
        request=dict(messages=messages,tools=definitions,tool_choice='auto')
        with (directory/f'request_{index+1:02d}.json.gz').open('xb') as f:
            f.write(gzip.compress(json.dumps(request,ensure_ascii=False,allow_nan=False).encode()))
        try:reply,meta=client.complete(messages,tools=definitions,tool_choice='auto')
        except LLMServiceError as exc:
            records.append(dict(error=str(exc),metadata=getattr(exc,'metadata',{})));status='model_error';break
        state.consume_view(packet['version'])
        for eid in packet.get('evidence_ids',[]):
            receipt=state.resolve(eid);receipt['consumed']=True
            receipt.setdefault('consumed_by',[])
            if node not in receipt['consumed_by']:receipt['consumed_by'].append(node)
        if hasattr(tools,'after_consumed'):tools.after_consumed(node,packet)
        event=dict(reply=reply,metadata=meta,actions=[]);records.append(event);last=[]
        # Persist the model response before tool execution so an unexpected
        # program exception cannot erase an already charged model decision.
        atomic_json(directory/f'reply_{index+1:02d}.json',event)
        calls=reply.get('tool_calls') or []
        if not calls:
            errors+=1;last=[{'error':'Use tools to record_claim or end_node; free text is not a saved decision.'}]
        for call in calls[:4]:
            fn=call.get('function',{})
            operation_started=time.monotonic();version_before=state.version
            try:
                if fn['name'] not in {d['function']['name'] for d in definitions}:raise ValueError('Tool unavailable in current phase')
                result=tools.execute(node,fn['name'],json.loads(fn['arguments']))
            except (ValueError,KeyError,TypeError) as exc:
                errors+=1;result={'status':'rejected','error':str(exc)[:600],'saved_prior_work':True}
            event['actions'].append(dict(name=fn.get('name'),arguments=fn.get('arguments'),result=result))
            record_event(directory,node,fn.get('name'),fn.get('arguments'),result,
                         version_before,state.version,time.monotonic()-operation_started,index+1)
            progress.append(dict(name=fn.get('name'),arguments=fn.get('arguments'),status=result.get('status'),version=state.version))
            last.append(result)
            if node in state.nodes:break
        if len(calls)>4:
            errors+=len(calls)-4
            last.append({'status':'rejected','error':'At most four operations per response; remaining calls were not executed.'})
        atomic_json(directory/f'reply_{index+1:02d}.json',event)
        state.save()
        if node in state.nodes:status=state.nodes[node].get('status','completed');break
    if node not in state.nodes and hasattr(tools,'record_interruption'):
        error=records[-1].get('error','') if records else ''
        code=['budget_exhausted'] if status!='model_error' or error in ('budget_exhausted','call_limit') else ['model_error']
        if errors:code.append('tool_error')
        tools.record_interruption(node,code,'Program-observed '+status+'; calls='+str(len(records))+'; rejected operations='+str(errors)+'. No model closeout was accepted.')
        status='incomplete'
    result=dict(node=node,status=status,calls=len(records),errors=errors,seconds=time.monotonic()-started,
                final_version=state.version,records=records)
    atomic_json(directory/'result.json',result);return result
