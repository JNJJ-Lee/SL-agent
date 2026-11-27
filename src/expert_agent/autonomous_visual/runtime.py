"""Durable bounded multimodal native-tool conversation, independent of bbox workflow."""
from pathlib import Path
import hashlib,json,time
from ..core.llm_client import atomic_json
from ..visual_workflow.client import image_block
from ..visual_workflow.runtime import workflow_lock,clean_json
from ..core.llm_client import LLMServiceError


TRANSPORT_FIELDS=('enabled','vision_model','max_calls','max_output_tokens','budget_rmb',
                  'timeout','price_exchange_estimate','experiment_id')
KNOWN_PRESEND={'disabled','budget_required','call_limit','invalid_messages',
               'input_too_large','missing_api_key','budget_exhausted'}


def transport_binding(client):
    config=getattr(client,'config',None)
    return {key:getattr(config,key) for key in TRANSPORT_FIELDS if hasattr(config,key)} if config is not None else None

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def public(value):
    if isinstance(value,dict):
        return {k:public(v) for k,v in value.items() if not k.endswith('_path') and k not in ('path','uri','sample_id') and not k.startswith('private')}
    if isinstance(value,list):return [public(v) for v in value]
    return value

def tool_result_status(result):
    """Use the underlying measurement status for legacy tool envelopes."""
    measurement = result.get('measurement')
    if isinstance(measurement, dict) and 'status' in measurement:
        return measurement['status']
    return result.get('measurement_status', result.get('status'))

class Agent:
    def __init__(self,root,bundle,directory,client,*,registry=None,knowledge_config=None,max_rounds=8,max_tools=24,deadline_seconds=1800,max_repair_rounds=0):
        self.root=Path(root);self.bundle=bundle;self.directory=Path(directory);self.client=client
        self.directory.mkdir(parents=True,exist_ok=True)
        if not 2<=max_rounds<=8 or not 1<=max_tools<=32 or not 10<=deadline_seconds<=10800:raise ValueError('Invalid bounded limits')
        self.max_rounds=max_rounds;self.max_tools=max_tools;self.deadline_seconds=deadline_seconds
        if type(max_repair_rounds) is not int or not 0<=max_repair_rounds<=2:raise ValueError('Bounded validation repair rounds required')
        self.max_repair_rounds=max_repair_rounds
        cap=getattr(getattr(client,'config',None),'max_calls',None)
        if cap is not None and self.max_rounds+self.max_repair_rounds>cap:
            raise ValueError('Analysis plus repair rounds exceed the client call limit')
        if registry is None:
            from .tools import ToolRegistry
            registry=ToolRegistry(self.root,bundle,self.directory/'tools',knowledge_config=knowledge_config)
        if knowledge_config is not None:
            from dataclasses import asdict
            if not hasattr(registry,'knowledge_binding') or registry.knowledge_binding()['config']!=asdict(knowledge_config):
                raise ValueError('Registry knowledge configuration mismatch')
        self.registry=registry
        self.prompt_path=Path(__file__).with_name('system.md')
    def run(self):
        with workflow_lock(self.directory):return self._run()
    def _run(self):
        path=self.directory/'analysis.json';schema=self.registry.definitions()
        identity={'sample_id':self.bundle['sample_id'],'bundle_sha256':digest(self.bundle),'prompt_sha256':sha(self.prompt_path),'tool_schema_sha256':digest(schema),'runtime_sha256':sha(__file__),'limits':[self.max_rounds,self.max_tools,self.deadline_seconds],
                  'knowledge':self.registry.knowledge_binding() if hasattr(self.registry,'knowledge_binding') else None,
                  'max_repair_rounds':self.max_repair_rounds,'transport':transport_binding(self.client)}
        if path.exists():
            state=json.loads(path.read_text(encoding='utf8'))
            if state['binding']!=identity:raise ValueError('Analysis binding changed: new run directory required')
            if state['status']=='completed':return state
            if state.get('api_pending') and 'pending_reply' not in state:raise RuntimeError('Unconfirmed API outcome: no automatic retry')
        else:
            images=[];receipts=[]
            for entry in self.bundle['images']:
                if entry.get('status')!='available':continue
                if sha(entry['png_path'])!=entry['sha256']:raise ValueError('Input PNG changed')
                images.append({'type':'text','text':json.dumps({'image_type':entry['image_type'],'metadata':public(entry.get('metadata',{}))},ensure_ascii=False)})
                images.append(image_block(entry['png_path']));receipts.append({'image_type':entry['image_type'],'sha256':entry['sha256']})
            atoms=public(self.bundle.get('atom_registry',[]))
            if hasattr(self.registry, 'initial_context'):
                images.insert(0, {'type':'text','text':json.dumps(self.registry.initial_context(receipts),ensure_ascii=False)})
            content=[{'type':'text','text':json.dumps({'sample_id':'Q1-VIS-case','atom_registry':atoms,'coordinate_contract':self.bundle.get('coordinate_contract'),
                'execution_limits':{'analysis_responses':self.max_rounds,'repair_responses':self.max_repair_rounds,'tools':self.max_tools,'deadline_seconds':self.deadline_seconds},
                'task':'依据图像和全部精确原子可视化自主调查。列出会改变当前解释的关键问题，选择适用的工具，消费实际结果后再修订或保留多解。用decision_checks记录已查及未决的问题。无适用拼接或系统组合时可以保留单像或普通解释。不要索取人工评级或参考答案。'},ensure_ascii=False)}]+images
            state={'binding':identity,'status':'running','round':0,'tool_count':0,'elapsed_seconds':0,'deadline_at':time.time()+self.deadline_seconds,'api_pending':False,'events':[],'initial_images':receipts,'tool_definitions':schema,'messages':[{'role':'system','content':self.prompt_path.read_text(encoding='utf8')},{'role':'user','content':content}]}
            atomic_json(path,state)
        started=time.monotonic()
        while state['round']<self.max_rounds+self.max_repair_rounds:
            if time.time()>state['deadline_at']:break
            repair=state['round']>=self.max_rounds
            if repair and not (state['events'] and state['events'][-1].get('final_validation_error')):break
            last=state['round']>=self.max_rounds-1 or state['tool_count']>=self.max_tools
            if 'pending_reply' not in state:
                if last and not state.get('closeout_requested'):
                    state['messages'].append({'role':'user','content':'现在是收口轮，工具已关闭。请根据已经返回的观测和工具结果，只提交一个可以直接解析的JSON对象，首尾为花括号，包含summary、interpretations、support、opposition、uncertainties、next_questions、stop_reason、decision_checks。把实质影响解释但证据仍缺的疑问明确列为未决。已有原生结果时填写对应T编号。'})
                    state['closeout_requested'] = True
                elif not last and state['round'] > 0 and self.max_rounds-state['round'] == 3:
                    has_system = any(
                        tool['call']['function']['name'] == 'system_candidates'
                        and tool_result_status(tool['result']) == 'completed'
                        for event in state['events'] for tool in event['tools']
                    )
                    if not has_system:
                        state['messages'].append({'role':'user','content':'还有两轮可调用工具和一轮用于综合。优先做会改变当前解释的查证。如果候选成员的取舍会改变解释，请趁当前仍可调用时使用system_candidates，留下一次回复读取结果。单像或普通解释足以表达当前信息时，说明适用范围并保留未决。'})
                state['api_pending']=True;atomic_json(path,state)
                try:
                    message,metadata=self.client.complete(state['messages'],tools=None if last else schema,tool_choice='none' if last else 'auto')
                except Exception as exc:
                    metadata=getattr(exc,'metadata',{})
                    not_sent=isinstance(exc,LLMServiceError) and str(exc) in KNOWN_PRESEND and not metadata.get('reservation_id')
                    state['api_pending']=not not_sent
                    state['api_failure']={'error_type':type(exc).__name__,'reason':str(exc)[:300],'metadata':metadata,'request_not_sent':not_sent}
                    state.setdefault('api_failures',[]).append(dict(state['api_failure'],at_round=state['round']+1))
                    atomic_json(path,state);raise
                state['pending_reply']={'message':message,'metadata':metadata};state['api_pending']=False;atomic_json(path,state)
            reply=state['pending_reply'];message=reply['message'];calls=message.get('tool_calls') or []
            # Prior results were consumed by this successful response. Siblings in
            # the current batch have not yet been observed by the model.
            for old in state['events']:
                for tool in old['tools']:tool['returned_to_model']=True
            if hasattr(self.registry,'bind_evidence'):
                self.registry.bind_evidence(state['events'],state['initial_images'])
            event={'round':state['round']+1,'request_message_count':len(state['messages']),'request_tools_enabled':not last,'decision':message,'metadata':reply['metadata'],'tools':[]}
            event['response_phase']='validation_repair' if repair else ('closeout' if last else 'analysis')
            # Rebuild uncommitted round from durable reply. Tool side effects use request-bound transactions.
            next_messages=list(state['messages'])+[message]
            for i,call in enumerate(calls):
                if hasattr(self.registry,'bind_evidence'):
                    self.registry.bind_evidence(state['events']+[event],state['initial_images'])
                fn=call.get('function',{});request={'name':fn.get('name'),'arguments':fn.get('arguments')}
                transaction=self.directory/'transactions'/f"r{state['round']+1}_c{i}.json"
                if transaction.exists():
                    saved=json.loads(transaction.read_text(encoding='utf8'))
                    if saved['request']!=request:raise ValueError('Tool transaction changed')
                    result=saved['result']
                else:
                    try:
                        if last or state['tool_count']+i>=self.max_tools:raise ValueError('Tool budget exceeded')
                        args=json.loads(fn['arguments'])
                        if hasattr(self.registry,'known_evidence'):self.registry.known_evidence.update(t['evidence_id'] for e in state['events'] for t in e['tools'])
                        result=clean_json(self.registry.execute(fn['name'],args))
                    except OSError as exc:
                        result={'status':'unavailable','error':'Native data or file resource unavailable',
                                'private_error_detail':str(exc)[:500],'not_negative_evidence':True}
                    except (ValueError,KeyError,TypeError) as exc:
                        result={'status':'unavailable','error':str(exc)[:500],'not_negative_evidence':True}
                    atomic_json(transaction,{'request':request,'request_sha256':digest(request),'result':result})
                evidence_id=f"T{state['round']+1}_{i+1}"
                text={'evidence_id':evidence_id,'tool':fn.get('name'),'result':public(result)}
                if hasattr(self.registry, 'tool_context'):
                    text.update(self.registry.tool_context(evidence_id, result, tool_name=fn.get('name')))
                content=[{'type':'text','text':json.dumps(text,ensure_ascii=False,allow_nan=False)}]
                returned=[]
                entries=[e for e in result.get('images',[]) if isinstance(e,dict) and 'png_path' in e]+([result['image']] if result.get('image') else [])
                for entry in entries:
                    if sha(entry['png_path'])!=entry['sha256']:raise ValueError('Tool PNG changed')
                    content.append(image_block(entry['png_path']));returned.append({'sha256':entry['sha256'],'image_type':entry.get('image_type')})
                next_messages.append({'role':'tool','tool_call_id':call['id'],'content':content})
                event['tools'].append({'call':call,'result':result,'evidence_id':evidence_id,'returned_images':returned,'returned_to_model':False})
            # Mark prior results as consumed only after provider replied successfully.
            for old in state['events']:
                for tool in old['tools']:tool['returned_to_model']=True
            state['messages']=next_messages;state['events'].append(event);state['round']+=1
            state['tool_count']+=len(calls);state.pop('pending_reply',None)
            if not calls:
                try:
                    answer=json.loads(message.get('content') or '')
                    if hasattr(self.registry, 'prepare_final'):
                        answer=self.registry.prepare_final(answer)
                    from .knowledge_trace import validate_knowledge_citations
                    consumed_knowledge={t['evidence_id']:t for e in state['events'] for t in e['tools'] if t['returned_to_model']}
                    validate_knowledge_citations(answer,consumed_knowledge)
                    if hasattr(self.registry,'known_evidence'):self.registry.known_evidence.update(t['evidence_id'] for e in state['events'] for t in e['tools'])
                    if hasattr(self.registry,'validate_final'):self.registry.validate_final(answer)
                    elif not isinstance(answer,dict) or not isinstance(answer.get('summary'),str):raise ValueError('Final summary required')
                    if hasattr(self.registry, 'check_decisions'):
                        consumed = {t['evidence_id']: t for e in state['events'] for t in e['tools'] if t['returned_to_model']}
                        checks, issues = self.registry.check_decisions(answer, state.get('decision_checks', {}), consumed)
                        state['decision_checks'] = checks
                        if issues:
                            raise ValueError('；'.join(issues))
                        if 'decision_checks' in answer:
                            answer['decision_checks'] = [{k:v for k,v in row.items() if k != 'status'} for row in checks.values()]
                    state['final_interpretation']=answer;state['status']='completed'
                except (ValueError,TypeError) as exc:
                    event['final_validation_error']=str(exc)[:500]
                    retry = '最终解释尚未通过校验。请按系统约定修正：' + event['final_validation_error']
                    if not last:
                        retry += '。仍可执行需要的原生工具，然后根据返回的实际结果收口。'
                    state['messages'].append({'role':'user','content':retry})
            atomic_json(path,state)
            from .knowledge_trace import build_knowledge_trace
            atomic_json(self.directory/'knowledge_trace.json',build_knowledge_trace(state))
            from .hypotheses import build_hypothesis_trace
            atomic_json(self.directory/'hypothesis_trace.json',build_hypothesis_trace(state))
            if state['status']=='completed':break
        state['elapsed_seconds']+=time.monotonic()-started
        if state['status']!='completed':state['status']='bounded_stop'
        state['scientific_acceptance']=False;state['production_changed']=False
        names=[t['call']['function']['name'] for e in state['events'] for t in e['tools'] if tool_result_status(t['result']) in ('completed','measured','partial','retrieved') and t['returned_to_model']]
        state['engineering_acceptance']={'all_initial_images_sent':len(state['initial_images']),'successful_tools_consumed':names,'stitch_and_system_consumed':all(n in names for n in ('stitch_candidates','system_candidates')),'final_interpretation_saved':'final_interpretation' in state}
        from .knowledge_trace import build_knowledge_trace
        atomic_json(self.directory/'knowledge_trace.json',build_knowledge_trace(state))
        from .hypotheses import build_hypothesis_trace
        atomic_json(self.directory/'hypothesis_trace.json',build_hypothesis_trace(state))
        atomic_json(path,state);return state





