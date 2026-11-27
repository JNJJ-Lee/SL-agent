"""Three-response visual investigation with persisted API/tool transactions."""
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import base64,hashlib,json
from contextlib import contextmanager
from ..core.llm_client import atomic_json
from .candidates import CandidateStore
from . import tools


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_content(content,calls):
    """Native tool rationale is free text, not a simultaneous candidate commit."""
    return content if not calls else None


def public_value(value):
    if isinstance(value,dict):return {k:public_value(v) for k,v in value.items() if not k.endswith('_path') and k not in ('checkpoint',)}
    if isinstance(value,list):return [public_value(v) for v in value]
    return value


@contextmanager
def workflow_lock(directory):
    """OS lock is released on process death; concurrent resume never duplicates API."""
    path=Path(directory)/'.run.lock'
    with path.open('a+b') as stream:
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            if __import__('os').name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except (OSError,BlockingIOError):raise RuntimeError('Another process owns this analysis') from None
        try:yield
        finally:
            stream.seek(0)
            if __import__('os').name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


@dataclass
class RuntimeLimits:
    analysis_rounds:int=3
    tool_calls:int=6
    def __post_init__(self):
        if type(self.analysis_rounds) is not int or not 1<=self.analysis_rounds<=3 or type(self.tool_calls) is not int or not 0<=self.tool_calls<=6:raise ValueError('Limits exceed initial protocol')


def verify_evidence_refs(refs,known):
    if not isinstance(refs,list) or any(not isinstance(x,str) or x not in known for x in refs):raise ValueError('Unbound evidence reference')


def validate_answer(answer,known):
    fields={'observations','structures','hypotheses','changes','evidence','uncertainties','grouping_review','system_review','summary','stop_reason'}
    if not isinstance(answer,dict) or set(answer)!=fields:raise ValueError('Closed visual response required')
    for key in ['observations','uncertainties']:
        if not isinstance(answer[key],list) or len(answer[key])>64 or any(not isinstance(x,str) or len(x)>4000 for x in answer[key]):raise ValueError('Bounded text list required')
    for key in ['grouping_review','system_review','summary','stop_reason']:
        if not isinstance(answer[key],str) or not answer[key].strip() or len(answer[key])>8000:raise ValueError('Required review text')
    for key,cap in [('structures',32),('hypotheses',8),('changes',12)]:
        if not isinstance(answer[key],list) or len(answer[key])>cap:raise ValueError('Bounded candidate response required')
    verify_evidence_refs(answer['evidence'],known)
    for change in answer['changes']:verify_evidence_refs(change.get('evidence'),known)
    for row in answer['structures']:
        if not isinstance(row,dict):raise ValueError('Structure object required')
        if 'evidence' in row:verify_evidence_refs(row['evidence'],known)
    for change in answer['changes']:
        for row in change.get('children',[]) + ([change['structure']] if 'structure' in change else []):
            if 'evidence' in row:verify_evidence_refs(row['evidence'],known)
    return answer


def image_content(entry):
    if entry.get('status','available') not in ('available','completed'):raise ValueError('Image unavailable')
    path=Path(entry['png_path']);blob=path.read_bytes()
    if not blob.startswith(b'\x89PNG\r\n\x1a\n') or hashlib.sha256(blob).hexdigest()!=entry['sha256']:raise ValueError('PNG binding drift')
    meta=public_value(deepcopy(entry.get('metadata',{})));meta.update(evidence_id=entry.get('image_type','crop'),sha256=entry['sha256'])
    return [dict(type='text',text=json.dumps(meta,ensure_ascii=False)),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(blob).decode(),detail='original'))]


def clean_json(value):
    import numpy as np
    if isinstance(value,dict):return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_json(v) for v in value]
    if isinstance(value,np.ndarray):return clean_json(value.tolist())
    if isinstance(value,np.generic):return clean_json(value.item())
    if isinstance(value,float) and not __import__('math').isfinite(value):return None
    return value


class VisualWorkflow:
    def __init__(self,directory,client,limits=None,*,prompt_path=None,prompt_version=None,task_goal=''):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True);self.client=client;self.limits=limits or RuntimeLimits()
        prior=self.directory/'analysis.json'
        if prompt_version is None:prompt_version=json.loads(prior.read_text(encoding='utf8')).get('prompt_version','1.0') if prior.exists() else '1.1'
        if prompt_version not in ('1.0','1.1'):raise ValueError('Unsupported prompt version')
        self.prompt_path=Path(prompt_path) if prompt_path else Path(__file__).with_name('system_v1.md' if prompt_version=='1.0' else 'system_v1_1.md');self.prompt=self.prompt_path.read_text(encoding='utf8')
        if not isinstance(task_goal,str) or len(task_goal)>4000:raise ValueError('Bounded task goal required')
        self.task_goal=task_goal;self.prompt_version=prompt_version

    def run(self,bundle):
        with workflow_lock(self.directory):return self._run(bundle)

    def _run(self,bundle):
        state_path=self.directory/'analysis.json';store=CandidateStore(self.directory/'candidates',bundle['sample_id'],image_shape=(300,300))
        images={e['image_type']:e for e in bundle['images'] if e.get('status')=='available'}
        if not {'VIS','RMS'}<=images.keys():raise ValueError('VIS and RMS required')
        identity=dict(sample_id=bundle['sample_id'],prompt_sha256=sha(self.prompt_path),
                      bundle_sha256=hashlib.sha256(json.dumps(bundle,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                      limits=dict(analysis_rounds=self.limits.analysis_rounds,tool_calls=self.limits.tool_calls),input_images={k:v['sha256'] for k,v in images.items()})
        if self.task_goal:identity['task_goal']=self.task_goal
        if state_path.exists():
            state=json.loads(state_path.read_text(encoding='utf8'))
            if state['binding']!=identity:raise ValueError('Analysis input changed; start new version directory')
            if state.get('status')=='completed':return state
            # API outcomes are durably saved before candidate/tool processing.
            if state.get('api_pending') and 'pending_reply' not in state:
                raise RuntimeError('Unconfirmed API outcome retained; no automatic retry or repeated charge')
        else:
            content=[dict(type='text',text=json.dumps(dict(sample_id=bundle['sample_id'],stage='independent_observation',instruction='先只看VIS/RMS，输出独立观察和粗框；不要假定环、同源或系统。只用证据ID VIS/RMS。'),ensure_ascii=False))]
            if self.task_goal:content.append(dict(type='text',text=self.task_goal))
            for key in ['VIS','RMS']:content+=image_content(images[key])
            state=dict(binding=identity,prompt_version=self.prompt_version,status='running',round=0,tool_count=0,known_evidence=['VIS','RMS'],events=[],
                       messages=[dict(role='system',content=self.prompt),dict(role='user',content=content)],api_pending=False)
            atomic_json(state_path,state)
        while state['round']<self.limits.analysis_rounds and not state.get('stop_requested'):
            phase=state['round'];known=set(state['known_evidence']);last=phase==self.limits.analysis_rounds-1
            if 'pending_reply' not in state:
                state['api_pending']=True;atomic_json(state_path,state)
                try:
                    message,metadata=self.client.complete(state['messages'],tools=tools.definitions() if phase>0 and not last and state['tool_count']<self.limits.tool_calls else None,tool_choice='auto' if phase>0 and not last else 'none')
                except Exception as exc:
                    if str(exc) in {'disabled','budget_required','missing_api_key','call_limit','invalid_messages','input_too_large','budget_exhausted'} and not getattr(exc,'metadata',{}).get('reservation_id'):
                        state['api_pending']=False
                    state['status']='api_failed_or_unconfirmed';state['events'].append(dict(kind='api_failure',error_type=type(exc).__name__,detail=str(exc)[:160],metadata=getattr(exc,'metadata',{})));atomic_json(state_path,state);raise
                state['pending_reply']=dict(message=message,metadata=metadata);state['api_pending']=False;atomic_json(state_path,state)
            reply=state['pending_reply'];message=reply['message'];event=dict(round=phase+1,kind='analysis_response',assistant=message,metadata=reply['metadata'])
            for old in state['events']:
                if old.get('kind')=='tool_result':old['returned_to_model']=True
            # Snapshot before interpreting model changes, so rejection never destroys prior candidates.
            message_index=len(state['messages']);state['messages'].append(message)
            calls=message.get('tool_calls') or [];content=message.get('content')
            if candidate_content(content,calls):
                try:
                    answer=validate_answer(json.loads(content),known)
                    if answer['changes']:
                        if not store.history():raise ValueError('Initial response requires a complete snapshot')
                        for ci,change in enumerate(answer['changes']):store.apply(dict(change,transaction_id=f'round{phase+1}-change{ci}'))
                    else:
                        store.commit(answer['structures'],answer['hypotheses'],answer['summary'],answer['evidence'],answer['uncertainties'],operation='create' if phase==0 else 'modify',transaction_id=f'round{phase+1}-snapshot')
                    event['answer']=answer;event['candidate_version']=store.get()['version_id']
                except (ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:event['validation_error']=str(exc)[:500]
            elif not calls:event['validation_error']='Empty response without tools'
            if phase==0 and calls:event['validation_error']='Tools prohibited during independent observation'
            for call in calls:
                tid=call.get('id');function=call.get('function') or {};name=function.get('name');result=None
                if phase==0 or last or state['tool_count']>=self.limits.tool_calls:
                    result=dict(status='rejected',reason='phase_or_tool_budget_exceeded',not_negative_evidence=True)
                else:
                    state['tool_count']+=1
                    transaction=self.directory/'transactions'/f'round{phase+1}-{hashlib.sha256(str(tid).encode()).hexdigest()[:24]}.json'
                    if transaction.exists():
                        saved=json.loads(transaction.read_text(encoding='utf8'))
                        if saved['call']!=call:raise ValueError('Tool transaction binding changed')
                        result=saved['result']
                    else:
                        try:
                            args=json.loads(function['arguments']);result=tools.execute(name,args,bundle,self.directory/'crops'/str(state['tool_count']))
                            result=clean_json(result)
                        except (ValueError,KeyError,TypeError,OSError) as exc:result=dict(status='unavailable',reason=str(exc)[:300],not_negative_evidence=True)
                        atomic_json(transaction,dict(call=call,result=result))
                evidence_id='T'+str(len([e for e in state['events'] if e.get('kind')=='tool_result'])+1)
                payload=dict(evidence_id=evidence_id,tool=name,result=result)
                extra=[]
                if result.get('image'):
                    try:
                        crop_entry=deepcopy(result['image']);crop_entry['image_type']=evidence_id;extra=image_content(crop_entry)
                    except (KeyError,ValueError) as exc:payload['image_encoding_error']=str(exc)
                tool_content=[dict(type='text',text=json.dumps(public_value(payload),ensure_ascii=False,allow_nan=False))]+extra
                state['messages'].append(dict(role='tool',tool_call_id=tid,content=tool_content));known.add(evidence_id)
                state['events'].append(dict(kind='tool_result',round=phase+1,tool_call=call,**payload,returned_to_model=False))
            state['events'].append(event);state['known_evidence']=sorted(known);state['round']+=1;state.pop('pending_reply',None)
            if phase>0 and not calls and 'validation_error' not in event and event.get('answer',{}).get('stop_reason')=='finished':state['stop_requested']=True
            # Persist each completed round. Replay uses the durable reply; never repeats the HTTP call.
            if phase==0:
                additions=[dict(type='text',text='第二阶段：现在查看辅助网络，质疑其遗漏或过量。若有具体争议，可请求局部裁剪和适当测量（最多6工具）；给出目的、可区分解释的结果及改变判断的条件。所有几何仍用native原图坐标。')]
                for k,e in images.items():
                    if k not in ['VIS','RMS']:additions+=image_content(e);known.add(k)
                state['messages'].append(dict(role='user',content=additions));state['known_evidence']=sorted(known)
            elif not last:
                state['messages'].append(dict(role='user',content=json.dumps(dict(stage='final_revision',instruction='根据实际工具结果和所有图修订；检查拼接关系和系统成员，保留竞争解释与争议。最后一轮不再调用工具。输出规定JSON。',remaining_analysis_rounds=self.limits.analysis_rounds-state['round'],current_candidate=store.get() if store.history() else None),ensure_ascii=False)))
            atomic_json(state_path,state)
        state['status']='completed';state['final_candidate']=store.get() if store.history() else None
        state['unresolved']=[e.get('validation_error') for e in state['events'] if e.get('validation_error')]
        state['scientific_acceptance']=False;state['production_changed']=False;atomic_json(state_path,state);return state
