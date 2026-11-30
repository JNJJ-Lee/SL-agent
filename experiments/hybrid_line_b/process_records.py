"""Read-only historical projections and opt-in recording of future program work."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import numpy as np
from uuid import uuid4


def atomic_json(path,value):
    # A short sibling filename avoids Windows MAX_PATH failures from the
    # shared helper's full target name + UUID in nested run directories.
    path=Path(path);temporary=path.with_name(uuid4().hex[:8]+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def project_stage(stage):
    rows=[]
    for turn in stage.get('rounds',[]):
        source=f"nodes/{turn['attempt']}/reply_{turn['call']:02d}.json"
        for index, action in enumerate(turn['actions']):
            rows.append(dict(id=f"{turn['attempt']}:{turn['call']}:{index}",
                operation=action.get('name'), arguments=action.get('arguments'),
                result=action.get('result'), status=action.get('result',{}).get('status','recorded'),
                round=turn['number'], source=source, provenance='historical_record'))
            if action.get('execution'):rows[-1]['execution']=action['execution']
    if stage['id']=='visual':
        rows.insert(0,dict(id='visual:initial_missing',operation='初始旧网络识别',status='not_recorded',
            source=None,provenance='missing',result={'explanation':'已保存初始Mask，但该次识别内部响应与逐步筛选未随运行封存。后续LLM调查记录见下方。'}))
    if not rows:
        if stage.get('status')=='disabled':
            return [dict(id=stage['id']+':disabled',operation='按当前协议暂停',status='disabled',source='workflow.json',
                result={'explanation':stage.get('summary','独立复核暂时关闭。')})]
        if stage.get('status')=='not_run':
            return [dict(id=stage['id']+':not_run',operation='未执行',status='not_run',source=None,
                result={'explanation':'本轮未执行该阶段；没有可回放的程序过程。'})]
        if stage['id']=='grade' and stage.get('grade'):
            return [dict(id='grade:input',operation='保存评级输入',status='recorded',
                source='grading_input.json',result=stage['grade'])]
        if stage['id']=='input':
            return [dict(id='input:binding',operation='输入绑定与核验',status='recorded',
                source='input_binding.json',result={'summary':stage.get('summary'),'status':stage.get('status')})]
        rows.append(dict(id=stage['id']+':missing', operation='过程记录',status='not_recorded',
            source=None,provenance='missing',result={'explanation':
                '本轮复用已核验最终产物；历史拟合尝试、换中心和优化器更新未随本次运行保存。' if stage['id']=='foreground' else
                '本次记录未包含该阶段内部步骤；已有最终产物不能用于推断尝试次数。'}))
    return rows


def record_event(directory,node,operation,arguments,result,before,after,seconds,call_number=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    event=dict(schema='b_program_event_v1',timestamp=datetime.now(timezone.utc).isoformat(),
        node=node,actor='program',requested_by='llm' if node!='input' else 'program',
        operation=operation,arguments=arguments,result=result,version_before=before,
        version_after=after,seconds=seconds,call_number=call_number)
    with (directory/'process.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')


def capture_recognition(directory,response,mask,domain,model_hash,input_hashes=None):
    """Persist actual old-network replay products, never infer its internal layers."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    with (directory/'recognition_arrays.npz').open('xb') as stream:
        np.savez_compressed(stream,response=response,mask=mask,domain=domain)
    atomic_json(directory/'recognition_process.json',dict(schema='b_recognition_process_v1',
        timestamp=datetime.now(timezone.utc).isoformat(),origin='actual_replay_not_original_history',
        model_sha256=model_hash,domain_pixels=int(np.count_nonzero(domain)),
        selected_pixels=int(np.count_nonzero(mask)),
        steps=['verified_input_arrays','old_network_response','native_domain_and_model_pixel_selection'],
        internal_layers='not_recorded',arrays='recognition_arrays.npz',input_hashes=input_hashes,
        arrays_sha256=hashlib.sha256((directory/'recognition_arrays.npz').read_bytes()).hexdigest()))


@contextmanager
def capture_program_foreground(directory):
    """Wrap a real traditional fit, not a replay. No fit is invoked by this API.

    Existing foreground_capture hooks collect initial fits, recovery trials,
    candidate bank, geometry proposals and final arrays. Optimizer microsteps
    without hooks remain explicitly absent. Use once per new attempt directory.
    """
    from expert_agent.vision.foreground_capture import capture_foreground
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if (directory/'foreground_process.json').exists() or (directory/'foreground_arrays.npz').exists():
        raise ValueError('Never overwrite a foreground attempt')
    status='completed';error=None
    with capture_foreground() as capture:
        try:
            yield capture
        except BaseException as exc:
            status='failed';error=type(exc).__name__+': '+str(exc)
            raise
        finally:
            with (directory/'foreground_arrays.npz').open('xb') as stream:
                np.savez_compressed(stream,**capture.arrays)
            # Fit audits may contain numpy scalars; normalize without changing values.
            def default(value):
                if isinstance(value,np.ndarray):return value.tolist()
                if isinstance(value,np.generic):return value.item()
                raise TypeError(type(value).__name__)
            payload=dict(schema='b_foreground_process_v1',status=status,error=error,
                candidates=capture.candidates,metadata=capture.metadata,profiles=capture.profiles,
                optimizer_updates='not_recorded',origin='actual_fit_capture_no_refit',
                arrays_sha256=hashlib.sha256((directory/'foreground_arrays.npz').read_bytes()).hexdigest())
            payload['nonfinite_metadata']='represented_as_null; exact scientific arrays retained in NPZ'
            atomic_json(directory/'foreground_process.json',json.loads(json.dumps(payload,default=default),parse_constant=lambda value:None))
