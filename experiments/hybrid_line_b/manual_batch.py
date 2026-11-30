"""User-selected FITS through the existing B science workflow, one shared ledger."""
import json, math, shutil
from pathlib import Path
from threading import Event
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json, BudgetLedger, LLMServiceError
from expert_agent.visual_workflow.client import VisionConfig
from .environment import LaneClient
from .live_batch import scientific_sources, service_blocked
from .portable import prepare_input
from .pipeline.state import Workspace
from .science_tools import ScienceTools
from .joint_arc.run import orchestrate
from expert_agent.autonomous_visual.evidence import load_context, sha


def selected_inputs(paths):
    rows=[]; seen=set()
    for value in paths:
        p=Path(value).expanduser().resolve()
        if p.suffix.lower() not in ('.fits','.fit','.fts') or not p.is_file():
            raise ValueError('请选择有效的 FITS 文件')
        with p.open('rb') as stream:
            if not stream.read(9).startswith(b'SIMPLE  ='):raise ValueError('不是有效的原始 FITS')
        digest=sha(p)
        if digest in seen:continue
        seen.add(digest);rows.append(dict(path=str(p),sha256=digest))
    return rows


def interruption_reason(result):
    titles={'visual':'结构识别','stitch':'碎片拼接','system':'系统组合','review':'争议复核'}
    labels={'connection_error':'模型服务连接失败，已停止后续文件；未自动重试',
            'budget_exhausted':'整批预算不足，已停止后续调用','missing_api_key':'没有可用的模型凭据'}
    for node,rounds in result.get('nodes',{}).items():
        for turn in rounds:
            for entry in turn.get('records',[]):
                if entry.get('error'):
                    code=entry['error']
                    return titles.get(node,node)+'：'+labels.get(code,code)+' ['+code+']'
    return '上游节点未完整结束，请查看本批详情' if not result.get('workflow_completed') else ''


def run_selected(lane,paths,output,budget,progress=lambda value:None,stop=None,*,names=None,
                 grading_enabled=True,enforce_budget_limit=True,ledger_root=None,experiment_id=None,
                 sync_dashboard=True,expected_hashes=None):
    lane=Path(lane).resolve();output=Path(output).resolve();stop=stop or Event()
    if not math.isfinite(budget) or (enforce_budget_limit and not 0<budget<=20) or budget<0:
        raise ValueError('总预算须大于0且不超过20元；仅明确关闭金额限制时允许0')
    if ledger_root is not None and not Path(ledger_root).resolve().is_relative_to(lane/'outputs'):
        raise ValueError('费用账本必须留在本工作树outputs内')
    if not output.is_relative_to(lane/'outputs'):raise ValueError('输出必须留在本工作树outputs内')
    if output.exists():raise ValueError('新批次输出目录已存在，不能覆盖')
    rows=selected_inputs(paths)
    if expected_hashes is not None and any(expected_hashes.get(r['path'])!=r['sha256'] for r in rows):
        raise ValueError('原始FITS与全量固定清单不一致，未启动调用')
    if not rows:raise ValueError('请先选择 FITS')
    names=names or {}
    for row in rows:row['original_name']=names.get(row['path'],Path(row['path']).name)
    from .portable_runtime import credentials_root
    hashes=scientific_sources(lane);output.mkdir(parents=True)
    ledger_root=Path(ledger_root).resolve() if ledger_root is not None else output/'llm'
    cfg=VisionConfig(enabled=True,budget_rmb=float(budget),max_calls=8,max_output_tokens=4096,
                     timeout=120,experiment_id=experiment_id or 'manual-B-'+output.name,
                     enforce_budget_limit=enforce_budget_limit)
    ledger=BudgetLedger(cfg,ledger_root)
    atomic_json(output/'protocol.json',dict(inputs=rows,budget_rmb=budget,sources=hashes,
        boundary_fraction=.5,source_labels_to_model=False,decomposition_network=False,
        independent_review='enabled' if ScienceTools.review_enabled else 'disabled'))
    protocol=json.loads((output/'protocol.json').read_text(encoding='utf8'))
    protocol.update(grading_enabled=grading_enabled,enforce_budget_limit=enforce_budget_limit,
                    ledger_root=str(ledger_root),experiment_id=cfg.experiment_id)
    atomic_json(output/'protocol.json',protocol)
    for rel,digest in hashes.items():
        dest=output/'sources'/digest;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():dest.write_bytes((lane/rel).read_bytes())
    results=[];service_stopped=False
    def update(status,current='',**extra):
        payload=dict(status=status,current=current,total=len(rows),runs=results,
                     estimated_RMB=ledger.used(),budget_rmb=budget,target='manual_fits_batch',**extra)
        atomic_json(output/'summary.json',payload);progress(payload)
    class StoppableClient(LaneClient):
        def complete(self,*args,**kwargs):
            if stop.is_set():raise LLMServiceError('user_stopped')
            return super().complete(*args,**kwargs)
    for index,row in enumerate(rows,1):
        if stop.is_set():break
        case=f'C{index:03d}';run=output/'runs'/(case+'_r1');raw=Path(row['path'])
        display=row['original_name']
        update('running',f'{index}/{len(rows)} · {display} · 前景与识别')
        try:
            if sha(raw)!=row['sha256']:raise ValueError('选定输入发生变化')
            obs,bundle=prepare_input(raw,output/'prepared'/case)
            if bundle is None:
                results.append(dict(run=run.name,file=display,status='no_structure',workflow_completed=False))
                update('running');continue
            if stop.is_set():break
            ctx=load_context(bundle);masks={'S'+str(i):ctx['masks'][k] for i,k in enumerate(sorted(ctx['masks']),1)}
            with fits.open(raw,memmap=False) as hdus:header=hdus['VIS_FLUX'].header.copy()
            state=Workspace(run,ctx['arrays'],masks,ctx['center'],header)
            shutil.copytree(output/'prepared'/case/'program',run/'program')
            atomic_json(run/'input_binding.json',dict(original=dict(bundle_path=bundle['bundle_file'],
                bundle_sha256=sha(bundle['bundle_file']),raw_fits_sha256=row['sha256'],
                foreground_method=obs.data_quality.model_method,fresh_foreground=True)))
            atomic_json(run/'executed_sources.json',hashes)
            tools=ScienceTools(state,bundle,lane,raw,obs.data_quality.model_method,True)
            def factory(node):
                update('running',f'{index}/{len(rows)} · {display} · {node}')
                return StoppableClient(cfg,ledger_root,credentials_root=credentials_root(lane))
            result=(orchestrate(state,tools,factory,run/'nodes') if grading_enabled else
                    orchestrate(state,tools,factory,run/'nodes',grade_enabled=False))
            grade=result.get('shadow_grade',{}).get('shadow_grade','insufficient') if grading_enabled else None
            results.append(dict(run=run.name,file=display,workflow_completed=result['workflow_completed'],grade=grade,
                status='completed' if result['workflow_completed'] else 'incomplete'))
            if not result['workflow_completed']:results[-1]['error']=interruption_reason(result)
            atomic_json(run/'run_summary.json',results[-1]);update('running')
            if service_blocked(result):service_stopped=True;break
            if stop.is_set():break
        except Exception as exc:
            results.append(dict(run=run.name,file=display,status='failed',workflow_completed=False,
                                error=type(exc).__name__+': '+str(exc)[:500]))
            if run.exists():atomic_json(run/'failure.json',results[-1])
            update('failed');break
    status='stopped' if stop.is_set() else ('completed' if len(results)==len(rows) and all(r['status'] in ('completed','no_structure') for r in results) else 'incomplete')
    atomic_json(output/'predictions_sealed.json',{str(p.relative_to(output)):sha(p) for p in (output/'runs').rglob('*') if p.is_file()})
    update('reporting','正在生成本批流程页面')
    try:
        from .expert_references import attach
        attach(lane,output)
        from .dashboard import collect_data,render_html,fingerprint
        html=render_html(collect_data(lane,dataset=output),{**fingerprint(lane),'meaning':'本批实际结果；未批准全局源码变化'})
        (output/'详细流程.html').write_text(html,encoding='utf8')
    except Exception as exc:
        atomic_json(output/'report_error.json',dict(error=type(exc).__name__+': '+str(exc)[:500]))
    write_summary_page(output,rows,results,status,ledger.used(),budget if enforce_budget_limit else None)
    update('reporting','正在保存总览链接')
    sync=publish_global_dashboard(lane) if sync_dashboard else dict(status='deferred',reason='全量任务使用独立逐例页面及进度页')
    message='根目录总览已更新，请刷新页面' if sync['status']=='updated' else '总览未更新：'+sync.get('reason',sync['status'])
    reason=next((r.get('error','') for r in results if r.get('error')),'')
    update(status,(reason+'；' if reason else '')+message,dashboard_sync=sync,
           service_stopped=service_stopped,grading_enabled=grading_enabled,enforce_budget_limit=enforce_budget_limit)
    return json.loads((output/'summary.json').read_text(encoding='utf8'))


def publish_global_dashboard(lane):
    """Refresh the requested root B-line HTML after a manual batch finishes."""
    try:
        from .dashboard import sync_if_approved
        return sync_if_approved(Path(lane).resolve())
    except Exception as exc:
        atomic_json(Path(lane).resolve()/'outputs/hybrid_line_b'/'manual_dashboard_error.json',
                    dict(error=type(exc).__name__+': '+str(exc)[:500],api_calls=0))
        return dict(status='failed',reason=type(exc).__name__+': '+str(exc)[:500],api_calls=0)


def recover_completed_reports(lane,output,terminal):
    """Offline-only recovery after science completed but report generation died."""
    lane=Path(lane);output=Path(output)
    protocol=json.loads((output/'protocol.json').read_text(encoding='utf8'))
    actual={str(p.relative_to(output)):sha(p) for p in (output/'runs').rglob('*') if p.is_file()}
    seal=output/'predictions_sealed.json'
    if seal.exists() and json.loads(seal.read_text(encoding='utf8'))!=actual:
        raise ValueError('已保存的运行记录发生变化，不覆盖')
    if not seal.exists():atomic_json(seal,actual)
    from .expert_references import attach
    from .dashboard import collect_data,render_html,fingerprint
    attach(lane,output)
    page=render_html(collect_data(lane,dataset=output),{**fingerprint(lane),'meaning':'已完成科学记录的离线补建；未重新调用模型'})
    (output/'详细流程.html').write_text(page,encoding='utf8')
    summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
    cost=summary.get('estimated_RMB',0)
    write_summary_page(output,protocol['inputs'],[terminal],'completed',cost,None)
    summary.update(status='completed',runs=[terminal],report_recovered_without_model=True,service_stopped=False)
    atomic_json(output/'summary.json',summary)


def write_summary_page(output,inputs,results,status,cost,budget):
    from html import escape
    labels={'completed':'已完成','no_structure':'未检出结构','failed':'失败','incomplete':'未完成','not_started':'尚未运行'}
    by_run={r['run']:r for r in results};body=[]
    for i,item in enumerate(inputs,1):
        r=by_run.get(f'C{i:03d}_r1',{});state=labels.get(r.get('status','not_started'),r.get('status',''))
        body.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in
            (item['original_name'],state,r.get('grade') or '未评级',r.get('error','')) )+'</tr>')
    detail='<p><a href="详细流程.html">查看各节点、图像与工具记录</a></p>' if (output/'详细流程.html').is_file() else '<p>详细页面未生成，原始记录和结果表仍已保存。</p>'
    page='<!doctype html><meta charset="utf-8"><title>B线本批结果</title><style>body{font:16px/1.7 system-ui;margin:32px;color:#24334a}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:12px;text-align:left}</style><h1>本批 FITS 运行结果</h1>'
    budget_text=f'{budget:g}元' if budget is not None else '本地金额上限关闭'
    page+=f'<p>估算累计占用 {cost:.4f} 元；{budget_text}。'+escape(labels.get(status,status))+'</p>'+detail
    page+='<table><tr><th>原始文件名</th><th>状态</th><th>B线评级</th><th>错误记录</th></tr>'+''.join(body)+'</table>'
    (output/'流程.html').write_text(page,encoding='utf8')
