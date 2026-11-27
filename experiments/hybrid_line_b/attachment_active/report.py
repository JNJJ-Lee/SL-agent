"""Post-seal report only. Never imported by prediction entry point."""
from pathlib import Path
import json,sqlite3,html
import numpy as np
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from experiments.hybrid_line_b.closure_batch.evaluate import verify_seal,load_reference,evaluate_state
from expert_agent.autonomous_visual.evidence import load_context
from experiments.hybrid_line_b.mask_views import _panel,PALETTE

def colored_preview(root,out,state,bundle):
    context=load_context(bundle);flux=context['arrays']['data'];valid=np.isfinite(flux)
    lo,hi=np.percentile(flux[valid],[1,99.7]);grey=np.uint8(np.arcsinh(20*np.clip((np.nan_to_num(flux,nan=lo)-lo)/max(float(hi-lo),1e-12),0,1))/np.arcsinh(20)*255)
    directory=root/'previews';directory.mkdir(exist_ok=True)
    with np.load(out/'masks/V0000.npz',allow_pickle=False) as a:initial={k:a[k] for k in a.files}
    union=np.logical_or.reduce(list(initial.values()));y,x=np.where(union)
    bounds=[max(0,int(x.min())-12),max(0,int(y.min())-12),min(300,int(x.max())+13),min(300,int(y.max())+13)]
    scale=min(8,max(1,640//max(bounds[2]-bounds[0],bounds[3]-bounds[1])))
    with np.load(out/'masks'/f"V{state['version']:04d}.npz",allow_pickle=False) as a:final={k:a[k] for k in a.files}
    for suffix,masks,active in [('initial',initial,list(initial)),('final',final,state['active'])]:
        colors={sid:PALETTE[(int(sid[1:])-1)%len(PALETTE)] for sid in masks}
        _panel(grey,masks,sorted(active,key=lambda s:int(s[1:])),colors,bounds,scale,'outline',context['center']).save(directory/(out.name+'_'+suffix+'.png'))

def read(p,default=None):return json.loads(p.read_text(encoding='utf8')) if p.exists() else default

def main():
    lane=Path(__file__).resolve().parents[3];base=lane/'outputs/hybrid_line_b';source=Path(read(lane/'ISOLATION.json')['source_root'])
    ledger=lane/'.lensagent_llm/batches/b-attachment-active-20261127-01/budget.sqlite'
    with sqlite3.connect(ledger) as c:costrows=c.execute('SELECT status,COUNT(*),SUM(COALESCE(charged,reserved)) FROM calls GROUP BY status').fetchall()
    costs=dict(used_RMB=sum(r[2] for r in costrows),completed_estimate_RMB=sum(r[2] for r in costrows if r[0]=='completed'),
        uncertain_reserved_RMB=sum(r[2] for r in costrows if r[0]!='completed'),ledger_requests=sum(r[1] for r in costrows),cap_RMB=20,cost_is_estimate=True)
    assert costs['used_RMB']<=20
    blindroot=base/'attachment_active_20261127';blind=[]
    for path in sorted(blindroot.glob('blind*/reply.json')):
        r=read(path);mapping=read(path.parent/'private_mapping.json');text=r['reply'].get('content','')
        try:
            obj=json.loads(text.removeprefix('```json').removesuffix('```').strip());ids=obj['retained']
            assert len(ids)<=2 and set(ids)<=set(mapping)
            chosen=[mapping[i] for i in ids];error=None
        except (ValueError,KeyError,TypeError,AssertionError):obj={};chosen=[];error='invalid_selection_response'
        blind.append(dict(trial=path.parent.name,retained=chosen,desired_shape_retained='shape_1psf' in chosen,
            parsed=obj,error=error,metadata=r['metadata'],preference_hidden=True,private_mapping_sha256=file_sha(path.parent/'private_mapping.json')))
    atomic_json(blindroot/'blind_evaluation.json',dict(trials=blind,independent_accuracy=False,desired='posthoc user preference: shape_1psf; not a truth label',
        montage_trials=sum('attempt2' in r['trial'] for r in blind),separate_trials=sum('attempt3' in r['trial'] for r in blind),
        balanced_trials=sum('attempt4' in r['trial'] for r in blind),desired_retained=sum(r['desired_shape_retained'] for r in blind)))
    labels={'unchanged':'原样','compact_only':'只分亮斑','shape_1psf':'用户所说右上范围（只在封存后标注）','shape_1p5psf':'较小附着范围'}
    blindcards=''
    for r in blind:
        blindcards+='<section><h2>'+r['trial']+'</h2><p>保留：'+html.escape('；'.join(labels[k] for k in r['retained']))+'</p><img style="width:80%" src="'+r['trial']+'/options.png"><pre>'+html.escape(json.dumps(r['parsed'],ensure_ascii=False,indent=2))+'</pre></section>'
    (blindroot/'blind_index.html').write_text('<!doctype html><meta charset="utf-8"><title>DeepSeek候选选择试验</title><style>body{font:16px system-ui;background:#f5f5f7;color:#253341;max-width:1100px;margin:30px auto}section{background:white;padding:20px;margin:20px 0;border-radius:18px}pre{white-space:pre-wrap}</style><h1>DeepSeek会选右上那个方案吗？</h1><p>用户偏好和人工参考未提交给模型。这里的“右上范围”是结果出来后对照的工作偏好，不是像素真值。</p><p>首3次拼图，后3次分图+精确像素数，最后4次分图且位置均衡（各候选在各位置一次）。下图为布局回看；分图请求实际逐张传图，原请求独立保存。</p><p>用户偏好范围被保留 '+str(sum(r['desired_shape_retained'] for r in blind))+'/'+str(len(blind))+' 次；这不是准确率。不能通过反复提示直到选中来宣称独立成功。</p>'+blindcards,encoding='utf8')
    combined={}
    for name in ('attachment_active_20261127','attachment_active_retry_20261127','attachment_active_v3_20261127'):
        root=base/name;seal=verify_seal(root);manifest=read(root/'inputs_manifest.json');rows=[];evaluations=[];errors=[]
        total=dict(calls=0,tools=0,errors=0,cost_rmb=0,seconds=0)
        records={r['case']:r for r in manifest['cases']}
        for out in sorted((root/'runs').iterdir()):
            state=read(out/'state.json');workflow=read(out/'workflow.json',{});case=out.name.split('_')[0];stats=dict(calls=0,tools=0,errors=0,cost_rmb=0,seconds=0);actions={}
            for p in (out/'nodes').glob('*/reply_*.json'):
                event=read(p);meta=event.get('metadata',{});stats['calls']+=1;stats['cost_rmb']+=meta.get('estimated_cost_rmb',meta.get('reserved_cost_rmb',0));stats['tools']+=len(event.get('actions',[]))
                for action in event.get('actions',[]):
                    actions[action['name']]=actions.get(action['name'],0)+1
                    if action.get('result',{}).get('status')=='rejected':stats['errors']+=1;errors.append(dict(run=out.name,node=p.parent.name,operation=action['name'],error=action['result'].get('error')))
            stats['seconds']=sum(read(p).get('seconds',0) for p in (out/'nodes').glob('*/result.json'))
            for key,v in stats.items():total[key]+=v
            decisions={k:v.get('decision',{}) for k,v in state['nodes'].items()}
            initial=np.load(out/'masks/V0000.npy',allow_pickle=False);final=np.load(out/'masks'/f"V{state['version']:04d}.npy",allow_pickle=False)
            row=dict(run=out.name,case=case,mask_version=state['version'],workflow_completed=workflow.get('workflow_completed',False),statistics=stats,
                decisions=decisions,mask_changes=[e for e in state['events'] if e['operation']=='choose_partition'],failure=read(out/'failure.json'),
                final_systems=read(out/'grading_input.json',{}).get('preferred_systems',[]),action_counts=actions,
                union_added_pixels=int((final&~initial).sum()),union_removed_pixels=int((initial&~final).sum()),active_structures=len(state['active']))
            protocol=read(out/'executed_protocol.json')
            for rel,h in read(out/'executed_sources.json').items():assert file_sha(root/'executed_sources'/protocol['revision']/rel)==h
            bundle=read(Path(records[case]['bundle_path']))
            colored_preview(root,out,state,bundle)
            try:
                entry,source_masks,provenance=load_reference(source,bundle['sample_id'])
                with np.load(out/'masks'/f"V{state['version']:04d}.npz",allow_pickle=False) as z:masks={k:z[k] for k in z.files}
                ev=evaluate_state(state,masks,entry,source_masks);ev.update(run=out.name,case=case,provenance=provenance)
            except FileNotFoundError:ev=dict(run=out.name,case=case,status='no_human_reference',scientific_accuracy=None)
            evaluations.append(ev);rows.append(row);combined[case]=dict(**row,dataset=name,evaluation=ev)
        inherited=read(root/'inherited_completed.json',{}).get('cases',[])
        unrun=[r['case'] for r in manifest['cases'] if r['case'] not in {x['case'] for x in rows} and r['case'] not in inherited]
        summary=dict(target='active_attachment_whole_chain',runs=rows,total=total,ledger=costs,unrun=unrun,stop=read(root/'execution_stop.json'),
            scientific_accuracy=None,ABC_accuracy=None,sealed_files=len(seal),inherited_completed=inherited,foreground='reused verified traditional cache, not a raw-to-end foreground rerun')
        atomic_json(root/'summary.json',summary);atomic_json(root/'evaluation.json',evaluations);atomic_json(root/'operation_errors.json',errors)
        cards=('<p>此前已完成：'+html.escape(str(inherited))+'；保留原协议记录，<a href="../attachment_active_retry_20261127/index.html">点击查看前轮7例</a>。这些案例未重复付费。</p>') if inherited else ''
        for r in rows:
            cards+='<section id="'+r['case']+'"><h2>'+r['case']+f" · V{r['mask_version']} · 整链{'收尾完成' if r['workflow_completed'] else '未完成'}</h2>"
            cards+='<p><b>实际Mask修改：</b>'+('没有；下面的Q只是候选图，不是采用结果。' if not r['mask_changes'] else html.escape(json.dumps(r['mask_changes'],ensure_ascii=False)))+'</p>'
            cards+='<p><b>实际工具调用：</b>'+html.escape(str(r['action_counts']))+'</p>'
            if r['failure']:cards+='<p><b>程序中断记录：</b>'+html.escape(str(r['failure']))+'</p>'
            for node,title in [('visual','识别'),('stitch','拼接'),('system','组合'),('review','复核')]:
                d=r['decisions'].get(node,{});outcome=d.get('outcome','未提交')
                if node in ('visual','review') and outcome=='selected':outcome='检查完成（不表示采用分区）'
                cards+='<details><summary><b>'+title+'</b>：'+html.escape(outcome)+' '+html.escape(str(d.get('ids',[])))+'</summary><p>'+html.escape(d.get('reason','无最终决定记录'))+'</p></details>'
            cards+=f"<div class='images'><figure><a href='previews/{r['run']}_initial.png'><img src='previews/{r['run']}_initial.png'></a><figcaption>初始旧识别（逐结构分色）</figcaption></figure><figure><a href='previews/{r['run']}_final.png'><img src='previews/{r['run']}_final.png'></a><figcaption>最终圈选分色；两块都保留时，并集可能不变。不代表真值。</figcaption></figure></div>"
            cards+='<details><summary>展开候选图（不是最终采用图）</summary>'
            for p in sorted((root/'runs'/r['run']/'tools').glob('Q*_single.png')):
                cards+='<a href="'+p.relative_to(root).as_posix()+'"><img class="choice" src="'+p.relative_to(root).as_posix()+'"></a>'
            cards+='</details></section>'
        (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>B线主动分区与全链试验</title><style>body{font:16px system-ui;background:#f5f5f7;color:#253341;max-width:1200px;margin:30px auto;padding:16px}section{background:white;border:1px solid #ddd;border-radius:18px;padding:20px;margin:20px 0}.images{display:flex}figure{width:40%;margin:8px}img{width:100%}.choice{width:25%;margin:5px}p{line-height:1.6}</style><h1>主动分区与扩展全流程</h1><p><a href="../attachment_active_20261127/blind_index.html">先看：LLM会选右上那个方案吗？</a></p><p>模型实际调用DeepSeek。允许多方案/暂缓；节点完成不等于正确。前景复用核验缓存，本批未重拟合；无建模网络，无正式ABC。</p><p>共用预算账本（包括盲选/失败/两次协议）：'+html.escape(str(costs))+'</p><p>本目录实际运行'+str(len(rows))+'例；收尾完成'+str(sum(r['workflow_completed'] for r in rows))+'例。未跑：'+html.escape(str(unrun))+'</p><p>候选Q图不代表选中。只认每节点最终决定和Mask修改记录；原生Mask和完整请求回复独立保存。人工参考为封存后局部成员对照，不是新样本准确率。</p>'+cards,encoding='utf8')
    atomic_json(blindroot/'combined_summary.json',dict(cases=list(combined.values()),distinct_cases=len(combined),workflow_completed=sum(r['workflow_completed'] for r in combined.values()),ledger=costs,
        protocols_kept_separate=True,blind_trials=len(blind),desired_retained=sum(r['desired_shape_retained'] for r in blind),scientific_accuracy=None))
    table='<table><tr><th>案例</th><th>Mask修改</th><th>拼接保留</th><th>组合保留</th><th>整链收尾</th></tr>'
    for case,row in combined.items():
        d=row['decisions'];table+='<tr><td><a href="../'+row['dataset']+'/index.html#'+case+'">'+case+'</a></td><td>'+('有' if row['mask_changes'] else '无')+'</td><td>'+html.escape(str(d.get('stitch',{}).get('ids',[])))+'</td><td>'+html.escape(str(d.get('system',{}).get('ids',[])))+'</td><td>'+('完成' if row['workflow_completed'] else '未完成')+'</td></tr>'
    (blindroot/'cohort_index.html').write_text('<!doctype html><meta charset="utf-8"><title>B线本批结果入口</title><style>body{font:16px system-ui;background:#f5f5f7;color:#253341;max-width:1150px;margin:30px auto}td,th{padding:12px;border-bottom:1px solid #ccc;text-align:left}a{color:inherit}table{width:100%}</style><h1>先看这里：本批实际结果</h1><p><a href="blind_index.html">LLM有没有选中你说的右上方案？</a></p><p>这张表每个案例只列最新实跑，点击案例看图和每节点理由。不同协议分开保存，未复制成同一版本。I表示像的拼接假设，H表示系统假设；保留多个是允许的。</p><p>不同案例'+str(len(combined))+'；整链收尾'+str(sum(r['workflow_completed'] for r in combined.values()))+'。预算账本累计估算'+f"{costs['used_RMB']:.4f}"+'元，其中失败待确认预留'+f"{costs['uncertain_reserved_RMB']:.4f}"+'元；上限20元。</p><p>前景为传统缓存复用，不是本批从原FITS重新拟合。节点完成不等于准确；无正式ABC或新样本准确率。人工参考只在全部封存后查阅。</p>'+table+'</table>',encoding='utf8')
    print(json.dumps(dict(ledger=costs,distinct_cases=len(combined),complete=sum(r['workflow_completed'] for r in combined.values()),blind_trials=len(blind),desired_retained=sum(r['desired_shape_retained'] for r in blind)),ensure_ascii=False))

if __name__=='__main__':main()
