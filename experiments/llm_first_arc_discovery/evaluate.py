"""Local-only historical morphology comparison. NEVER imported by discovery runtime."""
from pathlib import Path
import html
import json
import sqlite3
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from experiments.llm_first_arc_discovery.core import RawScene, rasterize, sha, write_json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/llm_first_arc_discovery_20261126'


def read(p): return json.loads(Path(p).read_text(encoding='utf8'))


def manual_masks(record):
    shape=tuple(record['shape']); yy,xx=np.indices(shape); masks=[]
    for obj in record['objects']:
        m=np.zeros(shape,bool)
        for op in obj['operations']:
            pts=op['points']
            if op['tool']=='polygon': area=rasterize({'kind':'polygon','points':pts},shape)
            elif op['tool']=='brush':
                area=np.zeros(shape,bool)
                for a,b in zip(pts,pts[1:] or pts):
                    vx,vy=b[0]-a[0],b[1]-a[1]; length=vx*vx+vy*vy
                    t=np.clip(((xx-a[0])*vx+(yy-a[1])*vy)/length,0,1) if length else 0
                    area|=(xx-a[0]-t*vx)**2+(yy-a[1]-t*vy)**2<=op['radius']**2
            else: raise ValueError('unknown human drawing operation')
            if op['mode']=='add': m|=area
            elif op['mode']=='erase': m&=~area
            else: raise ValueError('unknown drawing mode')
        masks.append(m)
    return masks


def overlap(pred,ref):
    inter=int((pred&ref).sum()); union=int((pred|ref).sum()); p=int(pred.sum()); r=int(ref.sum())
    return dict(iou_geometry=inter/union if union else None,dice_geometry=2*inter/(p+r) if p+r else None,
        reference_coverage=inter/r if r else None,intersection_pixels=inter,reference_pixels=r,predicted_pixels=p,
        predicted_outside_reference_pixels=int((pred&~ref).sum()),
        interpretation='geometric overlap only; outside partial reference is unknown, not false-positive truth')


def overlay(scene,pred,ref,path):
    base=Path(path).with_name(Path(path).stem+'_base.png')
    scene.render(base)
    im=np.array(Image.open(base)); pm=pred&~ndi.binary_erosion(pred); rm=ref&~ndi.binary_erosion(ref)
    pm=np.repeat(np.repeat(np.flipud(pm),3,axis=0),3,axis=1)
    rm=np.repeat(np.repeat(np.flipud(rm),3,axis=0),3,axis=1)
    im[pm]=[255,65,65]; im[rm]=[60,255,110]; im[pm&rm]=[255,240,40]
    Image.fromarray(im).save(path)
    Image.fromarray(im[240:660,240:660]).resize((840,840)).save(Path(path).with_name(Path(path).stem+'_zoom.png'))


def sealed_runs(root,seal):
    root=Path(root)
    expected={Path(p).parts[1] for p in seal['files'] if Path(p).parts[0]=='runs' and Path(p).name=='result.json'}
    actual={p.name for p in (root/'runs').iterdir() if p.is_dir()}
    if expected!=actual: raise ValueError('unsealed or missing run directory')
    actual_files={str(p.relative_to(root)).replace('\\','/') for p in (root/'runs').rglob('*') if p.is_file()}
    expected_files={p.replace('\\','/') for p in seal['files'] if Path(p).parts[0]=='runs'}
    if actual_files!=expected_files: raise ValueError('unsealed or missing run artifact')
    return expected


def evaluate():
    seal=read(OUT/'predictions_sealed.json')
    allowed=sealed_runs(OUT,seal)
    if not seal['files']: raise ValueError('no frozen predictions')
    for p,h in seal['files'].items():
        if sha(OUT/p)!=h: raise ValueError('sealed file changed: '+p)
    refs=read(OUT/'evaluation_private/reference_manifest.json')['references']
    inference={r['alias']:r for r in read(OUT/'inference_manifest.json')['cases']}
    inventory=read(ROOT/'outputs/grouping_annotation_20261101/cohort_v1/inventory.json')['records']
    results=[]; grid_audits=[]
    evaldir=OUT/'evaluation'; evaldir.mkdir(exist_ok=True)
    for refrow in refs:
        alias=refrow['alias']; raw=inference[alias]
        if sha(refrow['path'])!=refrow['sha256']: raise ValueError('reference changed')
        refrecord=read(refrow['path']); scene=RawScene.load(raw['raw_fits'],raw['raw_sha256'])
        # Evaluation-only old data plane check. No old masks/candidates are loaded.
        binding=refrecord['binding']; inv=next((r for r in inventory if r['case_id']==binding['case_id'] and r['arrays_sha256']==binding['arrays_sha256']),None)
        audit=dict(alias=alias,raw_hash_matches=binding['original_sha256']==raw['raw_sha256'],shape_matches=refrecord['shape']==[300,300],
            coordinate_contract=refrecord['coordinate_system'],historical_array_data_equals_raw_valid_pixels=False,
            source_code_evidence=['src/expert_agent/vision/preprocess.py:load_image (direct VIS_FLUX read)',
                'scripts/local_structure_annotation_20261103.py:rasterize_objects and Store.save (native centres)',
                'scripts/fragment_error_review_20261103.py:image (flip only for display)'])
        if inv:
            p=ROOT/inv['arrays_path']
            if sha(p)==binding['arrays_sha256']:
                with np.load(p,allow_pickle=False) as z:
                    historical=z['data']
                    audit['historical_array_data_equals_raw_valid_pixels']=historical.shape==scene.flux.shape and bool(np.array_equal(historical[scene.valid],scene.flux[scene.valid]))
                audit['historical_data_container_sha256']=sha(p)
        audit['eligible_for_pixel_geometry']=bool(audit['raw_hash_matches'] and audit['shape_matches'] and audit['historical_array_data_equals_raw_valid_pixels'] and refrecord['status']=='confirmed')
        grid_audits.append(audit)
        if not audit['eligible_for_pixel_geometry']:
            results.append({'case':alias,'evaluation':'qualitative_only_unverified_grid'}); continue
        masks=manual_masks(refrecord)
        observed=[(o,m) for o,m in zip(refrecord['objects'],masks) if o['kind'] in {'extended','compact','other'}]
        ref_union=np.logical_or.reduce([m for o,m in observed]) if observed else np.zeros((300,300),bool)
        np.savez_compressed(evaldir/f'{alias}_human_local_only.npz',**{o['id']:m for o,m in observed})
        for directory in sorted(OUT/'runs'/name for name in allowed if name.startswith(alias+'_r')):
            run=read(directory/'result.json'); active=[r for r in run['candidates'].values() if r['status']=='active']
            predicted=[np.load(directory/'masks'/r['mask_npy'],allow_pickle=False).astype(bool) for r in active]
            pu=np.logical_or.reduce(predicted) if predicted else np.zeros((300,300),bool)
            matrix=np.array([[overlap(p,m)['iou_geometry'] or 0 for p in predicted] for o,m in observed]).reshape(len(observed),len(predicted))
            assignment={}
            if matrix.size:
                ii,jj=linear_sum_assignment(-matrix)
                assignment={int(i):int(j) for i,j in zip(ii,jj)}
            object_rows=[]
            for i,(o,m) in enumerate(observed):
                best=int(np.argmax(matrix[i])) if len(predicted) else None
                assigned=assignment.get(i)
                row=dict(object_id=o['id'],kind=o['kind'],extent=o['extent'],
                    union_comparison=overlap(pu,m),best_candidate=active[best]['candidate_id'] if best is not None else None,
                    best_comparison=overlap(predicted[best],m) if best is not None else None,
                    assigned_candidate=active[assigned]['candidate_id'] if assigned is not None else None,
                    assigned_comparison=overlap(predicted[assigned],m) if assigned is not None else None,
                    overlapping_candidates=[r['candidate_id'] for r,p in zip(active,predicted) if (p&m).any()])
                if o['extent']!='complete': row['interpretation']='core/partial object: coverage only; no complete contour ranking'
                object_rows.append(row)
            versions=[]
            for v in run['history']:
                p=np.load(directory/'masks'/v['mask_npy'],allow_pickle=False).astype(bool)
                comparisons=[{'object_id':o['id'],**overlap(p,m)} for o,m in observed]
                versions.append(dict(candidate_id=v['candidate_id'],version=v['version'],parent_version=v['parent_version'],operation=v['operation'],
                    best_object=max(comparisons,key=lambda r:r['iou_geometry'] or 0) if comparisons else None,all_objects=comparisons))
            image=evaldir/(directory.name+'_comparison.png'); overlay(scene,pu,ref_union,image)
            result=dict(case=alias,run=directory.name,status=run['status'],model_calls=run['model_calls'],tool_calls=run['tool_calls'],
                elapsed_seconds=run['elapsed_seconds'],estimated_cost_rmb=run['estimated_cost_rmb'],candidate_count=len(active),
                reference_object_count=len(observed),objects=object_rows,versions=versions,union_geometry=overlap(pu,ref_union),
                final_mask_components=int(ndi.label(pu,structure=np.ones((3,3)))[1]),
                pixel_accuracy=None,false_positive_rate=None,arc_detection_accuracy=None,reason='partial historical morphology reference; no complete independent expert arc truth',
                summary=run['summary'],comparison_image=str(image.relative_to(OUT)))
            results.append(result)
    repeats=[]
    for alias in ['C006','C250']:
        unions=[]
        for n in [1,2]:
            d=OUT/'runs'/f'{alias}_r{n}'
            if not (d/'result.json').exists(): break
            r=read(d/'result.json'); mm=[np.load(d/'masks'/x['mask_npy'],allow_pickle=False) for x in r['candidates'].values() if x['status']=='active']
            unions.append(np.logical_or.reduce(mm) if mm else np.zeros((300,300),bool))
        if len(unions)==2: repeats.append({'case':alias,'pairwise_final_union':overlap(*unions),'limitation':'only two same-condition runs; not population stability'})
    db=OUT/'budget/budget.sqlite'
    with sqlite3.connect(db) as connection:
        costs=connection.execute('select status,count(*),sum(coalesce(charged,reserved)) from calls group by status').fetchall()
    usage={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}; response_count=0
    for d in [OUT/'runs',*OUT.glob('capability_probe*')]:
        for p in d.rglob('response*.json'):
            doc=read(p); response_count+=1
            for k in usage: usage[k]+=doc.get('metadata',{}).get('usage',{}).get(k,0)
    summary=dict(evaluation_type='historical morphology diagnostic, references withheld until all runs sealed',results=results,repeat_stability=repeats,
        grid_audits=grid_audits,provider_response_count=response_count,usage=usage,ledger_rows=costs,
        budget_used_including_unresolved_reservations_rmb=sum(x[2] for x in costs),budget_cap_rmb=20)
    write_json(evaldir/'metrics.json',summary)
    write_json(evaldir/'reference_grid_audit.json',grid_audits)
    render_report(summary)
    print(json.dumps({'runs':len(results),'grid_verified':sum(r['eligible_for_pixel_geometry'] for r in grid_audits),
        'responses':response_count,'cost_rmb_including_reservation':summary['budget_used_including_unresolved_reservations_rmb'],
        'cases':[{'run':r.get('run'),'iou':r.get('union_geometry',{}).get('iou_geometry'),'coverage':r.get('union_geometry',{}).get('reference_coverage')} for r in results]},ensure_ascii=True))


def render_report(summary):
    esc=lambda s:html.escape(str(s))
    parts=['''<!doctype html><meta charset="utf-8"><title>LLM-First Arc Discovery</title>
<style>body{font:16px/1.6 system-ui;margin:30px auto;max-width:1280px;background:#111827;color:#e5e7eb}a{color:#7dd3fc}section{padding:24px;margin:24px 0;background:#1f2937;border-radius:14px}img{max-width:100%;background:#000} .pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #4b5563;text-align:left}summary{cursor:pointer} .warn{color:#fbbf24}.gallery{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}</style>
<h1>LLM-First Arc Discovery · 2026-11-26</h1>
<p>原始VIS/RMS → DeepSeek自主提议 → 真实像素工具 → 版本化Mask。独立实验，不替换LensAgent正式流程。</p>
<p class="warn">精确坐标两次合成核验失败；固定网格粗定位通过。下方是历史人工形态重叠诊断，不是像素分割准确率。未画区域未知，不能算误检。</p>
<p>红：模型提出、程序生成的最终Mask；绿：本地历史人工结构；黄：边界重合。人工数据没有发送给DeepSeek。</p>
<p><a href="evaluation/metrics.json">完整定量记录</a> · <a href="protocol.json">冻结运行协议</a> · <a href="isolation_verification.json">隔离检查</a> · <a href="报告_CN.md">中文研究报告</a></p>''']
    parts.append(f'<p>实际响应 {summary["provider_response_count"]}；Token {summary["usage"]["total_tokens"]:,}；保守账本占用 {summary["budget_used_including_unresolved_reservations_rmb"]:.4f} 元 / 20元。</p>')
    for r in summary['results']:
        if 'run' not in r:
            parts.append('<section>'+esc(r)+'</section>'); continue
        name=r['run']; parts.append(f'<section><h2>{name} · {r["status"]}</h2><p>{r["candidate_count"]}个保留候选；{r["model_calls"]}次模型响应，{r["tool_calls"]}次工具操作，{r["elapsed_seconds"]:.1f}秒，估计{r["estimated_cost_rmb"]:.4f}元。</p>')
        parts.append(f'<div class="pair"><div>原始VIS（全图）<img src="previews/{r["case"]}_raw.png"></div><div>人工/最终Mask叠加（中央局部）<img src="evaluation/{name}_comparison_zoom.png"></div></div>')
        parts.append(f'<p><a href="{r["comparison_image"]}">全图对照</a> · <a href="runs/{name}/result.json">全部候选/版本/模型结论</a> · <a href="runs/{name}/events.jsonl">逐次操作记录</a></p>')
        parts.append('<table><tr><th>人工对象（形态）</th><th>最佳候选</th><th>几何IoU</th><th>最终并集覆盖人工</th><th>相交候选数</th></tr>')
        for o in r['objects']:
            iou=(o['best_comparison'] or {}).get('iou_geometry') or 0
            parts.append(f'<tr><td>{o["object_id"]} / {o["kind"]}</td><td>{o["best_candidate"]}</td><td>{iou:.3f}</td><td>{o["union_comparison"]["reference_coverage"]:.1%}</td><td>{len(o["overlapping_candidates"])}</td></tr>')
        parts.append('</table><details><summary>DeepSeek最终解释（未经自动认证）</summary><p>'+esc(r['summary'])+'</p></details>')
        run=read(OUT/'runs'/name/'result.json'); parts.append('<details><summary>所有版本及可下载Mask</summary><div class="gallery">')
        for v in run['history']:
            base=f'runs/{name}/masks/'; img=Path(v['overlay']['path']).name
            parts.append(f'<div><p>{v["candidate_id"]} {v["version"]} {v["operation"]}</p><a href="{base+img}"><img src="{base+img}"></a><a href="{base+v["mask_npy"]}">NPY</a> · <a href="{base+v["mask_fits"]}">FITS</a></div>')
        parts.append('</div></details></section>')
    parts.append('<h2>两次运行的一致性</h2><pre>'+esc(json.dumps(summary['repeat_stability'],ensure_ascii=False,indent=2))+'</pre>')
    (OUT/'index.html').write_text('\n'.join(parts),encoding='utf8')


if __name__=='__main__': evaluate()
