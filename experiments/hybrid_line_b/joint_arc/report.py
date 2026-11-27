"""Freeze the whole cohort before evaluating historical partial references."""
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from experiments.hybrid_line_b.pipeline.report import seal,verify,flow
from experiments.hybrid_line_b.arc_deblend.report import evaluate
from experiments.hybrid_line_b.metrics import collect_runs,ledger_usage
from .run import CASES,BATCH,sources


def report(lane):
    lane=Path(lane);root=lane/'outputs/hybrid_line_b/joint_arc_20261126'
    manifest=json.loads((root/'inputs_manifest.json').read_text(encoding='utf8'))
    for case in CASES:
        out=root/'runs'/(case+'_r1')
        if not ((out/'workflow.json').exists() or (out/'failure.json').exists()):raise ValueError('Cohort incomplete before evaluation: '+case)
    for p,h in manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Source input changed')
    frozen=seal(root);verify(root,frozen)
    rows,total=collect_runs(root);ledger=ledger_usage(lane,BATCH)
    details=[];fits_count=0
    for row in rows:
        out=root/'runs'/row['run'];state=json.loads((out/'state.json').read_text(encoding='utf8'))
        protocol=json.loads((out/'executed_protocol.json').read_text(encoding='utf8'))
        for p,h in json.loads((out/'executed_sources.json').read_text(encoding='utf8')).items():
            if file_sha(root/'executed_sources'/protocol['revision']/p)!=h:raise ValueError('Execution source changed')
        ds=json.loads((out/'tools/deblend_diagnostics.json').read_text(encoding='utf8')) if (out/'tools/deblend_diagnostics.json').exists() else []
        actions=[a for p in (out/'nodes').rglob('reply_*.json') for a in json.loads(p.read_text(encoding='utf8')).get('actions',[])]
        decisions=[a for a in actions if a['name']=='choose_partition']
        relations=[a for a in actions if a['name'] in ('stitch','system','select','revisit')]
        for p in (out/'masks').glob('V*.fits'):
            with fits.open(p) as h:mask=h[0].data.copy()
            if not np.array_equal(mask,np.load(p.with_suffix('.npy'),allow_pickle=False)):raise ValueError('Mask FITS mismatch')
            fits_count+=1
        # Union may stay identical after an uncertain split: inspect partition/structure changes separately.
        with np.load(out/'masks/V0000.npz',allow_pickle=False) as z:initial={k:z[k].astype(bool) for k in z.files}
        with np.load(out/f"masks/V{row['mask_version']:04d}.npz",allow_pickle=False) as z:final={k:z[k].astype(bool) for k in z.files}
        details.append(dict(run=row['run'],diagnostics=ds,decisions=decisions,relations=relations,
            initial_structures=len(initial),final_structures=len(final),active=state['active'],
            node_uncertainties={k:v['uncertainties'] for k,v in state['nodes'].items()},
            rejection_errors=[a['result'].get('error') for a in actions if a['result'].get('status')=='rejected']))
    summary=dict(target='reference_guided_whole_chain',runs=rows,total=total,ledger=ledger,details=details,
        scientific_accuracy=None,ABC_accuracy=None,development_only=True)
    atomic_json(root/'summary.json',summary)
    evaluation=evaluate(lane,root,manifest,rows)
    atomic_json(root/'verification.json',dict(sealed_files=len(frozen),mask_FITS_readbacks=fits_count,
        source_inputs_unchanged=True,execution_sources_verified=True,current_offline_sources=sources(lane)))
    lines=['# B线：跨弧段调查与整链开发验证','',
        '仅旧识别+来源核实传统前景；无建模网络。其他参照段由LLM显式提出，属于竞争同源假设；不是确认的真实弧，也不是物理质量模型。',
        '初步拼接/组合 → 跨弧段视觉调查 → 更新拼接/组合 → 复核 → 至多一次视觉回访并重算下游。未知可拆开都保留，不强制删除。',
        '当前5例均为已知开发样本，历史人工参考此前批次已查阅，但本轮未提供给模型；本轮全部预测封存后才计算参考对照。非盲测、非独立泛化。',
        '', '|运行|完整流程退出|Mask版本|调用|工具|协议错误|估算元|', '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        s=r['statistics'];lines.append(f"|{r['run']}|{r['workflow_completed']}|{r['mask_version']}|{s['calls']}|{s['tools']}|{s['errors']}|{s['cost_rmb']:.3f}|")
    lines += ['', '节点退出不是科学正确。精确Mask为runs/<case>/masks/V*.fits与npz，原生300x300数组[y,x]；不填暗像素。',
        '', '## 逐例：实际操作、改善证据与瓶颈']
    for r,d in zip(rows,details):
        ev=next((e for e in evaluation if e.get('run')==r['run']),{})
        lines += ['', '### '+r['run'],
            f"结构数{d['initial_structures']}→{d['final_structures']}；诊断{len(d['diagnostics'])}次；版本V{r['mask_version']:04d}。",
            '参考覆盖/损伤仅针对partial形态，不是误检率；union不变时仍需检查是否合理拆分。',
            '```json',json.dumps(dict(diagnostics=[dict(target=x['structure'],references=x['references'],geometry=x['geometry'],Q=x['proposal_ids']) for x in d['diagnostics']],
                decisions=d['decisions'],relations=d['relations'],evaluation=ev,errors=d['rejection_errors'],uncertainties=d['node_uncertainties']),ensure_ascii=False,indent=2),'```']
    lines += ['', '## 成本与限制','```json',json.dumps(dict(total=total,ledger=ledger),ensure_ascii=False,indent=2),'```',
        '费用为保守估算含失败预留，非账单；全部调用与重试共用20元上限。耗时为各节点累计，不等于并行墙钟时间。',
        '几何拟合不适用不阻断分水岭或下游关系；曲线只约束已观测范围，不声称所有反像位置。身份未决、前景残差与同曝光相关性保留。',
        'C030无人工像素参考；C048/C250参考主要是compact形态，不能当成arc真值。ABC保持null，系统选择非物理确认。']
    (root/'报告_CN.md').write_text('\n'.join(lines),encoding='utf8')
    flow(lane,summary)
    print(json.dumps(dict(total=total,ledger=ledger,sealed=len(frozen)),ensure_ascii=False))
    return summary


if __name__=='__main__':report(Path(__file__).resolve().parents[3])
