"""Freeze complete local-deblend batch, then compare historical partial drawings offline."""
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from experiments.hybrid_line_b.metrics import collect_runs,ledger_usage
from experiments.hybrid_line_b.pipeline.report import seal,verify
from .run import BATCH


def evaluate(lane,root,manifest,rows):
    from experiments.llm_first_arc_discovery.evaluate import manual_masks,overlap,overlay
    from experiments.llm_first_arc_discovery.core import RawScene
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    refmanifest=source/'outputs/llm_first_arc_discovery_20261126/evaluation_private/reference_manifest.json'
    if not refmanifest.exists():return [{'status':'no_reference_manifest'}]
    references=json.loads(refmanifest.read_text(encoding='utf8'))['references'];results=[]
    for row in rows:
        alias=row['run'].split('_')[0];ref=next((r for r in references if r['alias']==alias),None)
        if not ref:results.append(dict(run=row['run'],status='no_human_pixel_reference'));continue
        if file_sha(ref['path'])!=ref['sha256']:raise ValueError('Human reference changed')
        record=json.loads(Path(ref['path']).read_text(encoding='utf8'))
        inputrow=next(r for r in manifest['cases'] if r['case']==alias)
        if record['binding']['original_sha256']!=inputrow['raw_fits_sha256'] or record['shape']!=[300,300] or record['status']!='confirmed':
            results.append(dict(run=row['run'],status='human_grid_unverified'));continue
        sourcearray=next((Path(p) for p,h in manifest['source_files'].items() if h==record['binding']['arrays_sha256']),None)
        if sourcearray is None:results.append(dict(run=row['run'],status='human_array_unverified'));continue
        masks=manual_masks(record);union=np.zeros((300,300),bool);extended=union.copy()
        objects=[]
        for obj,m in zip(record['objects'],masks):
            if obj['kind'] in ('extended','compact','other'):union|=m
            if obj['kind']=='extended':extended|=m
            objects.append(dict(id=obj['id'],kind=obj['kind'],extent=obj.get('extent','unknown'),pixels=int(m.sum())))
        directory=root/'runs'/row['run'];versions=[]
        baseline=np.load(directory/'masks/V0000.npy',allow_pickle=False).astype(bool)
        for p in sorted((directory/'masks').glob('V*.npy')):
            pred=np.load(p,allow_pickle=False).astype(bool)
            versions.append(dict(version=p.stem,all_visible_morphology=overlap(pred,union),
                extended_morphology=overlap(pred,extended),changed_pixels=int((baseline^pred).sum()),
                removed_extended_reference_pixels=int((baseline&~pred&extended).sum()),
                removed_all_reference_pixels=int((baseline&~pred&union).sum())))
        with np.load(sourcearray,allow_pickle=False) as z:raw=z['data'].copy();rms=z['rms'].copy()
        scene=RawScene(raw,rms,fits.Header(),{});final=np.load(directory/f"masks/V{row['mask_version']:04d}.npy",allow_pickle=False)
        out=root/'comparison';out.mkdir(exist_ok=True);overlay(scene,final,union,out/(row['run']+'.png'))
        results.append(dict(run=row['run'],status='partial_reference_geometry',reference_sha256=ref['sha256'],objects=objects,versions=versions,
            baseline=versions[0]['all_visible_morphology'],final=versions[-1]['all_visible_morphology'],
            changed_pixels=versions[-1]['changed_pixels'],reference_type='historical partial morphology; compact does not imply unrelated',
            segmentation_accuracy=None,contamination_accuracy=None))
    atomic_json(root/'evaluation.json',results);return results


def report(lane):
    lane=Path(lane).resolve();root=lane/'outputs/hybrid_line_b/arc_deblend_20261126'
    manifest=json.loads((root/'inputs_manifest.json').read_text(encoding='utf8'))
    for row in manifest['cases']:
        out=root/'runs'/(row['case']+'_r1')
        if not ((out/'workflow.json').exists() or (out/'failure.json').exists()):raise ValueError('Finish cohort before reference evaluation: '+row['case'])
    for p,h in manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Original input changed')
    record=seal(root);verify(root,record)
    for directory in (root/'runs').iterdir():
        if not (directory/'executed_protocol.json').exists():continue
        revision=json.loads((directory/'executed_protocol.json').read_text(encoding='utf8'))['revision']
        for rel,h in json.loads((directory/'executed_sources.json').read_text(encoding='utf8')).items():
            if file_sha(root/'executed_sources'/revision/rel)!=h:raise ValueError('Executed source snapshot mismatch')
    rows,total=collect_runs(root);ledger=ledger_usage(lane,BATCH);details=[]
    for row in rows:
        directory=root/'runs'/row['run'];state=json.loads((directory/'state.json').read_text(encoding='utf8'))
        diagnostics=json.loads((directory/'tools/deblend_diagnostics.json').read_text(encoding='utf8')) if (directory/'tools/deblend_diagnostics.json').exists() else []
        decisions=[e for e in state['events'] if e['operation'] in ('choose_partition','keep_partition')]
        details.append(dict(run=row['run'],investigations=len(diagnostics),diagnostics=diagnostics,
                            decisions=decisions,versions=row['mask_version'],uncertainties={k:v['uncertainties'] for k,v in state['nodes'].items()}))
    summary=dict(runs=rows,total=total,ledger=ledger,target='local_deblend_only',planned_cases=len(manifest['cases']),
                 scientific_accuracy=None,ABC_accuracy=None,details=details,skipped=manifest['skipped'])
    atomic_json(root/'summary.json',summary)
    evaluation=evaluate(lane,root,manifest,rows)
    lines=['# 局部弧几何与混合结构分离：实际结果','',
        'B线独立实验；旧识别、原始VIS/RMS、来源核实传统前景；不使用分解建模网络。几何不是临界曲线，偏离当前弧不能证明前景身份。',
        '', '初始输入加入分S高清图。模型自主选择峰点，程序在排除峰邻域后比较自由圆弧、局部二次曲线、直线；返回PSF尺度偏离、留出块拟合误差与不确定性。几何分区与种子分水岭仅产生候选，不自动删除；LLM须先看到图，再选择保持、拆分未决或退出分出部分，并看新图/可撤销。',
        '', '|运行|诊断次数|Mask版本|节点结束|调用|工具拒绝/错误|估算元|','|---|---:|---:|---|---:|---:|---:|']
    for row,d in zip(rows,details):
        s=row['statistics'];lines.append(f"|{row['run']}|{d['investigations']}|{row['mask_version']}|{row['workflow_completed']}|{s['calls']}|{s['errors']}|{s['cost_rmb']:.3f}|")
    lines += ['', '## 成本与记录',json.dumps(dict(total=total,ledger=ledger),ensure_ascii=False,indent=2),
        '', '费用为既有客户端保守估算非账单；失败/预留由共享账本核对。所有案例和重复同批上限20元，不按会话重置。',
        '', '## 对照与适用边界',
        'synthetic_controls.json是已知几何工具诊断：点位置已知，不是LLM自主发现。离弧峰、弧上亮结、干净弧、部分混合均保留；分水岭有大量真弧被划入分出区域的风险，不应自动执行。',
        'evaluation.json在完整预测封存后读取历史partial人工绘图，逐Mask版本比较全形态及extended覆盖与损失。compact人工形态不是无关天体真值；缺参考的案例只做定性检查，不给准确率。C104已被用户指出问题，为开发诊断，不是盲发现。',
        '前景与旧识别输入复用经原图及权重重放核验的缓存；额外C008因前景来源不在已核实方法范围跳过。7例选择不使用ABC，但不能称独立随机测试或已知干净弧/真亮结真实控制集。',
        '只运行局部分离与复核；下游在新版本上重新构建精确像/系统候选以核验交接，没有新增正式ABC，也不宣称后续系统选择改善。',
        '', '## 逐例操作及未决']
    for d in details:
        lines += ['', '### '+d['run'],json.dumps(dict(decisions=d['decisions'],uncertainties=d['uncertainties']),ensure_ascii=False,indent=2)]
    detail_lines=lines
    # Put the scientific outcome ahead of the detailed original trace summary.
    mechanical=json.loads((root/'mechanical_audit.json').read_text(encoding='utf8')) if (root/'mechanical_audit.json').exists() else []
    lines=['# 本轮结论：工具参与成立，真实分离改善未成立','',
        '**7例真实样本完成视觉调查及复核，全部仍是V0000；C104蓝色结构的无关亮斑没有解决。** 9次尝试包括C104两次连接中断，失败与费用均保留。不能把节点结束、诊断图或离线单测当作真实像素干预成功。',
        '', '## 已实际发生的流程',
        '原图/RMS及来源核实的传统前景 → 旧网络精确结构 → 高清S图 → DeepSeek自主选择峰与局部观察/测量 → 排峰拟合和竞争分区 → 模型实际收到诊断图 → 保存未决/结束 → 程序重建下游候选。没有运行正式拼接、组合决策或ABC。',
        '几何比较自由中心圆弧、PCA局部二次曲线与直线；PSF块留出误差选择，记录稳定性及外推限制。不是以前景为圆心的硬圆，不是临界曲线。分离只划分已有支持，不补造像素；分出部分可独立保留未决。',
        '', '|完成运行|调查S|剩余拟合像素|几何状态|分区提案|最终Mask|',
        '|---|---|---:|---|---|---|']
    for m in mechanical:
        if not next((r['workflow_completed'] for r in rows if r['run']==m['run']),False):continue
        d=m['diagnostics'][0] if m['diagnostics'] else {}
        lines.append(f"|{m['run']}|{d.get('structure','—')}|{d.get('training_pixels','—')}|{d.get('status','—')}|{','.join(d.get('proposals',[])) or '无'}|V0000 未修改|")
    lines += ['', '6例排峰后仅剩0–4个像素，不足以拟合；返回未约束而没有提供可靠几何方案。原子碎片太小使本工具适用范围受限。C104余31像素，有Q1/Q2；mechanical_audit.json核对其诊断图确实进入成功返回的模型请求，模型仍未调用choose_partition，而在结束理由中保留原样。',
        '', '## C104：有候选，但不能宣称成功',
        '- 查询点(151,162)，当前S1为93像素。Q1几何带分区保留78、分出15；Q2分水岭保留16、分出77。二者均未实际应用。',
        '- 封存后的人工作图对照：Q1分出区域与已画延展参考重合0像素；Q2会移出9个已画延展像素。部分参考以外仍未知，0重合不等于15像素全是污染；compact形态也不是无关天体标签。',
        '- 模型把距拟合轨迹0.604 PSF误述成距中心核0.6 PSF。对程序前景参考(150,149)，真实距离为13.038像素、3.473 PSF。模型还引用圆的训练RMS支持弯曲，而工具按留出误差与简化规则选的是line。这是科学解释失败，不采纳其自评。',
        '- 保留未决是允许的；本轮没有实际像素修订、修改后复核、真实撤销或净收益证据。',
        '', '## 合成机制对照（工具，非LLM发现）',
        '|已知场景|几何带提案结果|分水岭风险|','|---|---|---|',
        '|离弧峰|移出21/21模拟污染像素，真弧损失0|本场景无独立不同方案|',
        '|弧上亮结|不提出离带删除|候选会移出159/226真弧像素（70.4%）|',
        '|干净弧|不提出离带删除|候选会移出128/226真弧像素（56.6%）|',
        '|部分混合峰|移出12/16模拟污染像素，真弧损失0|移出16/16污染，但损伤159真弧像素|',
        'verified_controls/synthetic_controls.json为修复外推限制后重新计算的已知几何对照，保留最初控制产物；均由程序给定峰位，不是自主发现成功率。分水岭不宜自动选；拟合带无法分解沿带重叠光。',
        '', '## 人工参考与真实效果',
        'C006/C048/C104/C250有已绑定原生网格的历史partial形态绘图；C030/C120/C200无像素参考。预测全部封存后才读取。四例人工形态覆盖约52.2%、87.4%、61.1%、67.4%（精确值见evaluation.json），前后完全相同；没有新增分割改善。C048/C250参考只有compact形态，不能把其全部当arc或污染。专家ABC不用于这里的像素真值。',
        '', '## 失败位置与下一步',
        '1. 工具可用性：单个碎片上排峰后几乎无主干；下一步应让LLM提出可信主干/多个观测段的竞争分组，再验证是否能共同约束局部曲线，不能默认所有S同源。',
        '2. 分区能力：Q1只分出偏离的一小块，Q2侵蚀已画弧；需允许沿真实弧主干提出边界/连接处切分，分别保留弧、紧致峰和重叠未决区。几何不能替代身份判断。',
        '3. 决策表达：模型看过Q仍跳过显式选择。最终离线版要求当前每个Q明确keep或修订，keep可附未决理由，绝不要求强制删像素；末轮不能跳过该检查。',
        '4. 测量解释：最终离线版给出距离两端实体、原生坐标、px/PSF单位，区分点到弧带与点到前景参考。尚需下一批真实验收，不能说此修复已经改善模型判断。',
        '建议继续有界开发，不扩大335例，不替换生产。先验证可信主干和完整亮斑分区的表达，再讨论全量精度。保持旧识别；未使用建模神经网络或其派生证据。',
        '', '## 费用、版本与边界',
        f"89次请求（87个成功响应、2次连接中断），162工具操作、4次工具/协议错误；输入494056、输出29249 Token；节点累计耗时{total['seconds']:.1f}秒（不是并行墙钟时间）。保守估算含失败预留{total['cost_rmb']:.7f}元，SQLite核对一致，上限20元；非账单。付费已停止。",
        'C030出现无有效Q时调用占位proposal而被拒绝。全部拒绝及错误见逐回合记录；系统没有因此自动改Mask。',
        '实跑以各run/executed_protocol.json与executed_sources目录为准。C104_r3及C250_r1只扩大CLI重试编号范围，科学算法/提示不变；前两次中断不是同条件稳定性结论。最终显式Q决策与距离标注是在实跑结束后的离线修复，没有重跑或回填旧结果。',
        '7例为开发样本，C104已被用户指出，非盲发现或独立泛化。原有低分/高分不作选例真值；C008因前景方法来源未通过本轮白名单而跳过。不得由本结果推出误检率、分割准确率或ABC准确率。',
        '', '入口：本工作树根目录B线流程总览.html；详细数据summary.json、evaluation.json、proposal_audit.json、mechanical_audit.json。最终Mask在runs/<case>/masks/*.fits与*.npz，可按原始300×300数组[y,x]重新读取；本轮输出保持原生像素定位，不提供新天球WCS标定。',
        '', '以下保留实际逐例预算与未决记录。','']+detail_lines
    (root/'报告_CN.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(total=total,ledger=ledger,changed_runs=sum(r['mask_version']>0 for r in rows)),ensure_ascii=False))
    return summary


if __name__=='__main__':report(Path(__file__).resolve().parents[3])
