"""Seal predictions before local references; report mechanics and science separately."""
from expert_agent.portable_fonts import portable_font
from pathlib import Path
import gzip
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha


def seal(root):
    root=Path(root);record={str(p.relative_to(root)):file_sha(p) for p in sorted((root/'runs').rglob('*')) if p.is_file()}
    path=root/'predictions_sealed.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf8'));verify(root,previous);return previous
    atomic_json(path,record);return record


def verify(root,record):
    actual={str(p.relative_to(root)):file_sha(p) for p in sorted((Path(root)/'runs').rglob('*')) if p.is_file()}
    if actual!=record:raise ValueError('Sealed prediction set changed')


def report(lane):
    from .run import CASES
    lane=Path(lane);root=lane/'outputs/hybrid_line_b/node_workflow'
    inputs_manifest=json.loads((lane/'outputs/hybrid_line_b/input_manifest.json').read_text(encoding='utf8'))
    for p,h in inputs_manifest['source_files'].items():
        if file_sha(p)!=h:raise ValueError('Original input changed: '+p)
    for case in CASES:
        directory=root/'runs'/f'{case}_r1'
        if not ((directory/'workflow.json').exists() or (directory/'failure.json').exists()):
            raise ValueError('Complete planned cohort before reference evaluation: '+case)
    sealed=seal(root);verify(root,sealed)
    for directory in (root/'runs').iterdir():
        sources=directory/'executed_sources.json'
        if not sources.exists():continue
        protocol=directory/'executed_protocol.json'
        snapshot=root/'executed_sources'
        if protocol.exists():snapshot=snapshot/json.loads(protocol.read_text(encoding='utf8'))['revision']
        for rel,h in json.loads(sources.read_text(encoding='utf8')).items():
            if file_sha(snapshot/rel)!=h:raise ValueError('Executed source snapshot changed')
    from experiments.hybrid_line_b.metrics import collect_runs,ledger_usage
    rows,total=collect_runs(root)
    ledger=ledger_usage(lane,'b-nodes-20261126-01')
    summary=dict(runs=rows,total=total,ledger=ledger,scientific_accuracy=None,ABC_accuracy=None,
        limitations=['Development cohort; not independent generalization.','Agent claims and completion do not establish physical truth.',
                     'Historical partial drawing is not complete expert arc truth.','One model in different sessions is not independent scientific replication.'])
    atomic_json(root/'summary.json',summary)
    # References are read ONLY here, after the full batch has been sealed.
    evaluate(lane,root,rows)
    table=['|运行|节点完成|Mask版|调用|工具|错误|估算元|','|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        s=row['statistics'];table.append(f"|{row['run']}|{row['workflow_completed']}|{row['mask_version']}|{s['calls']}|{s['tools']}|{s['errors']}|{s['cost_rmb']:.3f}|")
    error_counts={};node_counts={};actions={}
    for p in (root/'runs').rglob('reply_*.json'):
        rec=json.loads(p.read_text(encoding='utf8'))
        for action in rec.get('actions',[]):
            actions[action['name']]=actions.get(action['name'],0)+1
            if action['result'].get('status')=='rejected':
                error=action['result'].get('error','unknown');error_counts[error]=error_counts.get(error,0)+1
    for row in rows:
        for node,values in row['node_status'].items():node_counts[node]=node_counts.get(node,0)+values.count('completed')
    atomic_json(root/'error_analysis.json',dict(rejections=error_counts,actions=actions,completed_nodes=node_counts,
        overflow_errors='Included in node error totals; operation overflow is rejected explicitly.',
        all_masks_unchanged=all(r['mask_version']==0 for r in rows),
        demonstrated=['actual inspection and matched foreground/geometry measurement','saved per-object assertions',
                      'C104 competing exact-union same-image proposals','program system generation and explicit abstention'],
        not_demonstrated=['real pixel intervention gain','real revisit gain','correct system selection','independent ABC accuracy']))
    text='''# B线完整节点与紧凑上下文实验

三个角色：视觉调查、结构解释（拼接/组合两个节点）、争议复核。程序维护精确像素/版本/来源/预算，最终形成评级输入，ABC=null，等待独立校准。

输入来自已核验的旧识别和传统前景。禁止分解建模网络，原项目/另一线只读。本批b-nodes-20261126-01统一20元，与旧批次分开；无自动重置。

默认两张图与当前结构/近期证据。每次调用重新构造当前工作上下文，不追加全部对话。所有原始请求/回应/算法回执本地保留。工具失败只拒绝该行动，之前记录保留。改Mask后旧测量/关系作废并重建下游；修改图必须成功发给模型后才能结束。

'''+ '\n'.join(table)+'\n\n统计：\n'+json.dumps(total,ensure_ascii=False,indent=2)+\
        '\n\n共享SQLite账本核对：\n'+json.dumps(ledger,ensure_ascii=False,indent=2)+'''

费用为既有客户端含汇率和安全余量的保守估算，不是供应商账单。错误数为工具/输出局部拒绝，不等于天文误识别数。完整流程通过不等于科学正确。

真实调用、错误与Agent原话见各run/nodes；Mask可从run/masks/V*.npy或FITS读取，原生300×300左下坐标，图像只在显示时翻转。Mask变更历史见state.json；拼接仅精确并集，不填间隙。系统内部拒绝重复结构，竞争系统可以重叠。

人工对照在全部预测封存后进行，见evaluation.json及comparison叠加图。局部几何覆盖、IoU不是完整分割准确率，partial范围外不是误检真值。拼接/组合仍需独立人工成员参考，未据自评宣称科学收益。

## 本轮实际效果与失败

- 三例六次会话：C006_r1/C104_r1属于不同协议的调试失败；C006_r2/C104_r2/C250_r1属于5b0991eadf7d版，三例均保存四节点退出状态，但C006/C104仍有角色证据引用拒绝。最后1af0d6547ca2版仅实跑C250_r2，15条判断保存，0条实际工具拒绝（2次超出每响应4操作上限的操作被明确拒绝），尚无同版多例稳定性证据。不同协议不是同条件重复。
- 初始文字输入约1.6—1.8千字符，默认原图+编号叠加两张；详细裁图和测量按需返回。完整请求中的文字范围和图片数见summary；87次请求平均输入约5712 token。相较旧表达实验约94022 token/次明显缩小，但样本、图量及输出上限不同，这是工程诊断，不是受控科学优劣实验。
- C104_r2实际调用stitch，提出S1/S2/S3/S4和S1/S2/S3两组竞争同一像解释，程序生成精确并集；未填桥接像素，尚无人类独立归属验证。C250_r2保留S3单片方案，调用程序生成系统，明确select([])弃权。没有非空首选系统。
- 所有真实运行Mask均V0000：没有apply_region、set_active、split、restore_version，也没有真实回访。因此本轮证明部分调查和关系操作确实接入，不证明区域修订收益。所有新版本/撤销/过期失效/回访路径仅有离线测试支持。
- 人工partial参考覆盖：C006约52%、C104约61%、C250约67%；与各自初始旧Mask完全相同，改变像素均0。未改善轮廓，也未宣称这些值是分割准确率。
- 科学解释仍有问题：C006文本把native y>中心的S7称为南侧，方向词与坐标不一致；C104存在“正残差因此不能只由前景解释”的推断跳跃；C250偏向前景残留解释，但缺少独立排除弧像证据。复核角色没有可靠纠正这些问题。同一模型不同角色不是独立科学认证。
- 前景阶段复用经原始FITS/输入hash/传统方法核验的已有拟合缓存，本次没有重新执行全部前景拟合，也没有验证任意新FITS接入。外部分组/组合模型有历史训练暴露，不能宣称新样本泛化。
- 工程故障已修：旧哈希格式、科学工具必填参数、真实图消费、角色消费、跨版本图、封存顺序；同版只读数据档现在复用不重写。报告失败行/费用统计已修，最后这项与不可变归档修复只有离线验证，未倒填真实运行结果。实跑源码均保留。

## 下一步

优先做一个有明确可验证边界问题的区域调查对照，验证提案→真实修改→新图回看→保留/撤销，而非扩到335例。同步用独立人工成员参考审查C104两组拼接，并验证系统选择；保留无解和多个系统。需要约束“测量现象”到“因果结论”的跃迁，角色拆分本身没有解决科学判断。

运行入口pipeline.run默认离线；--live只允许用户明确授权的批次。当前批次已封存，入口拒绝同批新增预测。pipeline.report为离线封存/核算/对照入口，完整产物在各run及comparison目录。

## 逐例产物

叠加图：红色为最终程序Mask边界，绿色为历史partial参考，黄色为重合边界。参考不提供给模型。

- C006：[原图叠加](comparison/C006_r2.png)、[局部放大](comparison/C006_r2_zoom.png)、[最终FITS](runs/C006_r2/masks/V0000.fits)、[原生NPY](runs/C006_r2/masks/V0000.npy)、[研究状态](runs/C006_r2/state.json)。
- C104：[原图叠加](comparison/C104_r2.png)、[局部放大](comparison/C104_r2_zoom.png)、[最终FITS](runs/C104_r2/masks/V0000.fits)、[原生NPY](runs/C104_r2/masks/V0000.npy)、[研究状态](runs/C104_r2/state.json)。
- C250：[原图叠加](comparison/C250_r2.png)、[局部放大](comparison/C250_r2_zoom.png)、[最终FITS](runs/C250_r2/masks/V0000.fits)、[原生NPY](runs/C250_r2/masks/V0000.npy)、[研究状态](runs/C250_r2/state.json)。

完整回归152项通过，见verification_tests.txt。独立审查核对401项封存文件、66项实跑源码，日志费用与SQLite一致。实跑后的统计/不可变归档修复只做离线回归，没有追加调用。
'''
    (root/'报告_CN.md').write_text(text,encoding='utf8')
    current=list((lane/'experiments/hybrid_line_b/pipeline').glob('*.py'))+[lane/'experiments/hybrid_line_b/metrics.py',lane/'tests/test_b_node_workflow.py']
    atomic_json(root/'final_offline_sources.json',dict(sources={str(p.relative_to(lane)):file_sha(p) for p in current},
        note='Current offline-reviewed code. Exact real-run revisions remain separately frozen and are not replaced.'))
    flow(lane,summary)
    from experiments.hybrid_line_b.dashboard import sync_if_approved
    atomic_json(root/'dashboard_sync.json',sync_if_approved(lane))
    return summary


def evaluate(lane,root,rows):
    from experiments.llm_first_arc_discovery.evaluate import manual_masks,overlap,overlay
    isolation=json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'));source=Path(isolation['source_root'])
    manifest=source/'outputs/llm_first_arc_discovery_20261126/evaluation_private/reference_manifest.json'
    if not manifest.exists():atomic_json(root/'evaluation.json',{'status':'unavailable','reason':'No verified reference manifest'});return
    refs=json.loads(manifest.read_text(encoding='utf8'))['references'];out=[]
    inputs_manifest=json.loads((lane/'outputs/hybrid_line_b/input_manifest.json').read_text(encoding='utf8'))
    for row in rows:
        alias=row['run'].split('_')[0];r=next((x for x in refs if x['alias']==alias),None)
        if not r:out.append(dict(run=row['run'],status='no_reference'));continue
        if file_sha(r['path'])!=r['sha256']:raise ValueError('Reference changed')
        record=json.loads(Path(r['path']).read_text(encoding='utf8'))
        binding=json.loads((root/'runs'/row['run']/'input_binding.json').read_text(encoding='utf8'))
        rawhash=binding['original']['raw_fits_sha256']
        if record['binding']['original_sha256']!=rawhash or record['shape']!=[300,300] or record['status']!='confirmed':
            out.append(dict(run=row['run'],status='unverified_grid'));continue
        # Independently verify the original human grid's array data against the batch raw cache.
        arrayhash=record['binding']['arrays_sha256'];arraypath=next((Path(p) for p,h in inputs_manifest['source_files'].items() if h==arrayhash),None)
        if arraypath is None:out.append(dict(run=row['run'],status='unverified_human_array'));continue
        masks=manual_masks(record);ref=np.zeros((300,300),bool)
        for obj,m in zip(record['objects'],masks):
            if obj['kind'] in {'extended','compact','other'}:ref|=m
        directory=root/'runs'/row['run'];base=np.load(directory/'masks/V0000.npy',allow_pickle=False)
        final=np.load(directory/f"masks/V{row['mask_version']:04d}.npy",allow_pickle=False)
        with np.load(arraypath,allow_pickle=False) as z:
            raw=z['data'].copy();rms=z['rms'].copy()
        from experiments.llm_first_arc_discovery.core import RawScene
        from astropy.io import fits
        scene=RawScene(raw,rms,fits.Header(),{})
        outdir=root/'comparison';outdir.mkdir(exist_ok=True)
        overlay(scene,final,ref,outdir/(row['run']+'.png'))
        out.append(dict(run=row['run'],reference_sha256=r['sha256'],reference_type='partial historical morphology',
            baseline=overlap(base,ref),final=overlap(final,ref),changed_pixels=int((base^final).sum()),
            pixel_accuracy=None,false_positive_rate=None,grouping_accuracy=None))
    atomic_json(root/'evaluation.json',out)


def flow(lane,summary):
    im=Image.new('RGB',(1500,1040),'#101827');d=ImageDraw.Draw(im)
    font=portable_font('C:/Windows/Fonts/msyh.ttc',29);small=portable_font('C:/Windows/Fonts/msyh.ttc',22)
    d.text((45,20),'LensAgent B线｜完整节点流程与紧凑信息',font=font,fill='white')
    texts=[('输入与传统前景 / 旧识别','原图、RMS和来源核验；无建模网络'),
           ('视觉调查与区域修订','按问题看图/测量；修改后图回看；保留未决'),
           ('碎片拼接','无排名初判 → 程序/LLM提案 → 同一像竞争解释'),
           ('系统组合','程序生成与LLM新组合；成员冲突校验；保留多个解释'),
           ('争议复核与有界回访','独立会话检查具体判断；至多一次回访并重跑下游'),
           ('评级入口','冻结证据综合；ABC待校准；工程通过≠科学通过')]
    local=summary.get('target')=='local_deblend_only'
    joint=summary.get('target')=='reference_guided_whole_chain'
    if summary.get('target')=='scoped_image_handoff':
        texts[1]=('原图观察与有界调查','框坐标顺序显式；工具返回真实像素与测量；问题据实保留')
        texts[2]=('当前工作块：逐像语义与有效选择保留','单块独立 / 已拼好不再合并 / 未决；标签提示不抹掉合法I')
        texts[3]=('系统假设保留与持续交接','自提H及成员映射固定可见；允许多个竞争假设；非物理确认')
        texts[4]=('封存后人工成员参考核对','候选池、最终拼接、完整系统分别计覆盖；草稿/未知不计负例')
    if summary.get('target')=='explicit_closeout_handoff':
        texts[1]=('视觉调查与有界回访','原图/工具证据 → 保留、修订或明确暂缓；版本绑定')
        texts[2]=('当前工作块：显式节点收尾','多方案 / 暂缓 / 沿用 / 未完成；保存原因码、理由和IDs')
        texts[3]=('拼接到系统的显式交接','上游已保留或明确标为探索；未选候选不冒充认可')
        texts[4]=('封存后人工答案覆盖核对','候选池覆盖与最终选择分开；草稿/未知不计负例')
    if joint:
        texts[1]=('初步拼接与系统假设','LLM先提出竞争关系；未知可保留，不把候选当真值')
        texts[2]=('当前工作块：跨弧段调查与结构修订','其他S作明确参照；待查S不训练；先看Q，保留/拆开未决/退出')
        texts[3]=('更新拼接与系统组合','新Mask版本使旧关系失效；按真实子结构重新提出与选择')
        texts[4]=('复核与有界回访','固定候选图交接；模型显式结束；至多一次回访并重算')
    if local:
        texts[1]=('当前工作块：结构内部亮峰调查与可撤销分离','排除峰邻域拟合；自由圆/二次曲线/直线；先看候选再选择')
        texts[2]=('碎片拼接：接口保留，本批不作LLM选择','新版本只重建精确像支持与程序候选；不宣称拼接改善')
        texts[3]=('系统组合：接口保留，本批不作LLM选择','排序分不是正确率；无新系统科学验收')
        texts[4]=('独立会话复核：看新图、保留未决或撤销','同一DeepSeek模型；不是独立科学真值')
    for i,(title,sub) in enumerate(texts):
        y=85+i*140;d.rounded_rectangle((40,y,1460,y+110),radius=14,fill='#224454' if i<5 else '#454858')
        d.text((60,y+12),title,font=font,fill='white');d.text((60,y+60),sub,font=small,fill='#e1e7ef')
    d.text((45,918),'当前：5例已有整链记录；1例拆分，两块语义仍有错误；科学净收益未通过' if joint else '当前：亮峰分离小批量开发验证；科学收益据实报告，系统选择与ABC未验收' if local else '当前：节点已接通；区域修订收益、正确系统选择与ABC尚未验收',font=small,fill='#ffcf80')
    total=summary['total'];d.text((45,960),f"{len(summary['runs'])}次样本运行｜{total['calls']}次调用｜估算{total['cost_rmb']:.2f}/20元｜见统一报告与逐例记录",font=small,fill='#ffcf80')
    d.text((45,1004),'交互入口：B线流程总览.html · 分S精确Mask查看 / 调查轨迹 / 信息审计 / 人工对照',font=small,fill='#c2cad8')
    path=lane/'outputs/backend_architecture_map/global-flow.png';path.parent.mkdir(exist_ok=True);im.save(path)


if __name__=='__main__':
    result=report(Path(__file__).resolve().parents[3]);print(json.dumps(result['total'],ensure_ascii=False))
