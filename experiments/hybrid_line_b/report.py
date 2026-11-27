"""Seal and report observed B-line outcomes; never synthesize missing experiments."""
from expert_agent.portable_fonts import portable_font
import json
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.runtime import sha


def build(lane):
    lane=Path(lane).resolve();out=lane/'outputs/hybrid_line_b'
    variants=[('v1',out),('v2',out/'expression_v2')]
    rows=[];tokens=Counter();tools=Counter();bindings={}
    for label,folder in variants:
        summary=json.loads((folder/'expression_summary.json').read_text(encoding='utf8'))
        protocol=json.loads((folder/'expression_protocol.json').read_text(encoding='utf8'))
        snapshot=out/'expression_executed_sources' if label=='v1' else folder/'executed_sources'
        for rel,h in protocol['sources'].items():
            if sha(snapshot/rel)!=h:raise ValueError('Executed source snapshot mismatch')
        for row in summary['results']:
            rows.append(dict(version=label,**row))
            run=folder/'expression'/f"{row['case']}_r{row['repeat']}"
            state=json.loads((run/'analysis/analysis.json').read_text(encoding='utf8'))
            for event in state['events']:
                tokens.update(event['metadata'].get('usage',{}))
                tools.update(t['call']['function']['name'] for t in event['tools'])
        for p in (folder/'expression').rglob('*'):
            if p.is_file():bindings[str(p.relative_to(out))]=sha(p)
        bindings[str((folder/'expression_protocol.json').relative_to(out))]=sha(folder/'expression_protocol.json')
    manifest=json.loads((out/'input_manifest.json').read_text(encoding='utf8'))
    unchanged=all(sha(p)==h for p,h in manifest['source_files'].items())
    if not unchanged:raise ValueError('Original input changed')
    result=dict(environment_verified=True,expression_stability_passed=False,
        completed_by_version={v:sum(r['status']=='completed' for r in rows if r['version']==v) for v,_ in variants},
        requests=sum(r['requests'] for r in rows),responses=sum(r['replies'] for r in rows),
        tool_calls=sum(r['tools'] for r in rows),tokens=dict(tokens),tool_names=dict(tools),
        elapsed_session_seconds=sum(r['seconds'] for r in rows),estimated_batch_rmb=rows[-1]['batch_used_rmb'],
        budget_ceiling_rmb=20,raw_and_original_inputs_unchanged=unchanged,
        executed_sources_verified=True,visual_intervention_stage='not_started_gate_failed',
        composition_and_grading_stage='not_started_gate_failed',new_scientific_masks_validated=False,
        final_offline_fixes_not_live_tested=True,results=rows)
    atomic_json(out/'acceptance.json',result)
    seal=out/'predictions_sealed.json'
    frozen=dict(files=bindings,original_source_hashes=manifest['source_files'],reference_evaluation_started=False)
    if seal.exists():
        if json.loads(seal.read_text(encoding='utf8'))!=frozen:raise ValueError('Previously sealed outcomes changed')
    else:atomic_json(seal,frozen)
    table='\n'.join(f"|{r['version']}|{r['case']} r{r['repeat']}|{r['status']}|{r['replies']}|{r['tools']}|" for r in rows)
    text=f'''# B线环境与第一阶段实际验收

日期：2026-11-26。环境已配置；第一阶段稳定表达未通过。第二、三阶段未启动。

## 环境与隔离
- 工作树：G:\\CodexWorktrees\\b-hybrid-owned-20261126\\LensAgent - 副本；分支codex/ab-b-owned-20261126。
- 原项目加密密钥只读加载，未复制，不输出密钥；本线默认仍离线/付费关闭。
- 完整批次b-hybrid-20261126-01共用20元账本，包含两版全部样本/重复/修正；没有给每个会话重置额度。
- 四例C006/C048/C104/C250的原始VIS_FLUX/VIS_RMS逐像素相同；旧识别权重b4fbb5d1…与缓存记录相同，重新推断最大差异均0。
- 前景来自传统MGE或双Sérsic拟合；model/residual输入hash核对通过。prepare入口在查找任何建模预测前禁用分解通道；本轮未读取M1_Lens/M1_Source，不运行建模网络。
- 仅按需复制3份分组/系统模型JSON。其历史训练暴露仍存在，不宣称新样本泛化。
- 原始FITS/缓存/观测/模型来源核验后不变；只在本树写源码、配置、测试和输出。

## 已实施的表达接口
程序为真实回执生成与内容及回执身份绑定的句柄；LLM选择句柄，程序生成原合同的回执、路径与evidence索引。原科学角色、消费、历史、范围守卫保留。v2另在每个句柄旁说明可用角色。两版仍使用旧完整终态结构，因此尚未完成更小的增量假设工作区。

旧M2的20次提交全部复现引用层拒绝；本地投影映射264/290条链接，26条保留未解决。3/20通过此次引用/关联投影校验，其余仍有角色/范围等问题。该回放不等于整份终态通过，不是新的LLM预测或科学结果；旧记录未修改。见m2_reference_replay.json。

## 真实冷启动与重复
|版本|样本|状态|响应|工具调用|
|---|---|---|---:|---:|
{table}

v1完成2/4：C104 r1直接提交；C250 r2在补齐knowledge_gap后提交。另两次因排序分作物理反证、非知识作basis被拒。
v2完成0/4：三次将整份工具回执当具体观测支持/反证，另一次仍把非知识当basis。逐句用途提示未带来稳定收口。不能用完成数当科学准确率；两版没有ABC。

这些错误说明当前协议仍把科学判断和复杂终态填报绑在一起。程序句柄能定位真实字段，但不足以保证模型选择了适当字段、用途或解释。实际文本也仍有孔径负对比与前景过减混淆。不能把全部问题归为模型能力，也不能以放宽守卫解决。

独立审查发现并离线修复两项P2：缺字段KeyError绕过修正流程；save_hypotheses声明回执错误发布可用证据角色。修复后未追加付费实跑，不能将修复版测试结果倒填旧运行。精确实跑源码保存在expression_executed_sources和expression_v2/executed_sources。

## 费用、时间和停止
- 真实请求/响应：{result['requests']}/{result['responses']}；工具调用：{result['tool_calls']}。
- Token：{json.dumps(dict(tokens),ensure_ascii=False)}。
- 八次会话墙钟合计：{result['elapsed_session_seconds']:.2f}秒，不含实现、离线核验和审查。
- 本批保守费用估算：{result['estimated_batch_rmb']:.7f}元 / 20元。使用既有客户端峰值估算与汇率、安全余量，不是供应商结算账单。
- 第一关未通过，停止付费。剩余额度不是继续重试的理由。

## 后续阶段与能力边界
第二阶段只保留一个离线区域工具原型：编号局部观察、旧网络响应组件提案、最多两次增补、版本保存、真实像素测量及后续回访要求；合成测试不代表真实图像效果。尚未运行3—5例对照，没有可交付的新科学Mask或人工对照准确率。

第三阶段的拆分/拼接/系统及评级影响实验未启动。正式ABC、前景权重、M1知识、原项目和旧M2记录均未修改。

下一项应先用本轮失败回执离线缩小提交协议：将模型的增量解释与程序拥有的状态保存分开，保留无效声明及其具体错误，避免一个引用错误吞掉整例可用观察。先验收合法输入通过、非法角色保持拒绝、有限未决可保存；不再仅添加提示文字或直接扩大样本。

入口：acceptance.json、predictions_sealed.json、verification_tests.txt、input_manifest.json、environment_check.json。当前流程图在../backend_architecture_map/global-flow.png。
'''
    (out/'报告_CN.md').write_text(text,encoding='utf8')
    canvas=Image.new('RGB',(1600,1040),'#101827');draw=ImageDraw.Draw(canvas)
    font_path='C:/Windows/Fonts/msyh.ttc'
    title=portable_font(font_path,38);body=portable_font(font_path,27);small=portable_font(font_path,23)
    draw.text((50,35),'LensAgent B线｜混合Agent验收状态',font=title,fill='white')
    blocks=[('原始观测与模型隔离','4例原图核对；旧识别重放一致；建模网络禁用','#174e46'),
        ('当前：可靠表达验收未通过','v1 2/4；v2 0/4；保留科学守卫与失败记录','#71383c'),
        ('局部区域修订与主动调查','仅离线执行器原型；真实样本对照未启动','#394458'),
        ('碎片拼接与系统解释','等待前置验收与真实净收益，不开放更多自主权','#394458'),
        ('证据与专家评级校准','未启动；没有新ABC；知识检索不等于评级规则','#394458')]
    for i,(heading,detail,color) in enumerate(blocks):
        y=125+i*155;draw.rounded_rectangle((60,y,1540,y+112),radius=14,fill=color)
        draw.text((85,y+14),heading,font=body,fill='white');draw.text((85,y+60),detail,font=small,fill='#d9e1ee')
        if i<4:draw.line((800,y+115,800,y+150),fill='#8493aa',width=4)
    draw.text((60,935),f"本批47次响应｜估算{result['estimated_batch_rmb']:.2f}/20元｜已停止付费｜修复版仅离线验证",font=body,fill='#f2cd88')
    graph=lane/'outputs/backend_architecture_map/global-flow.png';graph.parent.mkdir(parents=True,exist_ok=True);canvas.save(graph)
    print(json.dumps({k:v for k,v in result.items() if k!='results'},ensure_ascii=False))


if __name__=='__main__':build(Path(__file__).resolve().parents[2])
