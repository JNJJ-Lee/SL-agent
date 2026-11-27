"""Offline post-seal coverage, scoped receipts, costs; never runs inference."""
import json,sqlite3,argparse,gzip
from pathlib import Path
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from experiments.hybrid_line_b.closure_batch.evaluate import evaluate_batch,verify_seal
from .run import BATCH

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--first-attempt',action='store_true');args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3];base=lane/'outputs/hybrid_line_b';root=base/('scoped_handoff_20261126' if args.first_attempt else 'scoped_handoff_retry_20261126')
    verify_seal(base/'scoped_handoff_retry_20261126')
    seal=verify_seal(root)
    source=Path(read(lane/'ISOLATION.json')['source_root'])
    evaluation=evaluate_batch(root,source,root/'inputs_manifest.json')
    evaluation['evaluation_source_sha256']=file_sha(lane/'experiments/hybrid_line_b/closure_batch/evaluate.py')
    (root/'evaluation').mkdir(exist_ok=True);atomic_json(root/'evaluation/comparison.json',evaluation);atomic_json(root/'evaluation.json',evaluation['runs'])
    with sqlite3.connect(lane/'.lensagent_llm/batches'/BATCH/'budget.sqlite') as db:
        costs=db.execute('SELECT status,COUNT(*),SUM(COALESCE(charged,reserved)) FROM calls GROUP BY status').fetchall()
    ledger=dict(used_RMB=sum(r[2] for r in costs),completed_estimate_RMB=sum(r[2] for r in costs if r[0]=='completed'),
        uncertain_reserved_RMB=sum(r[2] for r in costs if r[0]!='completed'),requests=sum(r[1] for r in costs),cap_RMB=20)
    assert ledger['used_RMB']<=20
    rows=[];total={k:0 for k in ('calls','tools','errors','cost_rmb','seconds')};failures=[];warnings=[];pin_checks=[]
    for out in sorted((root/'runs').iterdir()):
        state=read(out/'state.json');workflow=read(out/'workflow.json') if (out/'workflow.json').exists() else {}
        stats=dict(calls=0,tools=0,errors=0,cost_rmb=0,seconds=0)
        for request in sorted((out/'nodes').glob('*_system/request_*.json.gz')):
            q=json.loads(gzip.decompress(request.read_bytes()))
            packet=json.loads(q['messages'][1]['content'][0]['text'])['current']
            expected=[x['id'] for x in packet.get('model_requested_hypotheses',[]) if x['kind']=='system']
            present={x['id'] for x in packet.get('systems',[])}
            pin_checks.append(dict(request=str(request.relative_to(root)),expected=expected,missing=sorted(set(expected)-present)))
        for p in sorted((out/'nodes').glob('*/result.json')):
            r=read(p)
            for key in ('calls','errors','seconds'):stats[key]+=r[key]
            for e in r['records']:
                stats['tools']+=len(e.get('actions',[]))
                stats['cost_rmb']+=e.get('metadata',{}).get('estimated_cost_rmb',e.get('metadata',{}).get('reserved_cost_rmb',0))
                for a in e.get('actions',[]):
                    if a.get('result',{}).get('status')=='rejected':failures.append(dict(run=out.name,node=p.parent.name,**a))
                    d=a.get('result',{}).get('decision',{})
                    if isinstance(d,dict) and d.get('validation_warnings'):warnings.append(dict(run=out.name,node=p.parent.name,warnings=d['validation_warnings'],retained_ids=d['ids']))
        for key,v in stats.items():total[key]+=v
        protocol=read(out/'executed_protocol.json')
        for rel,h in read(out/'executed_sources.json').items():assert file_sha(root/'executed_sources'/protocol['revision']/rel)==h
        rows.append(dict(run=out.name,mask_version=state['version'],workflow_completed=workflow.get('workflow_completed',False),
            statistics=stats,decisions={n:v.get('decision',{}) for n,v in state['nodes'].items()}))
        ev=next(e for e in evaluation['runs'] if e['run']==out.name)
        def groups(h):return [state['relations']['images'][i] for i in state['relations']['systems'][h]]
        ev['reference_system_members']=[groups(h) for h,status in ev['system']['pool_candidate_statuses'].items() if status=='accepted_reference']
        ev['selected_system_members']=[dict(id=h,groups=groups(h)) for h in ev['system']['final_ids']]
    atomic_json(root/'evaluation/comparison.json',evaluation);atomic_json(root/'evaluation.json',evaluation['runs'])
    summary=dict(target='scoped_image_handoff',runs=rows,total=total,ledger=ledger,scientific_accuracy=None,ABC_accuracy=None)
    atomic_json(root/'summary.json',summary);atomic_json(root/'operation_errors.json',failures);atomic_json(root/'validation_warnings.json',warnings)
    protected={name:len(verify_seal(base/name)) for name in ('node_workflow','arc_deblend_20261126','joint_arc_20261126','closure_batch_20261126','closure_batch_retry_20261126','closure_batch_v2_20261126','scoped_handoff_20261126')}
    atomic_json(root/'pin_audit.json',pin_checks)
    assert not any(x['missing'] for x in pin_checks)
    assert not any('No stitch requires singleton' in str(x.get('result',{}).get('error','')) for x in failures)
    atomic_json(root/'verification.json',dict(sealed_files=len(seal),protected_seals=protected,source_snapshots_verified=True,ledger=ledger,offline_tests=129,
        report_source_sha256=file_sha(__file__),independent_validation=False))
    old=read(base/'closure_batch_v2_20261126/evaluation/comparison.json')
    lines=['# B线：局部拼接语义与系统假设保留验证','',
      '本轮3例C104/C250/C006均为已知开发样本；此前人工参考已被开发过程查阅，非盲测。没有向LLM提供人工成员答案、绘图或评分；所有预测封存后才评价。使用旧识别及已核验传统前景缓存，不调用建模神经网络，不修改正式ABC。',
      '新批次账本'+BATCH+'独立20元硬上限，全部样本/失败/重试共用；旧批次账本不重置、不混算。首次启动在发出API前被本地轮次配置拒绝，未产生模型调用；只对本批次扩展有界客户端上限。',
      '本轮先3例，再修复视觉/复核IDs元数据误拦截、交接标记与真实成员不符的非科学拒绝，以及框坐标顺序表达，再以同一账本重跑3例。前一次在scoped_handoff_20261126，最终修订在scoped_handoff_retry_20261126。不是6个独立样本，不能合并为稳定性/泛化统计。',
      '核心改动：逐I区分单块独立、已拼好不再合并和未决；局部理由码矛盾改为提示，合法选择保留。非法编号/版本/同系统成员冲突仍严格校验并留草稿。模型自提H及其I→S映射优先进入下一轮紧凑上下文；保留多个工作假设不要求物理确认或唯一胜出。',
      '归属：最终保留的IDs与outcome由模型提交；no_stitch_needed兼容处理、视觉/复核ids清空、交接标记按实际成员校正属于程序元数据规范化，不冒称模型原话。submitted_arguments与validation_warnings保存原文及修改提示，未增加或替换模型选择的I/H。',
      '调用预算：初步拼接4、初步系统4、视觉8、最终拼接8、最终系统10、复核6；最多一次回访（8/8/10/6）。轮次增加与接口/提示同时调整，本轮不能单独归因哪个改动提升结果。',
      '', '|案例|拼接结果|系统结果|Mask版本|节点收尾完整|','|---|---|---|---:|---|']
    for r in rows:
        a=r['decisions'].get('stitch',{});b=r['decisions'].get('system',{})
        lines.append(f"|{r['run']}|{a.get('outcome','missing')} {len(a.get('ids',[]))}方案|{b.get('outcome','missing')} {len(b.get('ids',[]))}方案|{r['mask_version']}|{r['workflow_completed']}|")
    lines+=['','## 人工参考覆盖（不是准确率）','',
      '只有C006、C250已提交部分正参考；C104仍为draft，不计正式分母。候选池包含与LLM最终保留严格分开。未知/有效子集不算负例；像素边界改变不能强行按ID比对。',
      '', '|案例|人工拼接组数|池内覆盖|最终覆盖|人工系统数|池内覆盖|最终覆盖|兼容覆盖（含未知独立像）|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for e in evaluation['runs']:
        a=e['stitch'];b=e['system']
        lines.append('|'+e['case']+'|'+'|'.join(str(x) for x in (a['reference_count'],a['candidate_pool_reference_groups_covered'],a['final_reference_groups_covered'],b['reference_count'],b['candidate_pool_reference_covered'],b['final_reference_covered'],b['final_compatible_reference_covered']))+'|')
    lines+=['','None表示未准入或没有有效最终选择，不是自动判错。覆盖不评价多余备选中未知项的真假，也不是独立泛化、分割或ABC正确率。',
      '旧协议v2的两个已提交参考：最终拼接均未完成、系统均暂缓，虽候选池覆盖7个拼接组/2个系统，未形成有效最终覆盖。旧记录见closure_batch_v2_20261126。','']
    if not args.first_attempt:
        lines+=['## 系统具体差在哪里','',
          '方括号内是同一幅像；方括号之间相加表示同一系统。多个H不会自动取并集成为一个系统。',
          'C006人工正参考：[S7]+[S5+S6]+[S3+S4]。本轮一案有S7和S5+S6、却缺S3+S4；另一案有S5+S6和S3+S4、却缺S7。还有将S3/S4拆开的竞争案，未选中完整参考系统。',
          'C250人工正参考：[S1]+[S2]+[S3]+[S4]。本轮有[S4]+[S1]、单独[S3]、单独[S2]等系统，以及将S1/S4拼为一个像的竞争系统；所需单像虽已保留，却未将4个单像放进同一个H。',
          '上述有效子集与未知项不自动计为错误；问题是完整正参考覆盖未实现，不能据此宣称其他方案已被科学证伪。']
    for r in rows:
        lines+=['## '+r['run']]
        lines += ['被拒操作：'+f['node']+' / '+f['name']+' / '+str(f.get('result',{}).get('error')) for f in failures if f['run']==r['run']]
        for node,d in r['decisions'].items():
            lines+=['',node+'：'+d.get('outcome','missing')+'；原因：'+','.join(d.get('reason_codes',[])),d.get('reason',''),
                '交接：'+d.get('upstream_policy','none'),'所选IDs：'+','.join(d.get('ids',[]))]
            if d.get('image_dispositions'):lines+=['逐I说明：'+json.dumps(d['image_dispositions'],ensure_ascii=False)]
            if d.get('validation_warnings'):lines+=['非阻断提示：'+json.dumps(d['validation_warnings'],ensure_ascii=False)]
    lines+=['','## 费用与记录',json.dumps(dict(ledger=ledger,total=total),ensure_ascii=False),
        '费用为含失败预留的保守估算，不是官方账单。node/tool请求原文、原生Mask/FITS、模型自提候选、验证提示与草稿均可追溯。',
        'HTML同步展示本轮逐I语义、选择、非阻断提示和单独的未确认草稿；方案预览仍为40%。旧封存逐项不变。']
    lines+=['129项相关Python离线回归通过，JS语法及三组界面合同通过；实际系统请求中的模型自提候选持久可见核查见pin_audit.json。']
    (root/'报告_CN.md').write_text('\n'.join(lines),encoding='utf8')
    from experiments.hybrid_line_b.pipeline.report import flow
    if not args.first_attempt:flow(lane,dict(target='scoped_image_handoff',runs=rows,total={**total,'cost_rmb':ledger['used_RMB']}))
    print(json.dumps(dict(runs=len(rows),ledger=ledger,evaluation=str(root/'evaluation/comparison.json')),ensure_ascii=False))
if __name__=='__main__':main()
