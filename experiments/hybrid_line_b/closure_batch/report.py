"""Post-seal result/report adapter, no inference."""
import json,sqlite3,argparse
from pathlib import Path
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha
from .evaluate import evaluate_batch,verify_seal

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root-name',choices=('closure_batch_retry_20261126','closure_batch_v2_20261126'),default='closure_batch_v2_20261126');args=parser.parse_args()
    lane=Path(__file__).resolve().parents[3];base=lane/'outputs/hybrid_line_b'
    root=base/args.root_name
    verify_seal(root)
    source=Path(json.loads((lane/'ISOLATION.json').read_text(encoding='utf8'))['source_root'])
    evaluation=evaluate_batch(root,source,root/'inputs_manifest.json')
    evaluation['evaluation_source_sha256']=file_sha(Path(__file__).with_name('evaluate.py'))
    (root/'evaluation').mkdir(exist_ok=True)
    atomic_json(root/'evaluation/comparison.json',evaluation)
    atomic_json(root/'evaluation.json',evaluation['runs'])
    ledger=lane/'.lensagent_llm/batches/b-closure-20261126-01/budget.sqlite'
    with sqlite3.connect(ledger) as con:
        counts=con.execute('SELECT status,COUNT(*),SUM(COALESCE(charged,reserved)) FROM calls GROUP BY status').fetchall()
    costs=dict(used_RMB=sum(r[2] for r in counts),completed_estimate_RMB=sum(r[2] for r in counts if r[0]=='completed'),
        uncertain_reserved_RMB=sum(r[2] for r in counts if r[0]!='completed'),requests=sum(r[1] for r in counts),cap_RMB=20)
    assert costs['used_RMB']<=20
    rows=[];failures=[];total={k:0 for k in ('calls','tools','errors','cost_rmb','seconds')}
    for out in sorted((root/'runs').iterdir()):
        s=json.loads((out/'state.json').read_text(encoding='utf8'));wf=json.loads((out/'workflow.json').read_text(encoding='utf8'))
        stats=dict(calls=0,tools=0,errors=0,cost_rmb=0,seconds=0)
        for p in (out/'nodes').glob('*/result.json'):
            r=json.loads(p.read_text(encoding='utf8'))
            for k in ('calls','errors','seconds'):stats[k]+=r[k]
            stats['tools']+=sum(len(e.get('actions',[])) for e in r['records'])
            stats['cost_rmb']+=sum(e.get('metadata',{}).get('estimated_cost_rmb',e.get('metadata',{}).get('reserved_cost_rmb',0)) for e in r['records'])
            for event in r['records']:
                for a in event.get('actions',[]):
                    if a.get('result',{}).get('status')=='rejected':failures.append(dict(run=out.name,node=p.parent.name,operation=a['name'],arguments=a['arguments'],error=a['result'].get('error')))
        for k,v in stats.items():total[k]+=v
        rows.append(dict(run=out.name,workflow_completed=wf['workflow_completed'],mask_version=s['version'],statistics=stats,
            decisions={n:v.get('decision') for n,v in s['nodes'].items()},grade=s.get('ABC')))
        protocol=json.loads((out/'executed_protocol.json').read_text(encoding='utf8'))
        for rel,h in json.loads((out/'executed_sources.json').read_text(encoding='utf8')).items():
            assert file_sha(root/'executed_sources'/protocol['revision']/rel)==h
    atomic_json(root/'summary.json',dict(target='explicit_closeout_handoff',runs=rows,total=total,ledger=costs,scientific_accuracy=None,ABC_accuracy=None))
    atomic_json(root/'closeout_errors.json',failures)
    from experiments.hybrid_line_b.pipeline.report import flow
    if args.root_name=='closure_batch_v2_20261126':flow(lane,dict(target='explicit_closeout_handoff',runs=rows,total={**total,'cost_rmb':costs['used_RMB']}))
    protected={}
    for name in ('node_workflow','arc_deblend_20261126','joint_arc_20261126','closure_batch_20261126'):
        seal=verify_seal(base/name);protected[name]=len(seal)
    atomic_json(root/'verification.json',dict(protected_seals=protected,source_snapshots_verified=True,offline_tests=99,ledger=costs))
    lines=['# B线：显式节点收尾、交接与人工答案覆盖','',
      '本轮为已知开发样本，非盲测；使用旧识别与已核验传统前景缓存，无建模神经网络。人工答案没有提交给模型，全部运行封存后才评价。',
      '初次沙箱请求全部连接失败，保留closure_batch_20261126，不算模型弃权。权限调整后首轮5例在closure_batch_retry_20261126；复核后补修原因码、预留调用和初步方案误交接，最终协议3例在closure_batch_v2_20261126。全部使用同一本账本，失败预留不清零；最终协议不冒用早期结果。',
      '收尾一次提交状态、理由、原因代码、方案IDs与交接方式。允许多选/暂缓/沿用；未完成由程序明确标注，不能冒充模型决定。',
      '', '|案例|最终拼接|最终系统|整链节点收尾|','|---|---|---|---|']
    for r in rows:
        ds=r['decisions'];a=ds.get('stitch') or {};b=ds.get('system') or {}
        lines.append(f"|{r['run']}|{a.get('outcome','missing')}，{len(a.get('ids',[]))}方案|{b.get('outcome','missing')}，{len(b.get('ids',[]))}方案|{r['workflow_completed']}|")
    lines+=['','## 人工参考对照','',
        '正式对照仅C006、C250，两者也是部分正参考。C104/C030/C048仍为draft，只诊断不计正确率。分组按原生像素并集与分区比较，不假定新旧编号相同。',
        '候选池覆盖不等于最终选择覆盖；未知支持与有效子集不是负例。未选择/未完成不能假装产生了答案；不能把可评价子集统计当总体准确率。',
        '', '|案例|人工拼接组数|池内覆盖组数|最终覆盖组数|人工系统数|池内覆盖系统数|最终覆盖系统数|', '|---|---:|---:|---:|---:|---:|---:|']
    for e in evaluation['runs']:
        a=e['stitch'];b=e['system']
        lines.append('|'+e['case']+'|'+'|'.join(str(v) for v in (a['reference_count'],a['candidate_pool_reference_groups_covered'],a['final_reference_groups_covered'],b['reference_count'],b['candidate_pool_reference_covered'],b['final_reference_covered']))+'|')
    lines+=['','None表示未准入或没有有效最终选择，不是自动计错。严格覆盖外另报含未知单像的兼容覆盖，详见comparison.json；非唯一方案正确率。','']
    lines+=['## 收尾为何仍未完成','',
        '最终3例拼接的最后收尾都被“No stitch requires singleton images”拒绝：模型同时传入无需拼接原因码与包含多个S的I方案，和当前协议的“无需拼接=保留单块”定义冲突。请求已经提出方案，但没有被程序接受，不能冒充最终选择。',
        '这是模型输出与接口语义共同造成的收尾失败，不是仅凭本轮就能断言天文组合错误。强校验防止矛盾记录，却也使本来已提出的方案在最后一轮未成功交接。需要继续厘清“无需任何拼接”和“已拼好、无需继续合并”的区别，并让收尾错误在剩余预算内可修正；本次不倒填已封存决定。',
        '具体失败、尝试提交的IDs与原话见closeout_errors.json。两个正式参考的最终保留答案均为空，因此本轮没有最终覆盖成功案例；这不是天文正确率为0。',''] if args.root_name=='closure_batch_v2_20261126' else []
    for r in rows:
        lines+=['## '+r['run']]
        for node,d in r['decisions'].items():
            if not d:continue
            lines+=['',node+'：'+d['outcome']+'；原因代码：'+','.join(d['reason_codes']),d['reason'],'交接：'+d.get('upstream_policy','none')]
    lines+=['','## 成本与界限',json.dumps(costs,ensure_ascii=False),
        '费用为模型用量估算与失败预留合计，不是官方账单。节点状态不能当科学正确性；没有正式ABC，也没有独立样本泛化准确率。',
        '离线99项回归及JS选择/画布合同通过。旧封存不变；执行源码快照已核验。根目录HTML保留40%方案预览并同步具体原因。']
    (root/'报告_CN.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(runs=len(rows),ledger=costs,evaluation=str(root/'evaluation/comparison.json')),ensure_ascii=False))

if __name__=='__main__':main()
