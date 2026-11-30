"""Presentation only: recommendations mean complete current experiment, not correct science."""
RECOMMENDED={'C104':'C104_r1','C030':'C030_r4','C048':'C048_r1','C250':'C250_r4','C006':'C006_r3'}
CLOSURE_ROOT='closure_batch_20261126'
SCOPED_ROOT='scoped_handoff_20261126'
ACTIVE_ROOTS=('attachment_active_20261127','attachment_active_retry_20261127','attachment_active_v3_20261127','live_closure_v2_20261128','live_closure_retry_20261128','live_closure_fix_20261128')
SCOPED_ROOTS=(SCOPED_ROOT,'scoped_handoff_retry_20261126')
SCOPED_RECOMMENDED={case:case+'_r1' for case in ('C104','C250','C006')}
CLOSURE_ROOTS=(CLOSURE_ROOT,'closure_batch_retry_20261126','closure_batch_v2_20261126',*SCOPED_ROOTS,*ACTIVE_ROOTS)
CLOSURE_RECOMMENDED={case:case+'_r1' for case in RECOMMENDED}
RESULTS={
 'C104':('把一大块分成了两小块，两块都留下了。','还没有把整个亮斑和弧分干净；模型还把两块的编号说反了。'),
 'C030':('这次能借旁边的弧段估计形状，不会一开始就没像素可用。','最后没改圈选，也没有人工像素答案来判断是否该改。'),
 'C048':('能借别的弧段调查，也把后面的步骤走完了。','参照离待查位置不够合适，推测不可靠；最后没改圈选。'),
 'C250':('小块不好判断时，程序仍能继续往下调查。','亮斑、星系光晕和噪声还分不清；最后没改圈选。'),
 'C006':('能借其他弧段调查，不再把小块里的像素排光。','最后没改圈选，留下的系统备选太多，还不会有效选优。')}


def annotate(runs):
    preferred={row['case']:dataset for dataset in CLOSURE_ROOTS for row in runs if row['dataset']==dataset
        and ((row['case']+'_r1') if dataset in ACTIVE_ROOTS else (SCOPED_RECOMMENDED if dataset in SCOPED_ROOTS else CLOSURE_RECOMMENDED).get(row['case']))==row['name']}
    closure_cases=set(preferred)
    for row in runs:
        if row.get('target')=='manual_fits_batch':
            row['recommended']=row.get('workflow_completed',False)
            row['reading_guide']=dict(result=(row.get('original_name','')+' · 本次导入FITS的实际运行结果。') if not row.get('outcome') else row['case_note'],
                problem='评级为当前未校准规则输出；查看各H证据与未决项。',
                foreground='本批从选定原始FITS重新计算前景，候选过程见前景节点。' if not row.get('outcome') else '尚无完整前景节点记录，不能据此判断拟合情况。',
                run_number='每个文件单独保存结果。',recommendation='按本批实际完成情况查看，不沿用历史案例结论。')
            continue
        closure=row['dataset'] in CLOSURE_ROOTS
        row['recommended']=(closure and preferred.get(row['case'])==row['dataset'] and ((row['case']+'_r1') if row['dataset'] in ACTIVE_ROOTS else CLOSURE_RECOMMENDED.get(row['case']))==row['name']) or (row['case'] not in closure_cases and row['dataset']=='joint_arc_20261126' and RECOMMENDED.get(row['case'])==row['name'])
        result,problem=RESULTS.get(row['case'],('这是以前的调试记录。','不是本轮推荐结果。'))
        if closure:
            labels={'selected':'明确选择','reused':'明确沿用','deferred':'主动暂缓','incomplete':'未完成'}
            details=[]
            for node,title in [('stitch','拼接'),('system','系统')]:
                stage=next((s for s in row.get('stages',[]) if s['id']==node),{})
                decision=stage.get('selection_summary',{})
                status=labels.get(decision.get('outcome'),{'selected':'已提交选择','abstained':'已提交空选择','not_submitted':'未提交最终选择','incomplete':'未完成'}.get(decision.get('status'),'未记录决定'))
                details.append(title+'：'+status+'，'+str(len(decision.get('selected',[])))+'个已选方案；节点'+('已结束' if stage.get('status')=='completed' else '未完成'))
            result='；'.join(details)+'。'
            if row['dataset'] in ACTIVE_ROOTS:
                prefix='本轮主动分区全链：' if preferred.get(row['case'])==row['dataset'] else '本轮中断协议（已保留）：'
                if row['dataset'].startswith('live_closure_'):prefix='新多波段冷启动整链：'
            elif row['dataset'] in SCOPED_ROOTS:
                prefix='本批逐像收尾：' if preferred.get(row['case'])==row['dataset'] else '前一次逐像收尾记录：'
            elif row['dataset']=='closure_batch_v2_20261126':
                prefix='前一版协议验收：' if preferred.get(row['case']) in SCOPED_ROOTS else '最终协议验收：'
            else:prefix='前一版协议开发记录：'
            result=prefix+result
            problem='已有封存后参考评估，可展开人工参考核对；不等于独立准确率。' if row.get('reference',{}).get('evaluation') else '本次尚无参考评估记录，不能据节点收尾判断科学正确。'
        foreground=next((s.get('foreground_story',{}) for s in row.get('stages',[]) if s['id']=='foreground'),{})
        row['reading_guide']=dict(result=result,problem=problem,
            foreground='本轮复用旧缓存与同输入的冻结前景核验证据；核验不是本批新拟合。' if foreground.get('is_reused_audit') else '原实验用旧缓存；现在另附按冻结配置重新计算的前景核验，不能当成旧历史。' if foreground.get('is_replay') else '本轮实际执行了前景拟合，下面有采集到的候选图；计算完成不等于质量已合格。' if foreground.get('mode')=='captured' else '本轮没有重新做前景拟合，用的是以前保存的最终结果。',
            run_number='r是第几次重跑，不是前景拟合步骤，也不是评级。',
            recommendation=('优先查看本批显式选择与中断记录；不代表识别正确。' if closure else '推荐看这一次，因为本轮流程记录完整；不代表识别正确。') if row['recommended'] else '历史调试；解释、参数和版本可能不同，不能当成同条件重复实验。')


def foreground_story(capture):
    if capture is None:
        return dict(mode='cached_final_only',attempt_count=None,steps=[],scientific_acceptance=None,
            explanation='这张图是以前保存的最后结果，不是本轮一次拟合成功的证明。中间试了几次、怎样调整，这批缓存没有保存，不能补画成真实历史。',
            next_recording='以后实际执行新前景拟合时，使用采集入口保存初次拟合、重试、候选比较和最终选择；没有采到的优化器内部小步仍标为未记录。')
    steps=[dict(id=r['candidate_id'],stage=r.get('stage','unknown'),method=r.get('method','未记录'),
        numerical_success=r.get('success'),center=r.get('model_center_xy'),
        reason=r.get('exclusion_reason'),array_role=r.get('array_role')) for r in capture.get('candidates',[])]
    return dict(mode='captured',attempt_count=None,recorded_candidates=len(steps),steps=steps,
        scientific_acceptance=None,final_method=capture.get('metadata',{}).get('final_model_method'),
        final_numerical_success=capture.get('metadata',{}).get('final_model_success'),
        explanation='下面是实际采集的拟合候选。它们可能是不同方案的比较，不一定是同一方案越改越好；候选条数不是独立拟合次数。计算完成也不等于扣光已合格。',
        next_recording='优化器内部每一小步未记录；最终合格性仍需独立质量检查。')
