"""Transparent B-line shadow grade; never writes or changes official ABC."""
from copy import deepcopy

GRADES={'A','B','C','X'}


def display_payload(shadow):
    shadow=shadow or {}
    official=shadow.get('official_grade') or {'status':'not_loaded'}
    ours=shadow.get('shadow_grade') or 'not_graded'
    official_grade=official.get('grade') if official.get('status')=='loaded' else None
    comparison='unknown'
    if official_grade and ours in GRADES:comparison='agree' if official_grade==ours else 'disagree'
    return dict(official_grade=official,shadow_grade=ours,comparison=comparison,
        meaning='正式/专家等级只读；B线评级为独立shadow结果，不能互相覆盖。')


def _official(grading):
    if not isinstance(grading,dict):return {'status':'not_loaded'}
    for key in ('official_grade','reference_grade','catalogue_grade'):
        value=grading.get(key)
        if isinstance(value,str) and value in GRADES:
            return {'status':'loaded','grade':value,'source':f'grading_input.{key}'}
    return {'status':'not_loaded','reason':'没有明确的专家/目录等级字段；ABC或覆盖率不作为正式等级。'}


def grade_run(state,grading,colour,rule_results=None):
    state=state or {};grading=grading or {};colour=colour or {'status':'unavailable'}
    decision=state.get('nodes',{}).get('system',{}).get('decision') or {}
    selected=list(grading.get('preferred_systems') or decision.get('ids') or [])
    outcome=decision.get('outcome')
    unknown=list(decision.get('uncertainties') or [])
    missing=[]
    if colour.get('status') in ('unavailable','unknown'):
        missing.append('colour_unavailable')
    if not selected or outcome not in ('selected','reused'):
        return dict(schema='b_shadow_grade_v1',shadow_grade='insufficient',grade_status='not_ready',
            reason_code='no_completed_system_selection',reason='没有当前版本完成的系统假设可评价。',
            selected_systems=selected,official_grade=_official(grading),colour=deepcopy(colour),
            missing_evidence=missing+['completed_system_hypothesis'],remaining_unknown=unknown)
    rows=rule_results or []
    if (not rows or {r.get('system_id') for r in rows}!=set(selected)
            or any(r.get('mask_version')!=state.get('version') for r in rows)
            or decision.get('version',state.get('version'))!=state.get('version')):
        return dict(schema='b_shadow_grade_rule_v1',shadow_grade='insufficient',grade_status='not_ready',
            reason_code='measured_rule_results_missing',reason='未完成当前H真实像素测量与既有评级器判断，不能凭候选数量、颜色缺失或布尔标记猜等级。',
            selected_systems=selected,official_grade=_official(grading),colour=deepcopy(colour),
            per_hypothesis=[],missing_evidence=missing+['measured_rule_results'],remaining_unknown=unknown)
    grades={r['grade'] for r in rows}
    grade=next(iter(grades)) if len(grades)==1 else 'mixed'
    if grade=='X':grade='insufficient'  # Rejecting the retained H is not an exhaustive non-lens search.
    return dict(schema='b_shadow_grade_rule_v1',shadow_grade=grade,grade_status='rule_shadow_uncalibrated',
        reason_code='existing_rule_results' if len(grades)==1 else 'hypothesis_grades_differ',
        reason='按每个H的精确像素调用现有ExpertWorkflow。'+('所选H均未获透镜支持，但未穷尽其他系统，不能据此排除整个样本。' if grades=={'X'} else ('各保留H等级一致；未要求唯一方案。' if len(grades)==1 else '各保留H评级不同，未取最高级或平均值；先看逐H理由。')),
        selected_systems=selected,official_grade=_official(grading),colour=deepcopy(colour),
        per_hypothesis=rows,missing_evidence=missing,remaining_unknown=unknown,
        aggregation='agreement_across_retained_H_not_max_or_vote',
        supersedes='v1/v3 count-based placeholder grades are invalid scientific results')
