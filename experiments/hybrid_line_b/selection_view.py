"""Read accepted final-phase selections; never infer a choice from model prose."""
import json


def _resolve(node,state,ids):
    selected=[]
    for id in ids:
        if node=='stitch':groups=[state['relations']['images'].get(id)]
        else:groups=[state['relations']['images'].get(i) for i in state['relations']['systems'].get(id,[])]
        resolved=bool(groups) and all(g is not None for g in groups)
        selected.append(dict(id=id,groups=groups,resolved=resolved,
            label=' + '.join('['+' + '.join(g)+']' for g in groups) if resolved else '成员记录无法解析'))
    return selected


def summarize(node,state,rounds):
    rounds=[r for r in rounds if r.get('mask_version') is None or r['mask_version']==state['version']]
    names=list(dict.fromkeys(r['attempt'] for r in rounds))
    directories=[]
    if names:
        directories=[names[-1]]
        for name in reversed(names[:-1]):
            if int(name.split('_')[0])+1!=int(directories[0].split('_')[0]):break
            directories.insert(0,name)
    actions=[a for r in rounds if r['attempt'] in directories for a in r['actions']]
    choice=next((a for a in reversed(actions) if a['name']=='select' and a['result'].get('status')=='saved'),None)
    output=dict(status='not_submitted',selected=[],reason=None,mask_version=state['version'],phase_directories=directories,
        meaning='Accepted select tool only. Multiple alternatives are not a ranking or physical confirmation.')
    output['decision_drafts']=[event for event in state.get('events',[]) if event.get('operation')=='decision_draft'
        and event.get('node')==node and event.get('version')==state['version']]
    decision=state.get('nodes',{}).get(node,{}).get('decision')
    if decision and decision.get('version')==state['version']:
        outcome=decision.get('outcome')
        output.update(status={'selected':'selected','reused':'selected','deferred':'abstained','incomplete':'incomplete'}.get(outcome,'incomplete'),
            outcome=outcome,reason=decision.get('reason'),reason_codes=list(decision.get('reason_codes',[])),
            actor=decision.get('actor','llm'),source='node_decision',upstream_policy=decision.get('upstream_policy','none'),
            meaning='Current-version node decision. Registered hypotheses are not necessarily selected or physically confirmed.')
        for field in ('validation_warnings','image_dispositions','support_facts'):
            output[field]=list(decision.get(field,[]))
        if decision.get('global_comparison') is not None:
            output['global_comparison']=decision['global_comparison']
        if outcome in ('selected','reused'):
            output['selected']=_resolve(node,state,decision.get('ids',[]))
        if decision.get('actor')=='program' and 'Program-observed bounded_stop' in (decision.get('reason') or ''):
            output['operational_cause']='round_limit'
            output['operational_explanation']='达到本节点轮次上限，未收到有效收尾；不是据此认定20元费用预算已耗尽。原始原因代码保留。'
    elif choice:
        args=json.loads(choice['arguments']);output['reason']=args['reason']
        output['status']='selected' if args['ids'] else 'abstained'
        output['selected']=_resolve(node,state,args['ids'])
    output['proposed_count']=sum(a['name']==node and a['result'].get('status')!='rejected' for a in actions)
    if node=='stitch':
        from .stitch_policy import group_display
        output.update(group_display(output['selected']))
    return output
