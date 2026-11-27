"""Closed diagnostic node contracts; references never establish scientific truth."""
from copy import deepcopy
import re

from .numeric_scene_contract import assert_blind
from .ordinary_case_graph import build_case_graph, resolve_graph_reference


NODE_CONTRACTS={
    'propose':dict(required_fields=['proposals','basis','reason'],
        duty='Append member/source-partition proposals; cite exact member-bound basis for every new ID.'),
    'evaluate':dict(required_fields=['judgements','alternative_checks','next_action','reason'],
        next_actions=['query','propose','synthesize'],
        duty='Consider every registered hypothesis; bind judgments to compiled applications; alternatives stay unresolved without tests.'),
    'query':dict(required_fields=['requests','reason'],
        duty='Request cached_colour only; specify question, hypothesis, target members, rule and proposition.'),
    'update':dict(required_fields=['updates','revisions','next_action','reason'],next_actions=['evaluate','propose'],
        duty='Cite query answers; retain unknowns; revision uses a new proposal ID and supersedes link, with refs/reason.'),
    'synthesize':dict(required_fields=['preferred_hypotheses','summary','support_refs','opposition_refs','unknowns','stop_reason','ABC_status'],
        duty='Summarize diagnostic record; exact program-condition references only; ABC_status must be not_executed.')}


def _keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError('Unexpected node fields')


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 6000:
        raise ValueError('Nonempty bounded text required')


def _list(value, maximum=128):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError('Bounded list required')


def _hyp(graph, hid):
    if not isinstance(hid, str) or 'H:'+hid not in graph['nodes']:
        raise ValueError('Unregistered hypothesis')
    return graph['nodes']['H:'+hid]


def _scope(graph, hid, members):
    _list(members)
    if not members or any(not isinstance(x, str) for x in members):
        raise ValueError('Nonempty member scope required')
    if len(set(members)) != len(members) or not set(members) <= set(_hyp(graph, hid)['members']):
        raise ValueError('Cross-hypothesis member scope')


def _refs(values, graph, members, replies, hid=None):
    _list(values)
    if not values: raise ValueError('At least one exact reference required')
    for ref in values:
        if not isinstance(ref, str): raise ValueError('Reference must be text')
        parts = ref.split('.')
        if parts[0] == 'Q':
            if len(parts) < 4 or parts[1] not in replies or parts[2] != 'answer':
                raise ValueError('Unbound query reference')
            reply = replies[parts[1]]
            if reply['request']['arguments']['measurement_id'] not in members:
                raise ValueError('Query reference outside member scope')
            value = reply
            try:
                for key in parts[2:]:
                    value = value[int(key)] if isinstance(value, list) else value[key]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError('Missing query reference') from exc
            if isinstance(value, (dict, list)): raise ValueError('Scalar query reference required')
        else:
            resolve_graph_reference(graph, ref)
            if len(parts)>2 and parts[1]=='measurements' and parts[2] not in members:
                raise ValueError('Reference outside member scope')
            if len(parts)>2 and parts[1]=='registered_hypotheses' and hid is not None and parts[2]!=hid:
                raise ValueError('Reference to another hypothesis')


def validate_query(request, graph, foundation):
    _keys(request, 'id tool arguments question hypothesis_id target_members rule_id target_proposition')
    if not isinstance(request['id'], str) or not re.fullmatch(r'Q[A-Za-z0-9_]+', request['id']):
        raise ValueError('Invalid query ID')
    _text(request['question'])
    if request['tool'] != 'cached_colour': raise ValueError('Tool unavailable in this phase')
    _keys(request['arguments'], 'measurement_id')
    _scope(graph, request['hypothesis_id'], request['target_members'])
    if request['target_members'] != [request['arguments']['measurement_id']]:
        raise ValueError('Query arguments and target scope differ')
    if request['rule_id'] not in ('SCI-COLOUR-READY', 'SCI-COLOUR-SOURCE'):
        raise ValueError('Cache tool cannot address this rule')
    if request['target_proposition'] not in foundation['rules'][request['rule_id']]['allowed_propositions']:
        raise ValueError('Unregistered query proposition')
    assert_blind(request)
    return deepcopy(request)


def validate_node_output(stage, output, graph, foundation, replies):
    """Validate scope/condition consistency, not semantic correctness of free text."""
    assert_blind(output)
    if stage == 'propose':
        _keys(output, 'proposals basis reason'); _text(output['reason']); _list(output['proposals'], 6)
        existing = {p['id'] for p in graph['proposals']}
        if any(p.get('id') in existing for p in output['proposals'] if isinstance(p,dict)):
            raise ValueError('Proposal registry is append-only')
        # Reuse the established proposal contract, with the public scene as input.
        build_case_graph(graph['scene'], graph['scene_id'], foundation,
                         proposals=graph['proposals']+output['proposals'])
        _list(output['basis'],6)
        new={p['id']:p for p in output['proposals']};seen=set()
        for basis in output['basis']:
            _keys(basis,'hypothesis_id refs reason');_text(basis['reason'])
            hid=basis['hypothesis_id']
            if hid not in new or hid in seen: raise ValueError('Unbound/repeated proposal basis')
            _refs(basis['refs'],graph,new[hid]['members'],replies)
            seen.add(hid)
        if seen!=set(new): raise ValueError('Every new proposal requires bound basis')
    elif stage == 'evaluate':
        _keys(output, 'judgements alternative_checks next_action reason')
        _list(output['judgements']); _list(output['alternative_checks'])
        covered, competitors = set(), set()
        for j in output['judgements']:
            _keys(j, 'hypothesis_id application_id scope_members stance refs reason limitations')
            hid = j['hypothesis_id']; _scope(graph,hid,j['scope_members'])
            _text(j['reason']); _list(j['limitations'])
            for value in j['limitations']: _text(value)
            app = graph['nodes'].get(j['application_id'], {})
            if app.get('kind') != 'RuleApplication': raise ValueError('Unbound rule application')
            scope = app['application']['scope_members']
            target = app['target']
            if not set(j['scope_members']) <= set(scope): raise ValueError('Rule scope mismatch')
            if target.startswith(('H:', 'SRC:', 'ALT:')) and target.split(':')[1] != hid:
                raise ValueError('Application belongs to another hypothesis')
            if j['stance'] not in ('supports','opposes','unknown'): raise ValueError('Invalid stance')
            if j['stance'] != 'unknown':
                if j['stance'] != app['application']['stance']:
                    raise ValueError('Model cannot override program condition or unknown')
                expected = {r for p in app['application']['premises'].values()
                            if p['status']=='established' for r in p['refs']}
                if set(j['refs']) != expected: raise ValueError('Definitive stance needs exact condition operands')
            _refs(j['refs'], graph, j['scope_members'], replies, hid)
            covered.add(hid)
        for a in output['alternative_checks']:
            _keys(a, 'hypothesis_id alternative_id state refs reason')
            hid=a['hypothesis_id']; hyp=_hyp(graph,hid); _text(a['reason'])
            alt=graph['nodes'].get(a['alternative_id'], {})
            if alt.get('kind')!='AlternativeExplanation' or not a['alternative_id'].startswith('ALT:'+hid+':'):
                raise ValueError('Unbound alternative')
            # No compiled distinguishing test in this unit can exclude an alternative.
            if a['state'] not in ('not_tested','unresolved'):
                raise ValueError('Unsupported alternative exclusion/applicability claim')
            _refs(a['refs'],graph,hyp['members'],replies,hid); competitors.add(hid)
        active={p['id'] for p in graph['proposals']}
        if covered!=active or competitors!=active: raise ValueError('Every registered hypothesis needs consideration')
        if output['next_action'] not in ('query','propose','synthesize'): raise ValueError('Invalid evaluate transition')
        _text(output['reason'])
    elif stage == 'query':
        _keys(output, 'requests reason'); _text(output['reason']); _list(output['requests'],2)
        if not output['requests']: raise ValueError('Empty query round')
        ids=[]
        for request in output['requests']:
            validate_query(request,graph,foundation); ids.append(request['id'])
        if len(set(ids))!=len(ids) or set(ids)&set(replies): raise ValueError('Repeated query ID')
    elif stage == 'update':
        _keys(output, 'updates revisions next_action reason'); _text(output['reason'])
        _list(output['updates']); _list(output['revisions'],6)
        if not output['updates']: raise ValueError('Query review required')
        reviewed=set()
        for update in output['updates']:
            _keys(update,'hypothesis_id query_ids change_kind refs reason')
            hid=update['hypothesis_id']; hyp=_hyp(graph,hid); _text(update['reason'])
            _list(update['query_ids'],2)
            if not update['query_ids'] or not set(update['query_ids'])<=set(replies):
                raise ValueError('Unknown query result')
            for qid in update['query_ids']:
                if replies[qid]['request']['arguments']['measurement_id'] not in hyp['members']:
                    raise ValueError('Query cannot update unrelated hypothesis')
            if update['change_kind'] not in ('information_confirmed','interpretation_reconsidered'):
                raise ValueError('Cache retrieval is not new measurement')
            _refs(update['refs'],graph,hyp['members'],replies,hid)
            cited={r.split('.')[1] for r in update['refs'] if r.startswith('Q.')}
            if cited!=set(update['query_ids']):
                raise ValueError('Every declared query needs its own answer reference')
            reviewed.update(update['query_ids'])
        if set(replies)-reviewed: raise ValueError('All query results must be reviewed')
        new=[]; existing={p['id'] for p in graph['proposals']}
        for revision in output['revisions']:
            _keys(revision,'proposal supersedes refs reason'); _hyp(graph,revision['supersedes'])
            _text(revision['reason'])
            _refs(revision['refs'],graph,revision['proposal']['members'],replies)
            if revision['proposal'].get('id') in existing: raise ValueError('Revision requires new ID')
            new.append(revision['proposal'])
        build_case_graph(graph['scene'],graph['scene_id'],foundation,proposals=graph['proposals']+new)
        if output['next_action'] not in ('evaluate','propose'): raise ValueError('Updates must be evaluated before conclusion')
    elif stage == 'synthesize':
        _keys(output,'preferred_hypotheses summary support_refs opposition_refs unknowns stop_reason ABC_status')
        _text(output['summary']); _list(output['preferred_hypotheses'],6); _list(output['unknowns'])
        for hid in output['preferred_hypotheses']: _hyp(graph,hid)
        for value in output['unknowns']: _text(value)
        summary_scope=(sorted({mid for hid in output['preferred_hypotheses'] for mid in _hyp(graph,hid)['members']})
                       if output['preferred_hypotheses'] else list(graph['scene']['measurements']))
        for field in ('support_refs','opposition_refs'):
            if output[field]: _refs(output[field],graph,summary_scope,replies)
            else: _list(output[field])
            stance='supports' if field=='support_refs' else 'opposes'
            permitted={r for node in graph['nodes'].values() if node['kind']=='RuleApplication'
                       and node['application']['stance']==stance
                       for premise in node['application']['premises'].values()
                       if premise['status']=='established' for r in premise['refs']}
            if not set(output[field])<=permitted:
                raise ValueError('Summary evidence must retain compiled program stance')
        if output['stop_reason'] not in ('no_useful_available_query','tools_cannot_resolve','budget_limited','sufficient_diagnostic_record'):
            raise ValueError('Explicit stop reason required')
        if output['ABC_status']!='not_executed': raise ValueError('ABC disabled in this phase')
    else: raise ValueError('Unknown node stage')
    return deepcopy(output)
