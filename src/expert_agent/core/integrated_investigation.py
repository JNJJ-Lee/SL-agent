"""One bounded scientific investigation using scoped v2 rules and real tools.

The same state machine accepts scripted fixtures or the existing live client.
Neither contract validation nor a diagnostic preference certifies science/ABC.
"""
from copy import deepcopy
from itertools import combinations
import json
import math

from .numeric_scene_contract import assert_blind
from .ordinary_case_selection import digest
from .scoped_scientific_rules import build_rule_packet, rule_book, validate_claim, merge_claims
from .llm_client import DeepSeekClient, LLMServiceError
from .investigation_protocol import response_schema,shape_errors


PROMPT='''你是自动复现专家透镜视觉检验的数值证据调查者。本阶段不输出ABC、不校准阈值。
只读所给匿名数值和项目规则；不看图、FITS或完整像素数组，不查外网，不改事实/前景/mask。
你自主提出值得比较的组合、像分组、源分区和构型类型，不能把处理区/采样数当物理像数。
同像碎片、同源不同像、不同源同一系统是不同命题，可以保留竞争方案，不能预设全部同色或同一条弧。
颜色适用性不成立则不以颜色支持/反对同源；可靠颜色冲突本身也不证明偶然投影。
局部Hessian宽度/轴不是整体源轴比或弧形态，采样包围角不是连续覆盖。光中心不是已知质量中心。
不按紧凑/高信噪/等半径统一排序透镜可信度；只在具体构型及证据局限内比较，偏好不是等级。
未作实际区别检验不得排除竞争者。同曝光衍生量和重复查询不计独立票；缺物理拟合不否决视觉候选。
propose阶段自主生成scenarios；不要复制程序增加的统计字段。每个分组必须引用每个成员的实际数值路径。
assess阶段审查全部当前方案及每个无序方案对。claims按精确命题、量、成员、源组和事实ID绑定。
事实数值由程序呈现；文本只写必要解释，引用不能代替科学理由。新或改变的claim使用新ID，旧反证不能消失。
查询须针对可改变比较的具体疑问和成员；现有事实已提供的信息不要重复请求。路径/局部正值不认证真实弧或同源。
每次有真实回复，必须在updates逐条引用实际标量并解释改变了什么、仍缺什么。
必要时提出新方案：next_action=reconsider且无查询；登记后下一次再评。查询用query；无有用工具或预算到限可结束保留未知。
调用预算只剩一次时必须完成当前诊断并保留未知，不再查询或另提新方案。每次assess最多6条关键claim，不重复逐个采样点抄写事实。
严格按output_contract返回单个JSON。每层required_fields必须齐全，理由不能只写在顶层代替各方案理由。
所有理由中文简洁（每条尽量80字内），初始建议1到2套有实际区别的方案，不为凑数量多提。不要返回代码、链接或假造测量。ABC_status若出现必须not_executed。'''

PROPOSAL_CONTRACT=dict(
    required_fields=['scenarios'],
    optional_fields=['reason','ABC_status'],ABC_status='If present, must be not_executed; never output a grade.',
    scenario_required_fields=['id','members','configuration_types','image_groupings','source_partitions','reason'],
    image_grouping_required_fields=['id','groups','reason','refs'],
    image_group_required_fields=['id','members'],
    source_partition_required_fields=['id','image_grouping_id','groups','reason'],
    source_group_required_fields=['id','image_ids'],
    abstention='An empty scenarios list is allowed only with an additional nonempty reason. It is diagnostic abstention, never a C/non-lens grade.',
    scenario='id,members,configuration_types,image_groupings,source_partitions,reason; at most3 initial scenarios.',
    configuration_types='nonempty subset: arc,ring,fold_cusp,compact_multiple,mixed,multi_source; or undetermined alone. A proposed type is not confirmed identity.',
    image_groupings='list of {id,groups:[{id,members}],reason,refs}; each alternative partitions selected measurement IDs exactly; refs like SCENE.measurements.M001.relative_xy.0, covering every member.',
    source_partitions='list of {id,image_grouping_id,groups:[{id,image_ids}],reason}; image_ids exactly cover that grouping; multiple alternatives allowed. No physical counts.')
ASSESS_CONTRACT=dict(
    required_fields=['claims','reviews','comparisons','queries','updates','new_scenarios','next_action','summary','stop_reason','ABC_status'],
    claims='at most6 key claims, exact id,hypothesis_id,family,scope_members,source_partition_id,source_group_id,proposition,fact_ids,quantity,assessment,reason. Null source fields unless used; colour requires exact source group. assessment description|qualitative_support|qualitative_concern|unknown|not_applicable. Follow proposition_quantities and capabilities.',
    reviews='one per current hypothesis: hypothesis_id,basis_fact_ids,relationship_interpretation,competitor:{kind,state,reason,fact_ids},limitations. competitor kind ordinary_neighbours_or_projection|intrinsic_galaxy_structure|foreground_or_measurement_bias; state not_tested|unresolved. No exclusion.',
    comparisons='one per unordered pair: left,right,preference(left|right|undecided),claim_ids,query_ids,reason. Cite actual claims/replies relevant to that pair; no ranking formula.',
    queries='at most2 total per case, exact id,tool,arguments,question,hypothesis_id,target_members,discriminates. Available tools/arguments are supplied; each query addresses its target region only.',
    updates='one per existing reply: query_id,hypothesis_id,result_refs,change. refs are scalar paths like Q1.answer.residual_contrast or Q1.answer.status; include every reply on revisit.',
    new_scenarios='append-only alternatives using propose scenario format and fresh IDs, at most6 scenarios total. Must return next_action=reconsider and no queries.',
    next_action='query|reconsider|finish',summary='short case interpretation, concrete limitations; not a grade.',
    stop_reason='specific_question|tools_cannot_resolve|sufficient_diagnostic_record|budget_limit',ABC_status='not_executed')


def _keys(v,fields):
    if not isinstance(v,dict) or set(v)!=set(fields.split()):raise ValueError('Unexpected investigation fields')


def _text(v):
    if not isinstance(v,str) or not v.strip() or len(v)>2400:raise ValueError('Bounded explanation required')


def _list(v,n=64):
    if not isinstance(v,list) or len(v)>n:raise ValueError('Bounded list required')


def describe_science(packet):
    result={}
    for p in packet['scenarios']:
        members=p['members'];views=[packet['facts'][mid+':views']['values'] for mid in members]
        profiles=[packet['facts'][mid+':profiles']['values'] for mid in members]
        result[p['id']]=dict(members=members,configuration_types=p['configuration_types'],
            residual_positive=sum(v['residual_contrast'] is not None and v['residual_contrast']>0 for v in views),
            raw_residual_sign_changes=sum(v['raw_residual_sign_changed'] is True for v in views),
            residual_unavailable=sum(v['residual_contrast'] is None for v in views),
            both_local_widths_available=sum(v['normal_profile_width_px'] is not None and v['tangent_profile_width_px'] is not None for v in profiles),
            geometry=deepcopy(packet['facts']['SYS:'+p['id']+':geometry']['values']),
            source_colour_status='not_established',
            relationship_options={k:'not_tested' for k in ('same_source','different_sources_common_system','unrelated_projection')},
            independent_image_count=None,scientific_condition_calibrated=False,
            scope_limit='Local signed responses and sampling geometry only; no source shape, identity or lens origin established.')
    return result


def _fact_refs(ids,packet,hids,scope=None):
    _list(ids)
    if not ids or len(set(ids))!=len(ids):raise ValueError('Actual unique evidence facts required')
    registry={p['id']:p for p in packet['scenarios']};members=set(scope or [m for h in hids for m in registry[h]['members']])
    for fid in ids:
        if not isinstance(fid,str) or fid not in packet['facts']:raise ValueError('Unknown fact')
        f=packet['facts'][fid]
        if f['hypothesis_id'] not in (None,*hids) or not set(f['scope_members'])<=members:raise ValueError('Cross-hypothesis fact')


def validate_query(q,packet,tools):
    _keys(q,'id tool arguments question hypothesis_id target_members discriminates')
    if not isinstance(q['id'],str) or not q['id'].startswith('Q') or not q['id'].isalnum() or len(q['id'])>32:raise ValueError('Bounded query ID required')
    _text(q['question']);_text(q['discriminates']);registry={p['id']:p for p in packet['scenarios']}
    hid=q['hypothesis_id'];members=q['target_members'];_list(members)
    if hid not in registry or not members or len(set(members))!=len(members) or not set(members)<=set(registry[hid]['members']):raise ValueError('Query outside hypothesis members')
    tool=q['tool'];args=q['arguments']
    if tool not in tools or not isinstance(args,dict):raise ValueError('Unavailable query tool')
    def xy(value):
        if not isinstance(value,list) or len(value)!=2 or any(type(v) not in (int,float) or not -1e6<=v<=1e6 or not math.isfinite(v) for v in value):raise ValueError('Finite bounded coordinates required')
        return value
    if tool=='cached_colour':
        _keys(args,'measurement_id')
        if members!=[args['measurement_id']]:raise ValueError('Colour cache must address exact member')
        points=[packet['measurements'][members[0]]['relative_xy']]
    elif tool=='measure_path':
        _keys(args,'vertices');_list(args['vertices'],16)
        if len(args['vertices'])<2:raise ValueError('A path needs actual vertices')
        points=[]
        for v in args['vertices']:
            _keys(v,'x y');points.append(xy([v['x'],v['y']]))
    elif tool=='boundary_comparison':
        from ..tools.backend_scene_tools import _validate_boundary_arguments
        _validate_boundary_arguments(args, packet['reference_context']['psf_fwhm_px'])
        points=[xy(args['relative_xy'])]
    else:
        _keys(args,'relative_xy direction_xy' if tool=='local_profile' else 'relative_xy');points=[xy(args['relative_xy'])]
        if tool=='local_profile' and not any(xy(args['direction_xy'])):raise ValueError('Nonzero direction required')
    positions=[packet['measurements'][mid]['relative_xy'] for mid in members];margin=2*packet['reference_context']['psf_fwhm_px']
    for point in points:
        if math.hypot(*point)>60 or any(point[i]<min(p[i] for p in positions)-margin or point[i]>max(p[i] for p in positions)+margin for i in (0,1)):
            raise ValueError('Query escapes target-member operational neighbourhood')
        if tool=='boundary_comparison':
            radius=args['radius_px']
            if math.hypot(*point)+radius>60 or any(point[i]-radius<min(p[i] for p in positions)-margin or point[i]+radius>max(p[i] for p in positions)+margin for i in (0,1)):
                raise ValueError('Boundary region escapes target-member operational neighbourhood')
    assert_blind(q)


def _reply_leaf(replies,ref):
    if not isinstance(ref,str):raise ValueError('Reply reference required')
    parts=ref.split('.')
    if len(parts)<3 or parts[0] not in replies or parts[1]!='answer':raise ValueError('Unbound reply reference')
    v=replies[parts[0]]
    try:
        for bit in parts[1:]:v=v[int(bit)] if isinstance(v,list) else v[bit]
    except (KeyError,TypeError,ValueError,IndexError) as exc:raise ValueError('Reply scalar missing') from exc
    if isinstance(v,(dict,list)):raise ValueError('Exact reply scalar required')
    return v


def validate_assessment(o,packet,replies,tools,prior_claims=()):
    _keys(o,'claims reviews comparisons queries updates new_scenarios next_action summary stop_reason ABC_status');assert_blind(o)
    _text(o['summary']);_text(o['stop_reason'])
    if o['ABC_status']!='not_executed' or o['next_action'] not in ('query','reconsider','finish'):raise ValueError('Diagnostic action required')
    if o['stop_reason'] not in ('specific_question','tools_cannot_resolve','sufficient_diagnostic_record','budget_limit'):raise ValueError('Explicit stopping category required')
    _list(o['claims'],6);ledger=merge_claims(packet,list(prior_claims)+o['claims']);claims={c['id']:c for c in ledger['claims']}
    registry={p['id']:p for p in packet['scenarios']};_list(o['reviews'],6);seen=set()
    for r in o['reviews']:
        _keys(r,'hypothesis_id basis_fact_ids relationship_interpretation competitor limitations');hid=r['hypothesis_id']
        if hid not in registry or hid in seen:raise ValueError('Every current hypothesis needs its own review')
        seen.add(hid);_fact_refs(r['basis_fact_ids'],packet,[hid]);_text(r['relationship_interpretation'])
        alt=r['competitor'];_keys(alt,'kind state reason fact_ids')
        if alt['kind'] not in ('ordinary_neighbours_or_projection','intrinsic_galaxy_structure','foreground_or_measurement_bias') or alt['state'] not in ('not_tested','unresolved'):raise ValueError('No untested alternative exclusion')
        _text(alt['reason']);_fact_refs(alt['fact_ids'],packet,[hid]);_list(r['limitations'],5)
        if not r['limitations']:raise ValueError('Specific scientific limitation required')
        for v in r['limitations']:_text(v)
    if seen!=set(registry):raise ValueError('Hypothesis omitted')
    expected={frozenset(p) for p in combinations(registry,2)};seen=set();_list(o['comparisons'],15)
    for c in o['comparisons']:
        _keys(c,'left right preference claim_ids query_ids reason');pair=frozenset((c['left'],c['right']))
        if pair not in expected or pair in seen or c['left']==c['right']:raise ValueError('Invalid comparison pair')
        seen.add(pair);_text(c['reason']);_list(c['claim_ids'],24);_list(c['query_ids'],2)
        if c['preference'] not in ('left','right','undecided') or not(c['claim_ids'] or c['query_ids']):raise ValueError('Pair needs actual evidence or explicit uncertainty')
        for cid in c['claim_ids']:
            if cid not in claims or claims[cid]['hypothesis_id'] not in pair:raise ValueError('Pair borrows other hypothesis claim')
        for qid in c['query_ids']:
            if qid not in replies or replies[qid]['request']['hypothesis_id'] not in pair:raise ValueError('Pair borrows unrelated query')
    if seen!=expected:raise ValueError('Every current pair must be compared')
    _list(o['queries'],2);qids=set()
    for q in o['queries']:
        validate_query(q,packet,tools)
        if q['id'] in qids or q['id'] in replies:raise ValueError('Repeated query ID')
        qids.add(q['id'])
    _list(o['updates'],2);updated=set()
    for u in o['updates']:
        _keys(u,'query_id hypothesis_id result_refs change');qid=u['query_id']
        if qid not in replies or qid in updated or u['hypothesis_id']!=replies[qid]['request']['hypothesis_id']:raise ValueError('Unbound reply update')
        _text(u['change']);_list(u['result_refs'],8)
        if not u['result_refs']:raise ValueError('Actual reply operands required')
        for ref in u['result_refs']:
            if not ref.startswith(qid+'.answer.'):raise ValueError('Update borrowed another reply')
            _reply_leaf(replies,ref)
        updated.add(qid)
    if updated!=set(replies):raise ValueError('Every real reply must be revisited')
    _list(o['new_scenarios'],3)
    if o['next_action']=='query' and (not o['queries'] or o['new_scenarios']):raise ValueError('Query action must contain only queries')
    if o['next_action']=='reconsider' and (not o['new_scenarios'] or o['queries']):raise ValueError('Reconsider must append alternatives first')
    if o['next_action']=='finish' and (o['queries'] or o['new_scenarios']):raise ValueError('Finish cannot leave executable actions')
    return ledger


class ScriptedInvestigator:
    """Program-authored fixture; never a scientific model result."""
    def __init__(self,responses):self.responses=deepcopy(responses);self.calls=0
    def complete(self,prompt,payload):
        if not self.responses:raise ValueError('Scripted fixture exhausted')
        row=self.responses.pop(0);self.calls+=1
        if row['stage']!=payload['stage']:raise ValueError('Fixture stage mismatch')
        if 'error' in row:raise LLMServiceError(row['error'],metadata=deepcopy(row.get('metadata',{})))
        raw=row['output'](deepcopy(payload)) if callable(row['output']) else row['output']
        return raw if isinstance(raw,str) else json.dumps(raw,ensure_ascii=False),{'origin':'program_authored_fixture'}


class ToolExecutionError(ValueError):
    pass


def public_payload(packet,stage,registry,tools,replies,prior_claims):
    book=rule_book()
    contract=deepcopy(PROPOSAL_CONTRACT if stage=='propose' else ASSESS_CONTRACT)
    if stage=='propose':
        contract['image_groupings']=contract['image_groupings'].replace('SCENE.measurements.',packet['scene_id']+'.measurements.')
        contract['allowed_member_reference_examples']={mid:packet['scene_id']+'.measurements.'+mid+'.relative_xy.0' for mid in packet['measurements']}
    facts={fid:{k:deepcopy(f[k]) for k in ('kind','scope_members','hypothesis_id','values','quantities','image_grouping_id') if k in f}
           for fid,f in packet['facts'].items() if not fid.startswith('PAIR:') or any(set(f['scope_members'])<=set(p['members']) for p in packet['scenarios'])}
    for fact in facts.values():
        fact['quantity_assessments']={q:(['description','unknown','not_applicable'] if fact['kind'] in ('local_profiles','source_colour_unestablished','declared_image_grouping') or fact['values'][q] is None else ['description','unknown','not_applicable','qualitative_support','qualitative_concern']) for q in fact['quantities']}
    payload=dict(stage=stage,scene_id=packet['scene_id'],source_digest=packet['source_digest'],
        reference_context=packet['reference_context'],observations=packet['observations'],
        measurements={mid:dict(relative_xy=m['relative_xy']) for mid,m in packet['measurements'].items()},
        coverage=packet['coverage'],registered_scenarios=deepcopy(registry),facts=facts,
        scientific_checks=describe_science(packet),
        rules={key:{k:deepcopy(row[k]) for k in ('rule_ids','question','premises','support_meaning','opposition_meaning','unknown_policy','forbidden_inferences','operands','allowed_propositions','configuration_types')} for key,row in book['families'].items()},
        quantity_definitions={q:deepcopy(book['operands'][q]) for q in sorted({q for f in facts.values() for q in f['quantities']})},
        proposition_quantities=book['proposition_operands'],
        tool_capabilities=dict(available=tools,aperture_contrast={'relative_xy':'[x,y] native pixels relative to fixed reference'},
            local_profile={'relative_xy':'[x,y]','direction_xy':'[dx,dy] nonzero'},
            measure_path={'vertices':'[{x,y},...] proposed path, not a detected curve'},
            cached_colour={'measurement_id':'one actual MID; already provided, normally redundant'},
            foreground_sensitivity={'relative_xy':'[x,y]; only offered if captured models bound'},
            boundary_comparison={'methods':['fixed','original'],
                'arguments':'method, relative_xy:[x,y], radius_px (1–2 PSF FWHM); entire disk must stay in target-member neighbourhood',
                'limit':'Only when exact native original ML support, scores and current mask are bound. Frozen method only; no threshold tuning. Same-image masked signed sums and pixel geometry are sensitivity checks, not independent evidence, intrinsic width, source flux or physical identity.'}),
        query_replies=deepcopy(replies),prior_claims=deepcopy(prior_claims),
        output_contract=contract,response_schema=response_schema(stage,tools),ABC_status='not_executed')
    assert_blind(payload)
    return payload


class Investigation:
    def __init__(self,max_calls=4,max_repairs=1,max_query_rounds=1,max_queries=2,max_scenarios=6):
        for value,lo,hi in [(max_calls,1,6),(max_repairs,0,2),(max_query_rounds,0,2),(max_queries,0,2),(max_scenarios,1,6)]:
            if type(value) is not int or not lo<=value<=hi:raise ValueError('Invalid investigation budget')
        self.max_calls=max_calls;self.max_repairs=max_repairs;self.max_rounds=max_query_rounds;self.max_queries=max_queries;self.max_scenarios=max_scenarios

    def run(self,source,sid,client,broker,live=False,initial_scenarios=None,adapter=None):
        # Domain adapters supply measured facts and scientific question contracts;
        # the existing bounded call/query/revisit controller stays shared.
        build=adapter.build_packet if adapter is not None else build_rule_packet
        present=adapter.public_payload if adapter is not None else public_payload
        validate=adapter.validate_assessment if adapter is not None else validate_assessment
        prompt=adapter.prompt if adapter is not None else PROMPT
        allowed=type(client) is (DeepSeekClient if live else ScriptedInvestigator)
        packet=build(source,sid,[]);before=digest(source);registry=[];replies={};events=[];inputs=[];claims=[]
        final=None;stage='propose';calls=repairs=rounds=0;status='client_not_allowed';start=getattr(client,'calls',0);feedback=None
        if initial_scenarios is not None:
            registry=deepcopy(initial_scenarios)
            if not registry or len(registry)>self.max_scenarios:raise ValueError('Bounded existing proposal registry required')
            packet=build(source,sid,registry);stage='assess'
        if allowed:status='running'
        while status=='running' and calls<self.max_calls:
            payload=present(packet,stage,registry,list(broker.tools),replies,claims)
            payload['runtime_budget']=dict(client_calls_remaining=self.max_calls-calls,query_rounds_remaining=self.max_rounds-rounds if self.max_calls-calls>1 else 0,
                query_requests_remaining=self.max_queries-len(replies),maximum_scenarios=self.max_scenarios)
            if feedback is not None:payload['format_feedback']=deepcopy(feedback)
            inputs.append(deepcopy(payload));calls+=1;raw=None;accepted_logged=False
            try:
                if len(json.dumps(payload,ensure_ascii=False).encode('utf8'))+len(prompt.encode('utf8'))>256000:raise ValueError('Bounded anonymous payload required')
                raw,meta=client.complete(prompt,deepcopy(payload))
                if not isinstance(raw,str) or len(raw)>150000:raise ValueError('Bounded JSON reply required')
                o=json.loads(raw,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')));assert_blind(o)
                errors=shape_errors(o,payload['response_schema'])
                if errors:raise ValueError('; '.join(errors))
                if stage=='propose':
                    if not isinstance(o,dict) or 'scenarios' not in o or not set(o)<={'scenarios','reason','ABC_status'}:raise ValueError('Proposal fields required')
                    if o.get('ABC_status','not_executed')!='not_executed':raise ValueError('No proposal grade allowed')
                    _list(o['scenarios'],3)
                    if 'reason' in o:_text(o['reason'])
                    if not o['scenarios']:
                        _text(o.get('reason'))
                        final=dict(summary=o['reason'],stop_reason='no_testable_proposal',reviews=[],comparisons=[],claims=[],updates=[],ABC_status='not_executed')
                        status='completed'
                    candidate=build(source,sid,o['scenarios'])
                    if len(o['scenarios'])>self.max_scenarios:raise ValueError('Scenario budget exceeded')
                    registry=deepcopy(o['scenarios']);packet=candidate;stage='assess'
                else:
                    ledger=validate(o,packet,replies,list(broker.tools),claims)
                    if o['next_action']!='finish' and calls>=self.max_calls:raise ValueError('No call remains to revisit executable actions; finish with explicit limits')
                    if o['next_action']=='query' and (rounds>=self.max_rounds or len(replies)+len(o['queries'])>self.max_queries):raise ValueError('Tool round/request budget exceeded')
                    candidate_registry=registry+o['new_scenarios']
                    if len(candidate_registry)>self.max_scenarios:raise ValueError('Scenario budget exceeded')
                    candidate=build(source,sid,candidate_registry) if o['new_scenarios'] else packet
                    if len({p['id'] for p in candidate_registry})!=len(candidate_registry):raise ValueError('Append-only scenario IDs required')
                    claims=ledger['claims']
                    if o['next_action']=='query':
                        events.append(dict(kind='accepted',stage=payload['stage'],output=deepcopy(o),raw=raw,metadata=meta));accepted_logged=True
                        rounds+=1
                        for q in o['queries']:
                            events.append(dict(kind='query_request',stage='tool',request=deepcopy(q)))
                            try:
                                reply=broker.execute(deepcopy(q),packet)
                                assert_blind(reply)
                                if reply.get('request')!=q or reply.get('independent_evidence_added')!=0:raise ValueError('Unbound/correlated tool reply')
                            except (ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:raise ToolExecutionError(str(exc)) from exc
                            replies[q['id']]=deepcopy(reply);events.append(dict(kind='query_reply',stage='tool',reply=deepcopy(reply)))
                    elif o['next_action']=='reconsider':registry=deepcopy(candidate_registry);packet=candidate
                    else:final=deepcopy(o);status='completed'
                if not accepted_logged:events.append(dict(kind='accepted',stage=payload['stage'],output=deepcopy(o),raw=raw,metadata=meta))
                feedback=None
            except LLMServiceError as exc:
                events.append(dict(kind='transport_failed',stage=stage,detail=str(exc),metadata=exc.metadata));status='transport_failed'
            except ToolExecutionError as exc:
                events.append(dict(kind='tool_failed',stage='tool',detail=str(exc)[:500]));status='tool_failed'
            except (ValueError,KeyError,TypeError,IndexError,AttributeError,RecursionError,OverflowError) as exc:
                events.append(dict(kind='validation_failed',stage=payload['stage'],raw=raw,detail=str(exc)[:500]))
                repairs+=1
                if repairs>self.max_repairs or calls>=self.max_calls:status='validation_failed'
                # Feedback is structural only; no scientific answer supplied.
                if status=='running':feedback=dict(validation_error=str(exc)[:500],stage=payload['stage'],
                    scope='Repair JSON/schema/reference/applicability only; no scientific answer provided.')
        if status=='running':status='budget_exhausted'
        if digest(source)!=before:raise ValueError('Frozen source changed')
        return dict(schema='integrated_investigation_v1',scene_id=sid,status=status,packet=packet,
            registered_scenarios=registry,claims=claims,replies=replies,events=events,inputs=inputs,
            initial_scenarios=deepcopy(initial_scenarios),
            final_assessment=final,client_calls=calls,format_repairs=repairs,
            actual_model_calls=getattr(client,'calls',0)-start if live else 0,
            budget=dict(max_calls=self.max_calls,max_repairs=self.max_repairs,max_query_rounds=self.max_rounds,
                max_queries=self.max_queries,max_scenarios=self.max_scenarios),
            source_unchanged=True,ABC_status='not_executed',scientific_semantics_verified=False,
            execution_origin='live_model' if live else 'program_authored_fixture')
