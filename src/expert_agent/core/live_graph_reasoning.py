"""Bounded model-selected hypotheses and evidence comparison; never grades ABC.

Uses the existing transport/ledger and frozen scientific operators. The first
live unit permits cached-colour retrieval only; all its values are already in
the input, so repeated retrieval is explicitly marked redundant.
"""
from copy import deepcopy
import json

from .llm_client import DeepSeekClient, LLMServiceError
from .numeric_node_protocol import validate_node_output, validate_query
from .numeric_node_runtime import ScriptedNodeClient, FrozenCacheBroker
from .numeric_node_workflow import _bounded_structure
from .numeric_scene_contract import assert_blind
from .ordinary_case_graph import build_case_graph, validate_case_graph
from .ordinary_case_selection import digest
from .scientific_evidence_nodes import compile_scientific_evidence, validate_scientific_evidence


SYSTEM_PROMPT='''你是复现专家视觉检验的数值证据Agent。本轮只作诊断，不给ABC。
只用提供的科学规则与数值，不看图、不在线查知识、不自行发明数值或阈值。
你自主提出组合和源分区、比较竞争解释、决定是否存在有用查询。程序负责登记、派生计算、工具与引用校验。
采样点/处理区不是物理像；接触不是同源。未选中的观测仍保留。局部Hessian轴/endpoint剖面不认证整体弧或源本征形状。
采样方位跨度不是连续弧覆盖。前景光参考不等于已知质量中心。无物理拟合不自动否决将来视觉A。
原图与残差是同曝光的相关视图；正残差不证明透镜，原图局部非正不证明无源。
本输入source_colour_established=false表示源相关颜色尚未建立，不能用这些局部混合颜色判断同源一致/冲突。
你可给定性几何相容/张力意见，不能说未校准数值条件已经通过；所有科学意见尚待评价。
竞争解释必须说明依据和未检验项，不能称已排除。不要重复查询已完整提供的缓存并称作新证据。
严格按stage的output_contract返回单个JSON对象，不加Markdown。理由、总结和局限用中文，简洁具体。
propose阶段仅生成有依据的提案，不预设某个处理区域必为透镜像；若确实无法提出可检验组合可返回空提案。
compare/revisit阶段在程序已登记组合上比较。支持/疑点引用fact_id，事实引用不等于其科学解释被程序证明。
只有现有cached_colour工具可用；它不产生新光度或独立证据。若不能回答有价值的新问题，可直接收口保留未知。
不得输出grade、等级、分数或伪造排除/同源确认字段。ABC_status必须为not_executed。'''


def _keys(value,fields):
    if not isinstance(value,dict) or set(value)!=set(fields.split()):raise ValueError('unexpected_fields')


def _text(value):
    if not isinstance(value,str) or not value.strip() or len(value)>3000:raise ValueError('bounded_nonempty_text_required')


def _list(value,maximum=12):
    if not isinstance(value,list) or len(value)>maximum:raise ValueError('bounded_list_required')


def compact_payload(graph,foundation,stage,packet=None,active_ids=None,replies=None):
    packet=packet or compile_scientific_evidence(graph['scene'],graph['scene_id'],foundation,graph['proposals'])
    active_ids=active_ids or []
    facts={}
    for fid,f in packet['facts'].items():
        if f['hypothesis_id'] is not None and (stage=='propose' or f['hypothesis_id'] not in active_ids):continue
        refs=f['source_refs']
        # Fact IDs cite the full privately retained provenance. Also expose a
        # few exact leaves for the existing proposal-registration contract.
        if f['kind']=='sample_position':shown=refs
        elif f['kind']=='same_aperture_view_comparison':
            shown=[r for r in refs if r.endswith(('.status','.raw_contrast','.residual_contrast'))]
        else:shown=refs[:2]
        facts[fid]={k:deepcopy(f[k]) for k in ('kind','scope_members','hypothesis_id','values','limitations')}
        facts[fid]['source_refs']=shown
    payload=dict(stage=stage,scene_id=graph['scene_id'],source_digest=graph['source_digest'],
        foundation_digest=digest(foundation),facts=facts,
        observation_regions=deepcopy(graph['scene']['units']),coverage=deepcopy(graph['scene']['coverage']),
        measurement_definitions=deepcopy(graph['scene']['measurement_definitions']),
        rules={rid:{k:deepcopy(r[k]) for k in ('statement','required_premises','allowed_propositions','forbidden_inferences','source_ids')}
               for rid,r in foundation['rules'].items()},
        rule_sources=deepcopy(foundation['sources']),reserved_hypothesis_ids=[p['id'] for p in graph['proposals'] if p['id'] not in active_ids],
        registered_proposals=[deepcopy(p) for p in graph['proposals'] if p['id'] in active_ids],
        runtime_tools=dict(cached_colour=dict(new_photometry=False,all_cached_bands_already_in_input=True,
            independent_evidence_added=0)),query_results=deepcopy(replies or {}),ABC_status='not_executed')
    if stage=='propose':
        payload['output_contract']=dict(required_fields=['proposals','basis','reason'],maximum_new_proposals=3,
            proposal='Exact fields: id (new e.g. L1), members (registered MID list), source_partitions, reason.',
            partition='Exact fields: id, groups; each group has members. Each partition covers proposal members exactly once.',
            basis='One item per new hypothesis, exact fields hypothesis_id, refs (exact scalar source paths), reason.')
    else:
        payload['program_scientific_conditions']={aid:{k:deepcopy(a[k]) for k in ('rule_id','hypothesis_id','scope_members',
            'source_partition','program_application','missing_premises','allowed_assessments')}
            for aid,a in packet['applications'].items() if a['hypothesis_id'] in active_ids}
        # Premise refs remain fully in the saved packet; do not repeat every
        # scalar path in the model input for each application.
        for a in payload['program_scientific_conditions'].values():
            a['program_application']['premises']={k:{'status':v['status']} for k,v in a['program_application']['premises'].items()}
        payload['output_contract']=dict(required_fields=['comparisons','preferred_hypotheses','queries','query_updates','summary','stop_reason','ABC_status'],
            comparison='One per registered proposal: hypothesis_id, geometry_assessment (qualitatively_compatible|qualitative_tension|unresolved), supporting_facts, concerns, unknowns, alternative_checks.',
            citations='supporting_facts/concerns: at most4 each, items exact fact_id,statement. Source-colour facts cannot support a source/lens claim.',
            alternatives='At least1 relevant competitor per proposal; exact kind,state,fact_ids,reason. kind: ordinary_neighbours_or_projection|intrinsic_galaxy_structure|foreground_or_measurement_bias; state unresolved|comparison_needed.',
            unknowns='Nonempty list of specific missing scientific premises; at most6.',
            queries='At most2 cached_colour requests. Exact id,tool,arguments:{measurement_id},question,hypothesis_id,target_members,rule_id,target_proposition. rule_id SCI-COLOUR-READY, target_proposition source_colour_applicability.',
            query_updates='Empty before queries; on revisit one per actual reply, exact query_id,hypothesis_id,interpretation_change. No second query round.',
            stop_reason='query_requested if queries nonempty; otherwise tools_cannot_resolve|no_useful_available_query|sufficient_diagnostic_record.',
            preferred_hypotheses='May be empty or registered model proposal IDs. A diagnostic preference, not a physical confirmation or grade.')
    assert_blind(payload)
    return payload


def validate_comparison(output,packet,active_ids,replies,revisit):
    _bounded_structure(output);assert_blind(output)
    _keys(output,'comparisons preferred_hypotheses queries query_updates summary stop_reason ABC_status')
    _text(output['summary'])
    if output['ABC_status']!='not_executed':raise ValueError('ABC_disabled')
    active=set(active_ids);proposals={p['id']:p for p in packet['proposals']}
    def fact(fid,hid,support=False):
        if not isinstance(fid,str) or fid not in packet['facts']:raise ValueError('unknown_fact')
        f=packet['facts'][fid]
        if not set(f['scope_members'])<=set(proposals[hid]['members']) or f['hypothesis_id'] not in (None,hid):
            raise ValueError('cross_hypothesis_fact')
        if support and f['kind']=='cached_colour_applicability':raise ValueError('source_colour_support_not_established')
    _list(output['comparisons'],3);seen=set()
    for c in output['comparisons']:
        _keys(c,'hypothesis_id geometry_assessment supporting_facts concerns unknowns alternative_checks')
        hid=c['hypothesis_id']
        if not isinstance(hid,str) or hid not in active or hid in seen:raise ValueError('unregistered_or_duplicate_comparison')
        seen.add(hid)
        if c['geometry_assessment'] not in ('qualitatively_compatible','qualitative_tension','unresolved'):raise ValueError('invalid_geometry_opinion')
        for field in ('supporting_facts','concerns'):
            _list(c[field],4)
            for item in c[field]:
                _keys(item,'fact_id statement');fact(item['fact_id'],hid,support=field=='supporting_facts');_text(item['statement'])
        if not c['supporting_facts'] and not c['concerns']:raise ValueError('comparison_requires_cited_facts')
        _list(c['unknowns'],6)
        if not c['unknowns']:raise ValueError('missing_premises_must_be_explicit')
        for value in c['unknowns']:_text(value)
        _list(c['alternative_checks'],3)
        if not c['alternative_checks']:raise ValueError('competitor_required')
        for a in c['alternative_checks']:
            _keys(a,'kind state fact_ids reason');_text(a['reason']);_list(a['fact_ids'],6)
            if a['kind'] not in ('ordinary_neighbours_or_projection','intrinsic_galaxy_structure','foreground_or_measurement_bias'):
                raise ValueError('unknown_alternative')
            if a['state'] not in ('unresolved','comparison_needed'):raise ValueError('alternative_not_excluded')
            if not a['fact_ids']:raise ValueError('competitor_requires_citation')
            for fid in a['fact_ids']:fact(fid,hid)
    if seen!=active:raise ValueError('all_model_proposals_need_comparison')
    _list(output['preferred_hypotheses'],3)
    if len(set(output['preferred_hypotheses']))!=len(output['preferred_hypotheses']) or not set(output['preferred_hypotheses'])<=active:
        raise ValueError('unregistered_preference')
    _list(output['queries'],2)
    if revisit and output['queries']:raise ValueError('only_one_query_round')
    ids=[]
    for q in output['queries']:
        if q.get('hypothesis_id') not in active:raise ValueError('query_target_not_active')
        ids.append(q.get('id'))
    if len(set(ids))!=len(ids) or set(ids)&set(replies):raise ValueError('duplicate_query')
    _list(output['query_updates'],2);reviewed=set()
    for update in output['query_updates']:
        _keys(update,'query_id hypothesis_id interpretation_change');_text(update['interpretation_change'])
        qid=update['query_id'];hid=update['hypothesis_id']
        if qid not in replies or qid in reviewed or hid not in active:raise ValueError('unknown_query_update')
        if hid!=replies[qid]['request']['hypothesis_id']:
            raise ValueError('query_update_must_revisit_original_hypothesis')
        if replies[qid]['request']['arguments']['measurement_id'] not in proposals[hid]['members']:
            raise ValueError('query_update_outside_members')
        reviewed.add(qid)
    if reviewed!=set(replies):raise ValueError('each_query_must_be_revisited')
    permitted=('query_requested',) if output['queries'] else ('tools_cannot_resolve','no_useful_available_query','sufficient_diagnostic_record')
    if output['stop_reason'] not in permitted:raise ValueError('inconsistent_stop_reason')
    return deepcopy(output)


class GraphReasoningSession:
    def __init__(self,foundation,client,mode='live',max_total_calls=4):
        if mode not in ('live','offline_test') or type(max_total_calls) is not int or not 1<=max_total_calls<=4:
            raise ValueError('invalid_session_limits')
        self.foundation=deepcopy(foundation);self.client=client;self.mode=mode;self.maximum=max_total_calls

    def run(self,source,sid):
        original=digest(source);g=build_case_graph(source,sid,self.foundation)
        events=[];inputs=[];replies={};logical=0;model_before=getattr(self.client,'calls',0)
        packet=compile_scientific_evidence(source,sid,self.foundation,g['proposals'])
        proposed=[];final=None;status='running'
        permitted=(type(self.client) is DeepSeekClient if self.mode=='live' else type(self.client) is ScriptedNodeClient)
        def call(stage,payload,validate):
            nonlocal logical,status
            for attempt in range(2):
                if logical>=self.maximum:status='budget_limited';return None
                wire=dict(messages=[dict(role='system',content=SYSTEM_PROMPT),
                    dict(role='user',content=json.dumps(payload,ensure_ascii=False,allow_nan=False))])
                # Include double-encoded message content plus a conservative
                # allowance for the fixed transport request fields.
                wire_bytes=len(json.dumps(wire,ensure_ascii=False).encode())+1024
                if wire_bytes>256000:
                    events.append(dict(kind='input_rejected',stage=stage,request_bytes_upper_estimate=wire_bytes))
                    status='input_too_large';return None
                inputs.append(deepcopy(payload));logical+=1;raw=None
                try:
                    raw,metadata=self.client.complete(SYSTEM_PROMPT,deepcopy(payload))
                    if not isinstance(raw,str) or len(raw)>120000:raise ValueError('bounded_JSON_required')
                    output=json.loads(raw,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite_JSON')))
                    _bounded_structure(output);checked=validate(output)
                except LLMServiceError as exc:
                    events.append(dict(kind='transport_failed',stage=stage,code=str(exc),metadata=exc.metadata))
                    status='transport_failed';return None
                except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError) as exc:
                    events.append(dict(kind='validation_failed',stage=stage,error_type=type(exc).__name__,
                        detail=str(exc)[:180],rejected_response=raw,input_digest=digest(payload)))
                    payload=deepcopy(payload);payload['repair']=dict(validation_issue=str(exc)[:180],
                        instruction='Correct the closed output contract using the same immutable facts; do not claim the rejected output as evidence.')
                    status='validation_failed';continue
                events.append(dict(kind='accepted',stage=stage,output=deepcopy(checked),metadata=metadata,input_digest=digest(payload)))
                status='running';return checked
            return None
        if not permitted:status='client_not_allowed'
        else:
            def validate_plan(output):
                checked=validate_node_output('propose',output,g,self.foundation,{})
                if len(checked['proposals'])>3:raise ValueError('at_most_three_model_proposals')
                return checked
            plan=call('propose',compact_payload(g,self.foundation,'propose',packet),validate_plan)
            if plan is not None:
                proposed=plan['proposals']
                if not proposed:status='no_supported_proposals'
                else:
                    g=build_case_graph(source,sid,self.foundation,g['proposals']+proposed)
                    packet=compile_scientific_evidence(source,sid,self.foundation,g['proposals'])
                    active=[p['id'] for p in proposed];broker=FrozenCacheBroker(g)
                    def validate_eval(output):
                        checked=validate_comparison(output,packet,active,replies,bool(replies))
                        for q in checked['queries']:validate_query(q,g,self.foundation)
                        if self.mode=='live' and checked['queries'] and not self.client.config.allow_supplement:
                            raise ValueError('supplement_disabled_in_local_configuration')
                        return checked
                    final=call('compare',compact_payload(g,self.foundation,'compare',packet,active),validate_eval)
                    if final is not None and final['queries']:
                        for q in final['queries']:
                            reply=broker.execute(q,g,self.foundation);reply['redundant_with_input']=True
                            replies[q['id']]=reply;events.append(dict(kind='query_result',reply=deepcopy(reply)))
                        follow=compact_payload(g,self.foundation,'revisit',packet,active,replies)
                        follow['previous_comparison']=deepcopy(final)
                        final=call('revisit',follow,validate_eval)
                    if final is not None:status='completed'
        validate_case_graph(g,source,sid,self.foundation)
        validate_scientific_evidence(packet,source,sid,self.foundation)
        if digest(source)!=original:raise ValueError('source_changed')
        return dict(schema='live_graph_reasoning_v1',scene_id=sid,status=status,
            origin='real_provider' if self.mode=='live' else 'offline_test_fixture',source_unchanged=True,
            source_digest=g['source_digest'],registered_model_proposals=deepcopy(proposed),scientific_packet=packet,
            events=events,inputs=inputs,replies=replies,final_comparison=deepcopy(final),logical_calls=logical,
            actual_model_calls=max(0,getattr(self.client,'calls',0)-model_before) if self.mode=='live' and permitted else 0,
            structural_validation_only=True,scientific_claims_verified=False,new_measurements=0,ABC_status='not_executed')
