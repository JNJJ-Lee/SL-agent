"""Mandatory scientific questions with bounded, cited model interpretations."""
from copy import deepcopy
import json
import math
from .measurement_cache import _no_grades,digest
from .node_rule_library import NodeRuleSession,NODES,catalogue,validate_hypothesis

VERSION='automatic_node_abc_v1'
STATES=('support','tension','unknown','not_applicable')
ROUTES=('arc','ring','multiple','compact','unresolved')
POLICY='A：有成套且清楚的透镜证据路线，当前普通解释较差；不要求先完成物理质量模型。B：有透镜候选依据，但强证据、对应或竞争解释仍不足。C：可用观测下透镜证据弱或普通解释更有依据，仍不是非透镜真值。纯缺测/接口失败保持未决。'
PROMPT='''你是复现天文专家视觉可信评级的数值证据agent。只看程序给出的匿名测量，不看图，不凭名字/常识补造观测。按JSON合同作答，中文理由简短具体；只给结论、证据引用和待查问题，不输出隐含思维链。规则与程序条件是同一个科学判断的依据，不独立投票。区域/像/背景源/透镜系统不同；像素接触和SIS质心拟合不能证明物理同源。T是混合局部观测，W未排除，不能把T当整条弧。颜色只在拟定同源组内检验，对应源部分未确认时条件张力不等于物理异源；拆源不证明共同透镜。路径覆盖与整环占据不同。缺测不等于不存在。A/B/C是专家可信等级，不是物理透镜真伪。必须逐个完成所有必查节点，允许未知/不适用。引用提供的fact ID，不编新数字。普通模型只有有限直条/环/点/前景族，没有旋臂比较就不能写已排除旋臂。按stage和output_contract返回JSON，不添加字段。'''
PROMPT+=' support表示本例测得的条件证据支持当前透镜解释，tension表示反对；不要求先证明物理身份或穷尽宇宙中的所有竞争者。科学上可有优先解释，同时保留明确局限，不要把所有结果一律写unknown。rule_complete=False只是整条规则的普遍适用范围尚未完全验证，不是本例测量为负，也不是自动B/未决。每个节点写scope_members，支持必须引用这些成员的实际数值；责任结构的信号/形态/起源支持不能借其他成员的事实。可用工具以tools为准：区域/关系细节是已有缓存，只有明确绑定新版原生数组时才提供局部原生补测；不能通过重复查询解决真实源对应或凭空排除旋臂；只查确有信息收益的具体问题。同曝光的边界备选不独立投票，不是本征宽度或独立源通量。'
PROMPT+=' output_contract展示唯一允许的输出形状；output_requirements、limits、query_format、query_tools都是输入说明，禁止回显；不要返回type=json_object，那属于HTTP设置。source_groups必须恰好划分members的原样ID，input_members只是像素支持来源，不可替代members中的OBS编号。'
PROMPT+=' 先选该方案的责任结构witness，再对它给出信号、相关形态和起源节点的scope_members；其他成员的冲突单列说明，不能偷换作用域。单弧路线不要求整环闭合、颜色对应或质量模型拟合成功。SIS是受限透镜质量族，不是普通星系解释，不能用SIS误差或几何节点未知来否定一段清楚的单弧。preferred表示相对已查竞争者的科学优先解释，不是提前给A；数值校准尚待进行不妨碍先作这种条件偏好判断。颜色必须服从本假设的源分区，不同源组之间无同源颜色检验，cached pair颜色相容不能自动改写声明的源分区。'


def _text(v):
    if not isinstance(v,str) or not v.strip() or len(v)>1600:raise ValueError('Specific bounded explanation required')


def _keys(d,expected):
    if not isinstance(d,dict):raise ValueError('JSON object required, not null/list/scalar')
    if set(d)!=set(expected.split()):raise ValueError('Return ONLY keys '+expected+'; received '+','.join(map(str,d))+'. Remove all other fields, including type/limits/instruction.')


def _refs(refs,facts):
    if not isinstance(refs,list) or not refs or len(refs)>len(facts) or any(r not in facts for r in refs):raise ValueError('Exact available fact references required; all citations must exist in this hypothesis facts')


def proposal_payload(scene,native_context=None):
    _no_grades(scene)
    if set(scene)&{'label','truth','grade','object_id','input_path'}:raise ValueError('Private/target fields forbidden')
    units=[{k:deepcopy(u.get(k)) for k in ('id','input_members','role','centroid_relative_xy','shape','conditional_snr','native_residual_snr','observed_axis_ratio','radius_psf','colour_applicable')} for u in scene['units']]
    for public,original in zip(units,scene['units']):public['local_ordinary_comparison_losses']={k:original.get('losses',{}).get(k) for k in ('arc','line','ring','point','foreground')}
    example=next((u['id'] for u in units if u['role']!='T'),scene['observations'][0]['id'] if scene['observations'] else 'unavailable')
    payload=dict(stage='propose',observations=deepcopy(scene['observations']),units=units,local_observation_count=scene['local_observation_count'],
        limits=['Frozen observations incomplete; original omissions and gaps not repaired.','T denotes mixed local observations; not a whole arc or image.','No source-part correspondence or physical image identities certified.'],
        tools=['region_details','pair_details'],scientific_policy=POLICY,
        output_contract=dict(hypotheses=[dict(id='H1',members=[example],source_groups=[[example]],reason='具体依据及竞争者')],queries=[]),
        output_requirements='Output root has ONLY hypotheses and queries, never echo type/limits/output_requirements. 1—3 hypotheses;0—3 queries. source_groups MUST partition exactly the IDs in that hypothesis members. input_members is observed pixel-support provenance, NOT alternative IDs for source_groups. For members=[OBSxxx], source_groups MUST be [[OBSxxx]], not its B/W/T support parents. For two members a,b use [[a,b]] or [[a],[b]]. No ABC here.',
        query_format=dict(id='Q1',tool='region_details',members=[example],question='具体疑问',rule_id='R12'),query_tools=dict(region_details='Exactly ONE member; saved sector/model detail only',pair_details='Exactly TWO distinct members; saved geometry/conditional colour only'))
    _native_capabilities(payload,scene,native_context)
    return payload


def _native_capabilities(payload,scene,context):
    payload.setdefault('tools',['region_details','pair_details'])
    payload.setdefault('query_tools',dict(region_details='one member; cached only',pair_details='two members; cached only'))
    if context is None:
        payload['native_tools_status']='unavailable: no exact fresh native exposure/region binding'
        return
    from ..tools.native_boundary_context import NATIVE_TOOLS
    regions=context.validate_scene(scene)
    payload['tools']+=list(NATIVE_TOOLS)
    payload['native_bound_members']=sorted(regions)
    payload['native_tools_status']='available only for explicitly bound members; same exposure, no independent votes'
    payload['query_tools'].update(boundary_comparison='arguments:{method:fixed|original,relative_xy:[x,y],radius_px:1–2PSF}; frozen methods, no threshold scan',
        aperture_contrast='arguments:{relative_xy:[x,y]}; fresh signed local contrast',
        local_profile='arguments:{relative_xy:[x,y],direction_xy:[dx,dy]}; fresh observed endpoint-baseline width',
        measure_path='arguments:{vertices:[{x,y},...]}; 2–16 proposed vertices, local responses only')
    payload['native_query_format']=dict(id='QN1',tool='boundary_comparison',members=[next(iter(regions))],
        question='具体边界敏感性疑问',rule_id='R12',arguments=dict(method='fixed',relative_xy=regions[next(iter(regions))]['centroid_relative_xy'],radius_px=context.psf))


def _flatten(value,path,output):
    if isinstance(value,dict):
        for k,v in value.items():_flatten(v,path+'.'+str(k),output)
    elif isinstance(value,list):
        if len(value)<=8 and all(not isinstance(v,(dict,list)) for v in value):output[path]=deepcopy(value)
        else:
            for i,v in enumerate(value):_flatten(v,path+'.'+str(i),output)
    else:output[path]=value


def fact_scope(path,node,result,members):
    tail=path.removeprefix(node+'.details.');parts=tail.split('.');details=result['details']
    try:
        if parts[0]=='units':return [details['units'][int(parts[1])]['id']]
        if parts[0]=='pairs':return details['pairs'][int(parts[1])]['members']
        if parts[0]=='source_groups':
            group=details['source_groups'][int(parts[1])]
            if len(parts)>3 and parts[2]=='pair_descriptors':return group['pair_descriptors'][int(parts[3])]['members']
            return group['members']
        if path.startswith(node+'.native_residual_snr.'):return [path.rsplit('.',1)[-1]]
    except (KeyError,ValueError,IndexError):pass
    return members


def validate_review(payload,answer):
    _keys(answer,'reviews preferred_hypothesis queries new_hypotheses')
    if not isinstance(answer['reviews'],list) or not all(isinstance(r,dict) for r in answer['reviews']):raise ValueError('Review list of objects required')
    hs={h['id']:h for h in payload['hypotheses']}
    if len(answer['reviews'])!=len(hs) or {r.get('hypothesis_id') for r in answer['reviews']}!=set(hs):raise ValueError('Every registered hypothesis requires review')
    checks={}
    for r in answer['reviews']:
        _keys(r,'hypothesis_id nodes lens_interpretation route witness_members competitor reason');h=hs[r['hypothesis_id']]
        checks[r['hypothesis_id']]={}
        if not isinstance(r['nodes'],list) or not all(isinstance(n,dict) for n in r['nodes']) or len(r['nodes'])!=len(NODES) or {n.get('node_id') for n in r['nodes']}!=set(NODES):raise ValueError('All seven mandatory scientific questions required')
        for n in r['nodes']:
            _keys(n,'node_id state scope_members fact_refs reason')
            if n['state'] not in STATES:raise ValueError('Scoped scientific state required')
            _refs(n['fact_refs'],h['facts']);_text(n['reason'])
            if not set(n['fact_refs'])&set(h['node_fact_refs'][n['node_id']]):raise ValueError('Each mandatory node must cite its own calculated evidence')
            if not isinstance(n['scope_members'],list) or not n['scope_members'] or any(not isinstance(m,str) for m in n['scope_members']) or len(set(n['scope_members']))!=len(n['scope_members']) or not set(n['scope_members'])<=set(h['members']):raise ValueError('Exact registered node scope required')
            effective=list(n['scope_members']);unverified=[];validated=n['state']
            if n['state'] in ('support','tension') and n['node_id']!='N8.evidence':
                numeric=[h['facts'][f] for f in n['fact_refs'] if f in h['node_fact_refs'][n['node_id']] and type(h['facts'][f]['value']) in (int,float) and math.isfinite(h['facts'][f]['value']) and set(h['facts'][f]['scope_members'])<=set(n['scope_members'])]
                covered={m for f in numeric for m in f['scope_members']}
                unverified=sorted(set(n['scope_members'])-covered)
                if unverified:
                    local=n['node_id'] in ('N4.signal','N4.arc','N4.ring','N4.origin')
                    # Keep the raw claim, but only a per-member positive claim
                    # with actual numeric citations can survive in that scope.
                    if local and n['state']=='support' and covered:effective=sorted(covered&set(n['scope_members']))
                    else:effective=[];validated='unknown'
            checks[r['hypothesis_id']][n['node_id']]=dict(reported_state=n['state'],validated_state=validated,effective_scope_members=effective,unverified_members=unverified,
                warning='Raw model claim not supported for these members; excluded from grading evidence. T remains local/unknown; no same-source or whole-arc promotion.' if unverified else None)
        if r['lens_interpretation'] not in ('preferred','plausible','weak','unresolved') or r['competitor'] not in ('lens_preferred','ordinary_preferred','unresolved') or r['route'] not in ROUTES:raise ValueError('Bounded scientific interpretation required')
        _text(r['reason'])
        if not isinstance(r['witness_members'],list) or not r['witness_members'] or any(not isinstance(m,str) for m in r['witness_members']) or len(set(r['witness_members']))!=len(r['witness_members']) or not set(r['witness_members'])<=set(h['members']):raise ValueError('Witness must belong to this scenario')
        if r['route'] in ('arc','ring','compact') and len(r['witness_members'])!=1:raise ValueError(r['hypothesis_id']+' route='+r['route']+' witness_members='+str(r['witness_members'])+' must use EXACTLY ONE measured unit ID from this hypothesis members='+str(h['members'])+'. 可保留其他片段的同像假设，但本次长度/角度/覆盖必须落在同一个已测单位，不能相加或把T当整条弧。请选择其中一个责任单位；若需要OBS聚合单位，另登记该已知OBS ID的假设并重检，不能编造聚合数值。')
        if r['route']=='multiple' and len(r['witness_members'])<2:raise ValueError('Multiple route needs distinct members')
        if r['route']=='multiple' and not any(set(r['witness_members'])<=set(g) for g in h['source_groups']):raise ValueError('A multiple-image witness cannot silently recombine declared different sources')
    if answer['preferred_hypothesis'] is not None and answer['preferred_hypothesis'] not in hs:raise ValueError('Registered preferred hypothesis required')
    if not isinstance(answer['queries'],list) or not isinstance(answer['new_hypotheses'],list):raise ValueError('Bounded branch/query lists required')
    return checks


def validate_final(payload,answer):
    _keys(answer,'grade hypothesis_id contract_id fact_refs reason remaining_unknown')
    if answer['grade'] not in payload['allowed_grades'] or answer['contract_id']!=payload['contract_id'] or answer['hypothesis_id']!=payload['preferred_hypothesis']:raise ValueError('Grade must satisfy the same scientific contract')
    _refs(answer['fact_refs'],payload['facts']);_text(answer['reason'])
    if not isinstance(answer['remaining_unknown'],list) or len(answer['remaining_unknown'])>12:raise ValueError('Remaining unknowns required')
    for text in answer['remaining_unknown']:_text(text)


class AutomaticAnalysis:
    def __init__(self,scene,profile,native_context=None):
        self.scene=deepcopy(scene);self.session=NodeRuleSession(scene,profile);self.history=[];self.query_results={};self.query_cache={};self.review=None;self.payload=None;self.node_validation={}
        self.native_context=native_context
        if native_context is not None:native_context.validate_scene(self.scene)

    def proposal_payload(self):
        return proposal_payload(self.scene,self.native_context)

    def validate_query(self,q):
        from ..tools.native_boundary_context import NATIVE_TOOLS
        native=isinstance(q,dict) and q.get('tool') in NATIVE_TOOLS
        _keys(q,'id tool members question rule_id arguments' if native else 'id tool members question rule_id');_text(q['question'])
        if not isinstance(q['id'],str) or not q['id'].isalnum() or q['id'] in self.query_results:raise ValueError('Fresh query ID required')
        known={o['id'] for o in self.scene['observations']}|{u['id'] for u in self.scene['units']}
        if not q['members'] or len(set(q['members']))!=len(q['members']) or not set(q['members'])<=known or q['rule_id'] not in catalogue()['rules']:raise ValueError('Registered region and scientific rule required')
        if native:
            if len(self.query_results)>=5:raise ValueError('Native investigation request budget exhausted')
            if self.native_context is not None:self.native_context.validate_request(self.scene,q)
        elif q['tool'] not in ('region_details','pair_details') or len(q['members'])!=(1 if q['tool']=='region_details' else 2):raise ValueError('Available read-only query required')
        return native

    def query(self,q):
        native=self.validate_query(q)
        if native:
            if self.native_context is None:
                result=dict(request=deepcopy(q),answer=dict(status='unavailable',reason='no_exact_fresh_native_exposure_region_binding',not_negative_evidence=True),
                    cache_hit=False,new_pixel_measurements=0,independent_evidence_added=0,origin='native_context_unavailable')
            else:result=dict(request=deepcopy(q),**self.native_context.execute(self.scene,q))
            self.query_results[q['id']]=result;self.history.append(dict(kind='query',result=deepcopy(result)));return result
        key=digest(dict(tool=q['tool'],members=sorted(q['members'])));hit=key in self.query_cache
        if not hit:
            if q['tool']=='region_details':answer=self.scene.get('supplement',{}).get(q['members'][0],dict(status='unavailable',reason='No whole-region fact; T/local record preserved'))
            else:answer=dict(geometry=[p for p in self.scene['geometry_pairs'] if set(p['members'])==set(q['members'])],colour=[p for p in self.scene['colour_pairs'] if set(p['members'])==set(q['members'])])
            self.query_cache[key]=deepcopy(answer)
        result=dict(request=deepcopy(q),answer=deepcopy(self.query_cache[key]),cache_hit=hit,new_pixel_measurements=0,origin='bound_precomputed_readonly_measurement')
        self.query_results[q['id']]=result;self.history.append(dict(kind='query',result=deepcopy(result)));return result

    def propose(self,answer,*,execute_queries=True):
        _keys(answer,'hypotheses queries')
        if not isinstance(answer['hypotheses'],list) or not all(isinstance(h,dict) for h in answer['hypotheses']) or not isinstance(answer['queries'],list):raise ValueError('Proposal/query arrays of objects required')
        if not 1<=len(answer['hypotheses'])<=3 or len(answer['queries'])>3:raise ValueError('Bounded proposals and queries required')
        for h in answer['hypotheses']:
            _text(h.get('reason'))
            members=h.get('members');groups=h.get('source_groups')
            if isinstance(members,list) and isinstance(groups,list) and all(isinstance(g,list) for g in groups):
                flat=[m for g in groups for m in g]
                if sorted(map(str,flat))!=sorted(map(str,members)):raise ValueError('Hypothesis '+str(h.get('id'))+' source_groups must use exactly members='+str(members)+'. Do NOT replace OBS IDs with their input_members B/W/T provenance. Received '+str(groups))
            self.session.register(h)
        for q in answer['queries']:
            self.query(q) if execute_queries else self.validate_query(q)
        self.history.append(dict(kind='proposals',output=deepcopy(answer)))

    def review_payload(self):
        hs=[]
        for h in self.session.hypotheses.values():
            facts={};by_node={}
            for node in NODES:
                result=self.session.call(dict(node_id=node,hypothesis_id=h['id']));flat={};_flatten(dict(results=result['results'],details=result['details']),node,flat)
                if node=='N4.signal':
                    for u in self.scene['units']:
                        if u['id'] in h['members']:flat[node+'.native_residual_snr.'+u['id']]=u.get('native_residual_snr')
                refs=[]
                for path,v in flat.items():
                    if path.endswith(('scope','reason','parameter_source')):continue
                    if 'whole_system_SIS_loss_diagnostic_only' in path:continue
                    uid='F'+str(len(facts)+1);facts[uid]=dict(path=path,value=v,scope_members=deepcopy(fact_scope(path,node,result,h['members'])));refs.append(uid)
                by_node[node]=refs
            for mid in h['members']:
                supp=self.scene.get('supplement',{}).get(mid)
                if supp:
                    concise=dict(angular_measurement={k:v for k,v in supp.get('sectors',{}).items() if k!='phases'},model_sensitivity=supp.get('model_sensitivity',{}))
                    flat={};_flatten(concise,'supplement.'+mid,flat)
                    for path,v in flat.items():facts['F'+str(len(facts)+1)]=dict(path=path,value=v,scope_members=[mid])
            for qid,reply in self.query_results.items():
                scope=reply['request']['members']
                if reply.get('origin')=='bound_native_readonly_tool' and set(scope)<=set(h['members']):
                    flat={};_flatten(reply['answer'],'query.'+qid+'.answer',flat)
                    for path,v in flat.items():facts['F'+str(len(facts)+1)]=dict(path=path,value=v,scope_members=deepcopy(scope),independent_evidence=False)
            hs.append(dict(**deepcopy(h),facts=facts,required_nodes=list(NODES),node_fact_refs=by_node))
        cards=catalogue();rules={rid:dict(title=r['title'],scientific_clause=r['scientific_clause'],gap=r['gap']) for rid,r in cards['rules'].items()}
        self.payload=dict(stage='review',hypotheses=hs,rules=rules,node_rules={k:v['rules'] for k,v in NODES.items()},scientific_policy=POLICY,query_results=deepcopy(self.query_results),
            output_contract=dict(reviews=[dict(hypothesis_id='H1',nodes=[dict(node_id='N4.signal',state='support|tension|unknown|not_applicable',scope_members=['actual member IDs'],fact_refs=['F1'],reason='具体测量意义')],lens_interpretation='preferred|plausible|weak|unresolved',route='arc|ring|multiple|compact|unresolved',witness_members=['one unit for arc/ring/compact; group for multiple'],competitor='lens_preferred|ordinary_preferred|unresolved',reason='方案支持反对和未知')],preferred_hypothesis='H1 or null',queries=[],new_hypotheses=[],instruction='Every registered hypothesis and all7 nodes required. support/tension requires actual numeric references covering its scope_members, not rule/state metadata. At most2 follow-up queries and at most1 new hypothesis, only if a genuine unanswered question matters. Single-structure witness must be one unit. No ABC yet.'))
        self.payload['output_requirements']=self.payload['output_contract'].pop('instruction')+' Allowed states support/tension/unknown/not_applicable. Interpretations preferred/plausible/weak/unresolved. Routes arc/ring/multiple/compact/unresolved. Competitor lens_preferred/ordinary_preferred/unresolved. Below is ONLY a syntactically valid example; replace its unknown states with the evidence-supported conclusions, do not copy them mechanically.'
        self.payload['output_contract']=dict(reviews=[dict(hypothesis_id=h['id'],nodes=[dict(node_id=n,state='unknown',scope_members=h['members'][:1],fact_refs=[h['node_fact_refs'][n][0]],reason='按实际数值作判断') for n in NODES],lens_interpretation='unresolved',route='unresolved',witness_members=h['members'][:1],competitor='unresolved',reason='解释实际支持反对和未知') for h in hs],preferred_hypothesis=hs[0]['id'] if hs else None,queries=[],new_hypotheses=[])
        _native_capabilities(self.payload,self.scene,self.native_context)
        return deepcopy(self.payload)

    def accept_review(self,answer,*,execute_queries=True):
        checks=validate_review(self.payload,answer)
        if len(answer['queries'])>2 or len(answer['new_hypotheses'])>1 or len(self.session.hypotheses)+len(answer['new_hypotheses'])>4:raise ValueError('Investigation branch/query budget')
        for q in answer['queries']:
            self.query(q) if execute_queries else self.validate_query(q)
        for h in answer['new_hypotheses']:self.session.register(h)
        self.review=deepcopy(answer);self.node_validation=checks;self.history.append(dict(kind='review',output=deepcopy(answer),validation=deepcopy(checks)))

    def snapshot(self):
        return dict(version=VERSION,facts_sha256=self.session.facts_sha256,hypotheses=deepcopy(list(self.session.hypotheses.values())),history=deepcopy(self.history),node_events=deepcopy(self.session.events),query_results=deepcopy(self.query_results),review=deepcopy(self.review),review_payload=deepcopy(self.payload),node_validation=deepcopy(self.node_validation))


def final_payload(snapshot,contract):
    review=snapshot['review'];preferred=review['preferred_hypothesis'] if review else None
    selected=next((r for r in review['reviews'] if r['hypothesis_id']==preferred),None) if review else None
    selected=deepcopy(selected)
    if selected:
        for n in selected['nodes']:n.update(deepcopy(snapshot.get('node_validation',{}).get(preferred,{}).get(n['node_id'],{})))
    h=next((h for h in snapshot['review_payload']['hypotheses'] if h['id']==preferred),None) if snapshot.get('review_payload') else None
    refs={f for n in selected['nodes'] for f in n['fact_refs']} if selected else set()
    facts={f:deepcopy(h['facts'][f]) for f in refs} if h else {}
    facts['CONTRACT']=dict(path='numeric_route_contract',value=deepcopy(contract))
    p=dict(stage='final',preferred_hypothesis=preferred,selected_review=deepcopy(selected),facts=facts,allowed_grades=contract['allowed_grades'],scientific_policy=POLICY,
        numerical_contract=deepcopy(contract),output_contract=dict(grade='A|B|C|null, must belong to allowed_grades',hypothesis_id=preferred,contract_id='copy contract_id',fact_refs=['CONTRACT','available factID'],reason='成套证据如何支持该等级，主要反对及限制',remaining_unknown=['具体仍缺的证据']))
    p['contract_id']='C'+digest(p)[:16]
    p['output_contract']=dict(grade=contract['allowed_grades'][0],hypothesis_id=preferred,contract_id=p['contract_id'],fact_refs=['CONTRACT'],reason='依据实际证据及数值条件解释等级',remaining_unknown=[])
    p['output_requirements']='Return ONLY these six keys. Choose grade from allowed_grades, including null when unresolved. Example is syntax only; provide your actual evidence-based reason and remaining_unknown, not the example text.'
    return p
