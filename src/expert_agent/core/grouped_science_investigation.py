"""Scientific-domain adapter for the existing bounded Investigation controller.

Facts are computed on exact candidate-image unions. Mandatory questions have
scope and applicability; missing fields never invalidate a whole structure.
"""
from copy import deepcopy
from itertools import combinations
import hashlib
import json
import re
import numpy as np
from .numeric_scene_contract import assert_blind
from .ordinary_case_selection import digest
from .integrated_investigation import validate_query, _reply_leaf
from ..vision.group_science_measurements import measure_group,measure_relation,mask_hash

RULES={
 'signal':dict(rule_ids=['R10','R34'],question='成员的真实范围是否有成片信号，而非少数异常像素？',
    check='同mask原图/前景/残差带符号通量、名义噪声、负响应及最大像素贡献；不把搜索后SNR视为无偏置信度。',
    use='足够可靠的信号支持使用此成员，不单独证明透镜；异常只削弱依赖该成员的方案。'),
 'shape':dict(rule_ids=['R12','R13','R15','R23','R27','R56'],question='实际形态是否提供弧、部分环或紧致像路线的依据？',
    check='角投影并集/空角、支持骨架、局部切向偏差与1/2PSF尺度变化、选区宽度/PSF。弧、环、多像是替代路线。',
    use='联合延展、弯曲、方向与分辨率比较；投影角不是连续发光长度，粗环亦可能是普通环/残留。无普适固定角度判A。'),
 'fragments':dict(rule_ids=['R20','R35'],question='这些碎片作为同一个候选像是否协调？',
    check='逐对实际间隔、端部走向/切口/短基线、两侧宽度；必要时查询间隙路径。',
    use='不填暗缺口，不把处理切口当物理断裂；不把相连/方向相似等同同源。无间隙信号只限制连续发光说法。'),
 'layout':dict(rule_ids=['R11','R16','R17','R18','R19','R22','R24','R25','R26'],question='几幅候选像的联合布局是否比各自单独更有说服力？',
    check='具体成员相对前景的位置、角间隔、距离/半径、可分辨程度；比较单弧＋无关邻源/碎片/多源替代。',
    use='允许不同亮度、半径和形状；只有位置不能确认同源。额外成员疑点只限制依赖它的联合解释。'),
 'colour':dict(rule_ids=['R28','R29','R30','R31','R32','R33'],question='可比较颜色是否支持或冲突于某一同源关系？',
    check='精确新孔径、同PSF、波段对齐、控制区前景拟合误差与共同倍率SED残差。',
    use='条件SED相近不认证同源；不同源组不作同源检验，对应源部分未知时只作条件张力。缺颜色不自动禁A。'),
 'reliability':dict(rule_ids=['R37','R40'],question='清楚形态在原图、残差、PSF和前景处理限制下能承担多强证据？',
    check='同范围原图环向控制对比、残差通量/原图混合、局部宽度、已有成功替代前景及固定边界对照。',
    use='原图被前景盖住不是自动B；残差清楚也非自动A。应定位该路线是否依赖尚未验证的减除或未分辨形态。'),
 'ordinary':dict(rule_ids=['R14','R41','R42','R43'],question='当前实际检验过的普通解释能否解释同一批观测？',
    check='本版已测圆对称环向控制背景/前景依赖；旋臂、内禀环、投影各写适用与未查项。',
    use='圆背景对照不能排除旋臂或内禀环。可以说透镜较有依据/普通较有依据/未区分；不得声称全部排除。')}

COMPETITOR_STATUS=dict(circular_background='measured_limited',spiral='not_tested',intrinsic_ring='not_tested',
                       projection='layout_only',subtraction_residual='dependence_only')


def _reject_unperformed_exclusions(value):
    """A narrow claim check, alongside typed statuses; not general NLP proof."""
    if isinstance(value,dict):
        for v in value.values():_reject_unperformed_exclusions(v)
    elif isinstance(value,list):
        for v in value:_reject_unperformed_exclusions(v)
    elif isinstance(value,str):
        for clause in re.split('[。；;，,]',value):
            if any(x in clause for x in ('旋臂','内禀环','普通环','投影','spiral','intrinsic ring')) and any(x in clause for x in ('排除','证伪','ruled out','excluded')):
                if not any(x in clause for x in ('不能','无法','未','不应','不宜','不足','难以','不可','尚无','not ','cannot','unresolved')):
                    raise ValueError('Untested ordinary competitor exclusion; keep typed not_tested/unresolved status')

PROMPT='''你是透镜数值证据调查者，复现专家视觉判断。只读匿名区域测量和科学规则，不看科学图，不输出ABC，也不要求物理质量拟合或光谱。
每套是假设，不是已确认的弧/像/源；像素连接不是同源。按七类问题逐一评估，程序给定适用范围；已测值即使未校准也可以形成有局限的科学支持/张力，不必全部unknown。
形态路线是替代关系，不要求同时有弧、环和多像。候选排名不是透镜概率，不要只按SNR或成员多选择。
具体数值属于同一组像素的相关描述，不重复投票。用fact_ids引用真实字段，理由写实际值及意义；不要编新值或把支持骨架长度说成发光长度。
scope_members只写这一判断实际依赖的原子ID。只否定受影响解释：紧致像关系不明不牵连独立单弧。原图含混、残差清楚应查前景/PSF依赖，不自动A/B。
普通解释节点写清已查与未查；没做旋臂/内禀环区别检验不能说排除。少颜色不是反对；条件颜色冲突须有对应/质量前提，不能直接认证物理异源。
可以提出有编号、有理由的新分法，但仅使用已观测原子且成员不重叠。通过new_scenarios追加，next_action=reconsider；后续程序重新测，不在文本里改变事实。
遇到能改变两套解释比较的具体疑问才请求工具，不能为了走流程重测已有数值。path只测请求路径；负谷不能填成发光，但不自动否定同一分段像。所有补测均须在updates引用返回的标量，说明哪套解释增强/减弱/未变及仍缺什么。
严格返回output_contract对应的JSON，不回显说明，不输出隐含思维过程。只输出简短科学结论、证据和未解问题。每条理由尽量60字；七节点每个都要，不适用如实写not_applicable；不要附加字段。
'''
PROMPT+='\n优先方案只是相对当前备选的有依据取舍，不要求证明物理同源、排尽普通解释或完成所有未来算子。可在列明关键疑点时选有条件优先方案。raw_radial环向控制只描述control_covered_fraction对应像素；若覆盖不全，负值不能作为未测大部区域或整幅像的反证。对applicable=false只能用not_applicable/unknown，不能支持或反对。没查路径时不许说间隙无信号。'


def _id(atoms):return 'I'+digest(sorted(atoms))[:10]


def check_query(q,packet,tools):
    if q.get('tool')!='candidate_batch':return validate_query(q,packet,tools)
    if set(q)!=set('id tool arguments question hypothesis_id target_members discriminates'.split()) or 'candidate_batch' not in tools:raise ValueError('Candidate revisit unavailable')
    if not isinstance(q['id'],str) or not re.fullmatch('Q[A-Za-z0-9]{1,30}',q['id']):raise ValueError('Bounded query ID required')
    hs={h['id']:h for h in packet['scenarios']};args=q['arguments']
    if q['hypothesis_id'] not in hs or not set(q['target_members'])<=set(hs[q['hypothesis_id']]['members']) or not q['question'] or not q['discriminates']:raise ValueError('Revisit needs specific scoped question')
    if set(args)!=set(('offset','count')) or type(args['offset']) is not int or args['offset']<0 or type(args['count']) is not int or not 1<=args['count']<=2:raise ValueError('Bounded candidate batch required')


def diversify(legacy,new,limit=4):
    """Budget policy, not a scientific cut: keep queue leaders and distinct roles."""
    chosen=[];seen=set()
    def add(row,why):
        key=tuple(sorted(tuple(sorted(a)) for a in row['images']))
        if key not in seen and len(chosen)<limit:
            seen.add(key);chosen.append(dict(id='H'+str(len(chosen)+1),images=[dict(atoms=list(a)) for a in key],reason=why))
    if legacy:add(legacy[0],'旧队列首位，保留原解释')
    if new:add(new[0],'整组评分首位，非科学确认')
    pool=legacy+new
    single=[r for r in pool if len(r['images'])==1]
    if single:add(max(single,key=lambda r:len(r['images'][0])),'与联合系统分开检查的完整单像/单弧路线')
    multi=[r for r in pool if len(r['images'])>1]
    # Prefer an unrepresented image-count/decomposition, then existing queue order.
    counts={len(c['images']) for c in chosen}
    for row in sorted(enumerate(multi),key=lambda v:(len(v[1]['images']) in counts,v[0])):
        add(row[1],'不同成员/分法的联合系统解释')
        if len(chosen)>=limit:break
    for row in pool:
        add(row,'候选池内另一种成员分法')
        if len(chosen)>=limit:break
    return chosen


class GroupedScienceAdapter:
    prompt=PROMPT
    def __init__(self,context,colour=None):
        self.context=context;self.colour=colour or {};self.groups={};self.relations={}

    def group(self,atoms):
        key=tuple(sorted(atoms))
        if key not in self.groups:
            mask=np.logical_or.reduce([self.context['masks'][a] for a in key])
            self.groups[key]=measure_group(mask,self.context)
        return self.groups[key]

    def relation(self,aa,bb):
        key=tuple(sorted((tuple(sorted(aa)),tuple(sorted(bb)))))
        if key not in self.relations:
            masks=[np.logical_or.reduce([self.context['masks'][a] for a in atoms]) for atoms in key]
            self.relations[key]=measure_relation(*masks,self.context)
        return self.relations[key]

    def build_packet(self,source,sid,registry):
        facts={};scenarios=[]
        def fact(fid,category,members,values):
            facts[fid]=dict(category=category,scope_members=sorted(members),values=deepcopy(values),
                dependency_key='same_native_exposure',independent_evidence_added=0)
            return fid
        for item in registry:
            if not isinstance(item,dict) or set(item)!={'id','images','reason'} or not isinstance(item['id'],str):raise ValueError('Hypothesis id/images/reason required')
            if not isinstance(item['images'],list) or not item['images']:raise ValueError('Observed images required')
            members=[];images=[];categories={key:[] for key in RULES}
            for image in item['images']:
                if set(image)!={'atoms'} or not isinstance(image['atoms'],list) or not image['atoms'] or any(a not in self.context['masks'] for a in image['atoms']):raise ValueError('Actual observed atoms required')
                atoms=image['atoms']
                if len(set(atoms))!=len(atoms) or set(atoms)&set(members):raise ValueError('Non-overlapping image membership required')
                members+=atoms;gid=_id(atoms);measured=self.group(atoms);images.append(dict(id=gid,atoms=sorted(atoms)))
                selected={
                    'signal':measured['signal'],
                    'shape':{k:v for k,v in measured['shape'].items() if k not in ('samples','limitation')},
                    'reliability':dict(visibility={k:v for k,v in measured['visibility'].items() if k!='rings'},foreground=measured['foreground'],
                        support_contacts=measured['footprint']['support_contacts']),
                    'ordinary':dict(visibility=measured['visibility']['raw_radial_excess_diagonal_snr'],**measured['ordinary'])}
                for category,values in selected.items():categories[category].append(fact(gid+':'+category,category,atoms,values))
                for a,b in combinations(sorted(atoms),2):
                    pair=self.relation([a],[b]);pair={k:v for k,v in pair.items() if k!='endpoint_pairs'}
                    endpoints=sorted(self.relation([a],[b])['endpoint_pairs'],key=lambda r:r['distance_px'])
                    pair['closest_endpoint_comparison']=endpoints[0] if endpoints else None
                    pair['member_radial_widths_psf']=[self.group([a])['shape']['radial_90_10_width_psf'],self.group([b])['shape']['radial_90_10_width_psf']]
                    pair['member_local_normal_widths_px']=[dict(member=i,quantiles_10_50_90=self.group([i])['shape']['local_normal_support_width_10_50_90_px']) for i in (a,b)]
                    fid='FRAG:'+digest([a,b])[:10];categories['fragments'].append(fact(fid,'fragments',[a,b],pair))
            for ia,ib in combinations(images,2):
                values=self.relation(ia['atoms'],ib['atoms']);values={k:v for k,v in values.items() if k!='endpoint_pairs'}
                fid='REL:'+digest([ia['id'],ib['id']])[:10]
                categories['layout'].append(fact(fid,'layout',ia['atoms']+ib['atoms'],values))
            # A missing or inapplicable question gets an explicit scoped status
            # fact, not a missing evidence table row or a whole-region veto.
            colour_facts=[]
            for ia,ib in combinations(images,2):
                key=tuple(sorted((tuple(ia['atoms']),tuple(ib['atoms']))))
                if key in self.colour:
                    colour_facts.append(fact('COL:'+digest(key)[:12],'colour',ia['atoms']+ib['atoms'],
                        dict(status='conditional_measurements',pair=self.colour[key],source_part_correspondence='not_established',colour_alone_confirms_same_source=False)))
            categories['colour']=colour_facts+[fact('COL:'+item['id']+':status','colour',members,
                dict(status='only_listed_pairs_measured' if colour_facts else 'not_measured_for_exact_apertures',source_part_correspondence='not_established'))]
            applicable=dict(signal=True,shape=True,fragments=any(len(i['atoms'])>1 for i in images),layout=len(images)>1,
                            colour=len(images)>1,reliability=True,ordinary=True)
            for category in RULES:
                if not categories[category]:categories[category]=[fact(item['id']+':'+category,category,members,dict(status='not_applicable' if not applicable[category] else 'missing_measurement'))]
            questions=[dict(id=k,applicable=applicable[k],fact_ids=v,**RULES[k]) for k,v in categories.items()]
            scenarios.append(dict(**deepcopy(item),members=sorted(members),measured_images=images,questions=questions,competitor_status=deepcopy(COMPETITOR_STATUS),
                                  fact_ids=list(dict.fromkeys(f for v in categories.values() for f in v))))
        packet=dict(scene_id=sid,source_digest=digest(source),scenarios=scenarios,facts=facts,
            measurements={a:dict(relative_xy=(np.argwhere(m)[:,::-1].mean(axis=0)-self.context['center']).tolist()) for a,m in self.context['masks'].items()},
            reference_context=dict(psf_fwhm_px=float(self.context['psf'])))
        assert_blind(packet);return packet

    def public_payload(self,packet,stage,registry,tools,replies,prior_claims):
        if stage!='assess':raise ValueError('Grouped adapter requires pre-generated candidates')
        node=dict(node_id='signal',state='support|tension|unknown|not_applicable',scope_members=['P1.S1'],fact_ids=['实际fact ID'],reason='实际值及其科学作用')
        contract=dict(reviews=[dict(hypothesis_id='H1',nodes=[node],interpretation='lens_preferred|ordinary_preferred|undecided',competitor_status=COMPETITOR_STATUS,
                                   key_doubts=['具体疑点及影响本解释的原因'],reason='联合解释与已查普通解释的比较')],
            comparisons=[dict(left='H1',right='H2',preference='left|right|undecided',fact_ids=['实际相关fact ID'],reason='比较依据')],
            preferred_hypothesis='H1 or null',queries=[],updates=[],new_scenarios=[],next_action='finish|query|reconsider',
            summary='整体比较及剩余关键问题',stop_reason='sufficient_diagnostic_record|tools_cannot_resolve|specific_question|budget_limit',ABC_status='not_executed')
        payload=dict(stage=stage,scene_id=packet['scene_id'],reference_context=packet['reference_context'],
            scenarios=packet['scenarios'],facts=packet['facts'],all_observed_members=packet['measurements'],query_replies=deepcopy(replies),
            tool_capabilities=dict(available=tools,arguments=dict(
                aperture_contrast={'relative_xy':'[x,y]'},local_profile={'relative_xy':'[x,y]','direction_xy':'[dx,dy]'},
                measure_path={'vertices':'[{x,y},...] 2-16 points'},boundary_comparison={'method':'fixed|original','relative_xy':'[x,y]','radius_px':'1-2 PSF'})),
            query_format=dict(id='Q1',tool='measure_path',arguments=dict(vertices=[dict(x=0.,y=0.),dict(x=1.,y=1.)]),
                question='具体可改变判断的问题',hypothesis_id='H1',target_members=['原子ID'],discriminates='影响哪项判断'),
            candidate_revisit=dict(tool='candidate_batch',arguments=dict(offset=0,count=2),
                use='有具体分法/遗漏问题时可读取未显示候选。返回只含已有观测成员的提案，需new_scenarios登记并重新评七问题，不自动成立。'),
            update_format=dict(query_id='Q1',hypothesis_id='H1',result_refs=['Q1.answer.minimum_residual_contrast'],change='实测后变化与残余未知'),
            new_scenario_format=dict(id='H5',images=[dict(atoms=['实际原子ID'])],reason='引用已有事实提出改变理由'),
            output_contract=contract,output_requirements='reviews逐方案，每套恰好七nodes；competitor_status继承程序状态，未查项不可改成排除。comparisons覆盖每个无序方案对并引用该两套相关fact_ids；更新必须覆盖所有reply。preferred_hypothesis可null但不能凭rank。无新方案用[]，无补测用[]。',
            response_schema=dict(type='object'),ABC_status='not_executed')
        assert_blind(payload);return payload

    def validate_assessment(self,o,packet,replies,tools,prior_claims=()):
        fields='reviews comparisons preferred_hypothesis queries updates new_scenarios next_action summary stop_reason ABC_status'.split()
        if not isinstance(o,dict) or set(o)!=set(fields):raise ValueError('Return only required grouped assessment fields')
        assert_blind(o)
        _reject_unperformed_exclusions(o)
        if o['ABC_status']!='not_executed' or o['next_action'] not in ('query','reconsider','finish'):raise ValueError('Diagnostic action required')
        hs={h['id']:h for h in packet['scenarios']}
        if len(o['reviews'])!=len(hs) or {r.get('hypothesis_id') for r in o['reviews']}!=set(hs):raise ValueError('Every hypothesis needs review')
        claims=list(deepcopy(prior_claims))
        for r in o['reviews']:
            if set(r)!=set('hypothesis_id nodes interpretation competitor_status key_doubts reason'.split()):raise ValueError('Review fields mismatch')
            h=hs[r['hypothesis_id']];questions={n['id']:n for n in h['questions']}
            if r['competitor_status']!=h['competitor_status']:raise ValueError('Untested competitor statuses cannot be promoted')
            if len(r['nodes'])!=7 or {n.get('node_id') for n in r['nodes']}!=set(RULES):raise ValueError('All seven mandatory scientific checks required')
            if r['interpretation'] not in ('lens_preferred','ordinary_preferred','undecided'):raise ValueError('Bounded scientific interpretation required')
            for n in r['nodes']:
                if set(n)!=set('node_id state scope_members fact_ids reason'.split()):raise ValueError('Node fields mismatch')
                q=questions[n['node_id']];scope=set(n['scope_members']);refs=n['fact_ids']
                if not scope or not scope<=set(h['members']) or len(scope)!=len(n['scope_members']):raise ValueError('Exact hypothesis scope required')
                if n['state'] not in ('support','tension','unknown','not_applicable'):raise ValueError('Scientific node state required')
                if (not q['applicable'] and n['state'] not in ('unknown','not_applicable')) or (q['applicable'] and n['state']=='not_applicable'):
                    raise ValueError(h['id']+'/'+n['node_id']+': use program applicability; applicable='+str(q['applicable']))
                if not refs or not set(refs)<=set(q['fact_ids']):raise ValueError('Cite this question actual facts')
                if not isinstance(n['reason'],str) or not n['reason'].strip():raise ValueError('Specific scientific reason required')
                if n['state'] in ('support','tension'):
                    covered=set()
                    for fid in refs:
                        f=packet['facts'][fid]
                        if not set(f['scope_members'])<=scope:raise ValueError('Evidence exceeds stated scope')
                        def numbers(v):
                            if type(v) in (int,float):return True
                            if isinstance(v,dict):return any(numbers(x) for x in v.values())
                            if isinstance(v,list):return any(numbers(x) for x in v)
                            return False
                        if numbers(f['values']):covered|=set(f['scope_members'])
                    if not scope<=covered:raise ValueError('Support/tension needs actual numeric facts for scoped members')
                claims.append(dict(id='C'+str(len(claims)+1),hypothesis_id=h['id'],**deepcopy(n),
                    validated_state=n['state'] if q['applicable'] else 'not_applicable'))
        pairs={tuple(sorted((a,b))) for a,b in combinations(hs,2)}
        if len(o['comparisons'])!=len(pairs) or {tuple(sorted((c.get('left'),c.get('right')))) for c in o['comparisons']}!=pairs:raise ValueError('Every unordered hypothesis pair needs comparison')
        for c in o['comparisons']:
            if set(c)!=set('left right preference fact_ids reason'.split()) or c['preference'] not in ('left','right','undecided') or not c['reason']:raise ValueError('Cited scientific comparison required')
            if not c['fact_ids'] or not set(c['fact_ids'])<=set(hs[c['left']]['fact_ids']+hs[c['right']]['fact_ids']):raise ValueError('Comparison needs actual facts in these hypotheses')
        if o['preferred_hypothesis'] is not None and o['preferred_hypothesis'] not in hs:raise ValueError('Unknown preferred hypothesis')
        if len(o['updates'])!=len(replies) or {u.get('query_id') for u in o['updates']}!=set(replies):raise ValueError('Every actual reply needs update')
        for u in o['updates']:
            if set(u)!=set('query_id hypothesis_id result_refs change'.split()) or u['hypothesis_id']!=replies[u['query_id']]['request']['hypothesis_id'] or not u['result_refs'] or not u['change']:raise ValueError('Specific affected hypothesis and update required')
            for ref in u['result_refs']:
                if not ref.startswith(u['query_id']+'.answer.'):raise ValueError('Update must cite this exact query reply')
                _reply_leaf(replies,ref)
        if len(o['queries'])>2:raise ValueError('At most two queries per call')
        query_ids=[q.get('id') for q in o['queries']]
        if len(set(query_ids))!=len(query_ids) or set(query_ids)&set(replies):raise ValueError('Query IDs append-only; no query result overwrite')
        for q in o['queries']:check_query(q,packet,tools)
        if o['next_action']=='query' and not o['queries']:raise ValueError('Query action needs requests')
        if o['next_action']!='query' and o['queries']:raise ValueError('Queries require query action')
        if o['new_scenarios'] and (o['next_action']!='reconsider' or o['queries']):raise ValueError('New hypotheses require reconsider without query')
        if o['next_action']=='reconsider' and not o['new_scenarios']:raise ValueError('Reconsider requires changed hypothesis')
        self.build_packet({},packet['scene_id'],list(o['new_scenarios']))
        return dict(claims=claims)


class GroupedScienceBroker:
    """Adapter to the already bound native tools; new controller not introduced."""
    def __init__(self,native,tools_enabled=True,candidates=()):
        from ..tools.native_boundary_context import NATIVE_TOOLS
        self.native=native;self.tools=list(NATIVE_TOOLS)+['candidate_batch'] if tools_enabled else []
        self.candidates=deepcopy(list(candidates));self.candidate_cache={}
        self.request_ids=set()
        units=[dict(id=i,footprint_sha256=r['footprint_sha256'],centroid_relative_xy=r['centroid_relative_xy'],native_boundary_region_id=i) for i,r in native.regions.items()]
        self.scene=dict(units=units,psf_width_px=native.psf,native_boundary_context_digest=native.context_digest)
        self.requests=[];self.full_replies={}

    def execute(self,q,packet):
        check_query(q,packet,self.tools)
        if q['id'] in self.request_ids:raise ValueError('Query ID already executed')
        if q['tool']=='candidate_batch':
            present={tuple(sorted(tuple(sorted(i['atoms'])) for i in h['images'])) for h in packet['scenarios']}
            unseen=[];seen=set()
            for row in self.candidates:
                key=tuple(sorted(tuple(sorted(a)) for a in row['images']))
                if key not in present and key not in seen:unseen.append(row);seen.add(key)
            offset=q['arguments']['offset'];count=q['arguments']['count'];rows=unseen[offset:offset+count]
            key=digest(dict(context=self.native.context_digest,present=sorted(present),arguments=q['arguments']))
            hit=key in self.candidate_cache
            answer=dict(status='candidate_batch',remaining_candidates=len(unseen),offset=offset,
                candidates=[dict(images=[dict(atoms=list(a)) for a in row['images']],proposal_priority=row['ranking_score']) for row in rows],
                explanation='Existing proposals, not measurements or scientific confirmations')
            self.candidate_cache[key]=deepcopy(answer);self.request_ids.add(q['id']);self.requests.append(deepcopy(q))
            return dict(request=deepcopy(q),answer=answer,cache_hit=hit,cache_key=key,
                origin='retained_candidate_queue',new_native_measurements=0,independent_evidence_added=0)
        request=dict(id=q['id'],tool=q['tool'],arguments=q['arguments'],members=q['target_members'],question=q['question'],rule_id='R20')
        answer=self.native.execute(self.scene,request)
        self.request_ids.add(q['id'])
        self.requests.append(deepcopy(q))
        self.full_replies[q['id']]=deepcopy(self.native.cache[answer['cache_key']])
        return dict(request=deepcopy(q),answer=answer['answer'],cache_hit=answer['cache_hit'],cache_key=answer['cache_key'],
                    origin=answer['origin'],new_native_measurements=answer['new_pixel_measurements'],independent_evidence_added=0)
