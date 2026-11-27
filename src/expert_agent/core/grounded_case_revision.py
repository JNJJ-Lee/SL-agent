"""Program-rendered numerical evidence with separately validated model opinions.

This is a grounded presentation/feedback layer, not new photometry, a calibrated
scientific decision engine or proof that free-text reasoning is correct.
"""
from copy import deepcopy
from itertools import combinations
import json
import re

from .llm_client import DeepSeekClient,LLMServiceError
from .numeric_node_runtime import ScriptedNodeClient
from .numeric_scene_contract import assert_blind
from .numeric_node_workflow import _bounded_structure
from .ordinary_case_selection import digest


REVISION_PROMPT='''你正在回访自己对一个匿名候选的解释。程序已指出真实数字表述错误。
只用所给证据卡与原解释，不看图、不查外部知识、不输出ABC。
所有数字由程序按固定定义显示：自由文本不要写数字、比例、角度、阈值，不重算或改写卡片数值。
中文数词、罗马数字等也不要用于量值描述；避免一个、两个等数词，改用主区域、其余区域、联合方案、同源或多源等称呼。
你负责成员解释、证据作用和逐对比较。只引用fact_id，程序会将卡片事实自动插入可读结果。
局部Hessian剖面的宽度比不是源轴比，不能以此宣称整体形态清晰或显著。剖面卡只许description/limitation；颜色未建立只许limitation。
所有同曝光量相关，不能多票；名义SNR不是前景/协方差校准。采样跨度不是连续弧。没有物理拟合不自动否决视觉判断。
每个解释都写具体局限；每一对解释必须说明更倾向哪一个及依据，或确实缺哪条区别信息，不能只重复同一段未知清单。
不要硬选胜者，不得宣称已排除竞争者或确认同源。现有缓存已完整提供，不申请重复查询；本次没有新测量工具。
返回单个JSON，严格遵循output_contract，语言中文，短句。对所有program_feedback给出corrections回应。
这是收到程序反馈后的同例纠错回访，不是独立泛化验证。'''


def _fmt(value):
    return '不可得' if value is None else format(value,'.6g') if isinstance(value,(int,float)) else str(value)


def build_cards(packet):
    cards={}
    names={'ordinary_neighbours_or_projection':'普通邻源或投影',
           'intrinsic_galaxy_structure':'星系自身结构','foreground_or_measurement_bias':'前景或测法偏差'}
    for fid,f in packet['facts'].items():
        v=f['values'];kind=f['kind'];roles=['description','limitation']
        if kind=='sample_position':
            text=f'采样位置：距固定光参考中心 {_fmt(v["radius_px"])} 原像素；方位 {_fmt(v["angle_deg"])} 度。不是物理源中心。'
        elif kind=='same_aperture_view_comparison':
            a=v['aperture'];roles=['description','concern','limitation']
            text=(f'同孔径原图局部对比 {_fmt(a.get("raw_contrast"))}，残差局部对比 {_fmt(a.get("residual_contrast"))}，'
                  f'名义残差SNR {_fmt(a.get("nominal_residual_snr"))}；符号变化 {v["sign_changed"]}。'
                  '同曝光相关视图，不单独证明真实源或透镜。')
        elif kind=='cached_local_profile_descriptors':
            text=(f'局部Hessian剖面：残差法向观测宽度 {_fmt(v["normal"].get("residual_observed_width_px"))} 原像素；'
                  f'残差切向观测宽度 {_fmt(v["tangent"].get("residual_observed_width_px"))} 原像素；'
                  f'切向宽度/法向宽度 {_fmt(v["residual_axis_width_ratio"])}；'
                  f'局部轴与光中心圆周方向夹角 {_fmt(v["hessian_axis_to_light_azimuth_deg"])} 度。'
                  '仅描述局部剖面，不是源长短轴比、整体弧形态或统计显著性。')
        elif kind=='hypothesis_sample_geometry':
            roles=['description','qualitative_support','concern','limitation']
            text=(f'所选采样半径 {_fmt(v["minimum_sample_radius_px"])}—{_fmt(v["maximum_sample_radius_px"])} 原像素；'
                  f'采样包围跨度 {_fmt(v["sample_enclosing_span_deg"])} 度。连续弧覆盖未建立，物理像数未知。')
        elif kind=='cached_colour_applicability':
            roles=['limitation'];text='已有局部波段记录；源相关颜色适用性未建立。不能据此判断同源颜色相容或冲突。'
        elif kind=='declared_source_group':
            text=f'已声明源分区 {v["partition_id"]} 中包含 {len(v["declared_members"])} 个采样位置；仅是假设，不是物理源确认。'
        elif kind=='alternative_comparison_frontier':
            roles=['limitation'];text=f'竞争解释：{names[v["name"]]}。区别检验尚未执行，未被排除。'
        else:raise ValueError('Unsupported grounded fact kind')
        cards[fid]=dict(kind=kind,scope_members=deepcopy(f['scope_members']),hypothesis_id=f['hypothesis_id'],
            rendered=text,allowed_roles=roles,source_refs=deepcopy(f['source_refs']),
            value_digest=digest(v),scientific_scope_verified=False)
    return cards


def _keys(obj,keys):
    if not isinstance(obj,dict) or set(obj)!=set(keys.split()):raise ValueError('Unexpected grounded revision fields')


def _count_phrases(count,nouns):
    digits='零一二三四五六七八九'
    if count<10:cn=digits[count]
    elif count<20:cn='十'+(digits[count%10] if count%10 else '')
    elif count<100:cn=digits[count//10]+'十'+(digits[count%10] if count%10 else '')
    else:cn=str(count)
    forms={str(count),cn}|({'两'} if count==2 else set())
    return {form+noun for form in forms for noun in nouns}


def _text(value,identifiers,verified_counts=()):
    if not isinstance(value,str) or not value.strip() or len(value)>1800:raise ValueError('Bounded qualitative text required')
    masked=value
    for identifier in sorted(identifiers,key=len,reverse=True):
        masked=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(identifier)+r'(?![A-Za-z0-9_])','',masked)
    for phrase in sorted(verified_counts,key=len,reverse=True):masked=masked.replace(phrase,'')
    # These lexical words express identity/transitions, not measurement values.
    # Numeric characters elsewhere include Chinese/Roman/superscript forms.
    for word in ('另一方面','一方面','不一致','进一步','同一','统一','单一','唯一','一致','一起','一样','一旦','另一','一并','一概','一味','一律','一贯','一些','一定','一切','两者','半径','半高宽','半轴','半宽','参考','参照','参与'):
        masked=masked.replace(word,'')
    if any(ch.isnumeric() or ch in '两俩半' for ch in masked):
        raise ValueError('Numbers must be rendered by the program, not model prose')
    if '://' in value or '![' in value:raise ValueError('Use supplied fact IDs, not external links')


def _positive_phrase(text,term):
    for match in re.finditer(re.escape(term),text):
        prefix=re.split(r'[，。；;!?！？]',text[:match.start()])[-1]
        if not any(negation in prefix for negation in ('不','未','无法','缺乏','并非','难以')):return True
    return False


def validate_revision(output,packet,cards,issues,active_ids=None):
    _bounded_structure(output);assert_blind(output)
    _keys(output,'hypotheses pairwise corrections stopping summary ABC_status')
    registry={p['id']:p for p in packet['proposals']};active=set(active_ids or registry)
    identifiers=set(registry)|{m for p in registry.values() for m in p['members']}|{i['id'] for i in issues}
    identifiers|={part['id'] for p in registry.values() for part in p['source_partitions']}
    count_nouns=('个提案','套方案','个方案','种解释','套解释','个解释','套候选组合','个候选组合')
    global_counts=_count_phrases(len(active),count_nouns)
    if output['ABC_status']!='not_executed':raise ValueError('ABC disabled')
    _text(output['summary'],identifiers,global_counts)
    if not isinstance(output['hypotheses'],list) or len(output['hypotheses'])!=len(active):raise ValueError('All active hypotheses need review')
    seen=set()
    def cite(fid,hids):
        if not isinstance(fid,str) or fid not in cards:raise ValueError('Unknown grounded fact')
        c=cards[fid];members={m for hid in hids for m in registry[hid]['members']}
        if not set(c['scope_members'])<=members or c['hypothesis_id'] not in (None,*hids):raise ValueError('Cross-hypothesis grounded fact')
    for row in output['hypotheses']:
        _keys(row,'hypothesis_id evidence limitations');hid=row['hypothesis_id']
        if hid not in active or hid in seen:raise ValueError('Unregistered/repeated hypothesis')
        seen.add(hid)
        counts=(global_counts|_count_phrases(len(registry[hid]['source_partitions']),
            ('种源分区','套源分区','个源分区','种分区方案'))|
            _count_phrases(len(registry[hid]['members']),('个采样点','个采样位置','处采样位置')))
        if not isinstance(row['evidence'],list) or not 1<=len(row['evidence'])<=3:raise ValueError('One to three scoped evidence cards required')
        for e in row['evidence']:
            _keys(e,'fact_id role interpretation');cite(e['fact_id'],[hid])
            if e['role'] not in cards[e['fact_id']]['allowed_roles']:raise ValueError('Evidence role exceeds measurement applicability')
            _text(e['interpretation'],identifiers,counts)
            # Limited wording check, not complete semantic adjudication.
            if cards[e['fact_id']]['kind']=='cached_local_profile_descriptors' and any(
                _positive_phrase(e['interpretation'],term) for term in ('延展明显','形态清晰','形态显著','强透镜证据','可靠源形态')):
                raise ValueError('Local profiles cannot certify whole-source morphology')
        if not isinstance(row['limitations'],list) or not 1<=len(row['limitations'])<=4:raise ValueError('Specific limitations required')
        for limit in row['limitations']:_text(limit,identifiers,counts)
    expected={frozenset(pair) for pair in combinations(active,2)};pairs=set()
    if not isinstance(output['pairwise'],list) or len(output['pairwise'])!=len(expected):raise ValueError('Every pair must be compared')
    for row in output['pairwise']:
        _keys(row,'a b verdict fact_ids reason');a,b=row['a'],row['b'];key=frozenset((a,b))
        if key not in expected or key in pairs or a==b:raise ValueError('Invalid/repeated comparison pair')
        pairs.add(key)
        if row['verdict'] not in ('prefer_a','prefer_b','not_distinguished'):raise ValueError('Invalid pairwise opinion')
        if not isinstance(row['fact_ids'],list) or not 1<=len(row['fact_ids'])<=4:raise ValueError('Pairwise evidence required')
        for fid in row['fact_ids']:cite(fid,[a,b])
        _text(row['reason'],identifiers,global_counts|_count_phrases(2,count_nouns))
    if not isinstance(output['corrections'],list):raise ValueError('Correction responses required')
    corrected=set()
    for row in output['corrections']:
        _keys(row,'issue_id acknowledgement');iid=row['issue_id']
        if iid not in {i['id'] for i in issues} or iid in corrected:raise ValueError('Unknown/repeated correction')
        corrected.add(iid);_text(row['acknowledgement'],identifiers)
    if corrected!={i['id'] for i in issues}:raise ValueError('All program feedback needs a response')
    _keys(output['stopping'],'reason missing_information');_text(output['stopping']['reason'],identifiers)
    missing=output['stopping']['missing_information']
    if not isinstance(missing,list) or not 1<=len(missing)<=4:raise ValueError('Discriminating information gap required')
    for value in missing:_text(value,identifiers)
    return dict(valid=True,measurement_values_in_program_cards=True,explicit_graph_counts_checked=True,all_pairs_addressed=True,
                scientific_claims_verified=False,ABC_executed=False)


def revision_payload(packet,previous,issues,cards):
    active=[p['id'] for p in previous.get('registered_model_proposals',packet['proposals'])]
    selected={fid:{k:deepcopy(c[k]) for k in ('kind','scope_members','hypothesis_id','rendered','allowed_roles')}
              for fid,c in cards.items() if c['hypothesis_id'] is None or c['hypothesis_id'] in active}
    payload=dict(stage='grounded_revision',scene_id=packet['scene_id'],source_digest=packet['source_digest'],
        active_hypotheses=[p for p in packet['proposals'] if p['id'] in active],cards=selected,
        retained_measurements=sum(c['kind']=='sample_position' for c in cards.values()),
        previous_comparison=deepcopy(previous.get('final_comparison',{})),program_feedback=deepcopy(issues),
        no_new_measurement_tools=True,ABC_status='not_executed',
        output_contract=dict(required_fields=['hypotheses','pairwise','corrections','stopping','summary','ABC_status'],
            hypotheses='One per active ID: hypothesis_id,evidence,limitations. evidence at most3: fact_id,role,interpretation. role must be from card allowed_roles; qualitative prose no numeric literals.',
            pairwise='Exactly one per unordered pair of active IDs: a,b,verdict (prefer_a|prefer_b|not_distinguished),fact_ids,reason. Opinion is qualitative, not calibrated grade.',
            corrections='One per feedback issue: issue_id,acknowledgement. Do not recopy erroneous or correct numbers; program displays them.',
            stopping='Exact reason,missing_information (one to four specific missing discriminators). No external lookup or new query.',
            summary='Short qualitative summary. Do not manufacture a best system, physical identity, exclusion or grade.'))
    assert_blind(payload)
    return payload


def render_case(output,packet,cards,issues=None):
    labels={'description':'描述','qualitative_support':'定性支持意见','concern':'疑点','limitation':'限制'}
    lines=['# 014例：真实模型纠错回访','',
        '程序给出的事实与模型解释分开显示。收到明确反馈后的同例回访，不代表泛化准确率或已能评级。','']
    undecided=sum(p['verdict']=='not_distinguished' for p in output['pairwise'])
    lines += ['## 先看这几句','',
        f'这次比较了 {len(output["hypotheses"])} 套候选解释，逐对作了 {len(output["pairwise"])} 次比较，其中 {undecided} 对暂不能区分。',
        output['summary'],
        f'模型已逐项回应 {len(output["corrections"])} 个程序反馈问题；原始错误、回访回复和核对依据都保留。',
        '这里没有新ABC。暂不能区分，也不等于判定不是透镜。','',
        '<details>','<summary>展开观测依据、逐对比较和纠错记录</summary>','']
    registry={p['id']:p for p in packet['proposals']}
    primary=set(registry.get('H1',{}).get('members',[]))
    all_members={m for c in cards.values() if c['kind']=='sample_position' for m in c['scope_members']}
    def label(hid):
        ms=set(registry[hid]['members'])
        scope=('主要区域' if ms==primary else '其余观测区域' if ms==all_members-primary else
               '所有位置联合' if ms==all_members else '模型选择的局部组合')
        return hid+'（'+scope+'）'
    for row in output['hypotheses']:
        hid=row['hypothesis_id'];members=next(p['members'] for p in packet['proposals'] if p['id']==hid)
        lines += [f'## {label(hid)}：{len(members)}个采样位置的候选组合','']
        for e in row['evidence']:
            lines += [f'- 程序给出的事实（{e["fact_id"]}）：{cards[e["fact_id"]]["rendered"]}',
                      f'  模型{labels[e["role"]]}：{e["interpretation"]}']
        lines += ['','仍缺：'+'；'.join(row['limitations']),'']
    lines += ['## 方案之间实际怎样比较','']
    for pair in output['pairwise']:
        verdict=('暂不能区分' if pair['verdict']=='not_distinguished' else '定性更倾向'+(pair['a'] if pair['verdict']=='prefer_a' else pair['b']))
        lines.append(f'- {label(pair["a"])} 与 {label(pair["b"])}：{verdict}。{pair["reason"]}')
        lines.append('  比较依据：'+'；'.join(fid+'：'+cards[fid]['rendered'] for fid in pair['fact_ids']))
    if output['corrections']:
        lines += ['','## 这次纠正了什么','']
        issue_map={i['id']:i for i in issues or []}
        for correction in output['corrections']:
            issue=issue_map.get(correction['issue_id'],{})
            lines.append('- '+correction['issue_id']+'：'+correction['acknowledgement'])
            for fid in issue.get('fact_ids',[]):lines.append('  程序核对（'+fid+'）：'+cards[fid]['rendered'])
    stop_text={'no_useful_available_query':'本轮只开放已完整提供的颜色缓存；重复读取不能增加区别信息，因此停止本次调查。'}.get(
        output['stopping']['reason'],output['stopping']['reason'])
    lines += ['','## 本次收口','',output['summary'],stop_text,
              '仍需：'+'；'.join(output['stopping']['missing_information']),
              '','没有新测量，没有新ABC；全部原观测和原始错误记录保留。','','</details>']
    return '\n'.join(lines)+'\n'


def perform_revision(packet,previous,issues,client,live=False):
    """One request only, including all errors; no repair or transport retry."""
    cards=build_cards(packet);payload=revision_payload(packet,previous,issues,cards)
    active=[p['id'] for p in previous.get('registered_model_proposals',packet['proposals'])]
    allowed=type(client) is (DeepSeekClient if live else ScriptedNodeClient)
    before=getattr(client,'calls',0);raw=None;output=None;metadata={};validation=None
    status='client_not_allowed';error=None
    if allowed:
        wire=dict(messages=[dict(role='system',content=REVISION_PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
        if len(json.dumps(wire,ensure_ascii=False).encode())+1024>256000:
            status='input_too_large'
        else:
            try:
                raw,metadata=client.complete(REVISION_PROMPT,deepcopy(payload))
                if not isinstance(raw,str) or len(raw)>120000:raise ValueError('Bounded revision JSON required')
                output=json.loads(raw,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite output')))
                validation=validate_revision(output,packet,cards,issues,active)
                status='completed'
            except LLMServiceError as exc:
                status='transport_failed';error=dict(code=str(exc),metadata=exc.metadata)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError) as exc:
                status='validation_failed';error=dict(kind=type(exc).__name__,detail=str(exc)[:200])
    return dict(schema='grounded_case_revision_v1',status=status,input=payload,prompt_digest=digest(REVISION_PROMPT),
        origin='real_provider' if live else 'offline_test_fixture',cards=cards,packet=deepcopy(packet),
        output=output,validation=validation,raw_response=raw,metadata=metadata,error=error,
        actual_model_calls=max(0,getattr(client,'calls',0)-before) if live and allowed else 0,
        new_measurements=0,ABC_status='not_executed',scientific_claims_verified=False)
