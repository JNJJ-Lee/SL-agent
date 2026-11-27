"""Terminal LLM synthesis of THIS investigation, followed by numeric auditing.

Not a second classifier on the original feature table. Accepted representation
means necessary evidence constraints passed; scientific agreement/calibration
are separately evaluated. No default C when analysis or evidence is missing.
"""
from copy import deepcopy
import json
import math
from .scientific_decision_handbook import decision_handbook,bind_handbook
from .numeric_scene_contract import assert_blind
from .llm_client import LLMServiceError,DeepSeekClient

VERSION='investigation_terminal_rating_20261103_v1'
MORPH_CARDS={'D04','D05','D06','D07','D08','D09'}
STATES={'strong_support','support','weak_or_equivocal','tension','unknown'}
ROUTES={'single_arc','segmented_ring','arc_counter','fold_cusp','distributed_multiple','radial','mixed','not_established'}
FIELDS={'proposed_rating','hypothesis_id','route','basis','critical_issues','ordinary_comparison','why_rating','why_not_adjacent','remaining_unknowns'}
OPTIONAL_FIELDS={'primary_image_ids','reviewed_concerns'}
CARD_CATEGORIES={
 'D01':{'signal','reliability'},'D02':{'fragments','shape'},'D03':{'fragments','shape','reliability'},
 'D04':{'shape','reliability'},'D05':{'shape','ordinary','reliability'},
 'D06':{'layout','shape','colour','reliability'},'D07':{'layout','shape','colour','fragments'},
 'D08':{'layout','shape','colour'},'D09':{'shape','layout','reliability'},'D10':{'colour'},
 'D11':{'reliability','shape'},'D12':{'ordinary','layout','shape','reliability'},
 'D13':{'layout','shape','fragments','colour','ordinary','reliability'},'D14':{'reliability','fragments'},
 'D15':{'shape','layout','ordinary','reliability'},
}

PROMPT='''现在执行同一次对象分析的最后综合评级，不重新独立分类原始特征表。读取已完成的调查、各套解释、真实补测和科学判断手册，按D15提出一个有依据的ABC建议。
主路线可以是单弧、环、多像或适用混合构型；不是所有条件都要同时通过。先明确哪套解释承载主要支持，再说明关键疑点真正影响什么。额外成员未知不能拖低独立有力主弧。
A是清楚可靠的主要透镜特征和有力解释；B已有具体透镜支持，但实际关键疑点限制主要解释；C仍有类似特征，但说服力不足或实际普通解释有竞争力。C不是非透镜认证，不因未达A/B或缺数据自动C。技术失败/无可查证证据用unresolved，不发明等级。
颜色缺失、缺光谱/物理拟合、原图被盖住或结构宽，均不能单独定B。只有数值高、圆拟合好或排布规整也不单独定A。普通环未查清不等于强竞争；不得编造未测旋臂或排除故事。多参数拟合RMS更小本身不证明其解释更优。
使用给出的实际fact_id与quantity叶路径，basis每条绑定实际成员和D01-D15卡。observed由程序按路径回填，不要手抄数值，不返回observed。reason写实际科学作用。strong_support是待校准的定性判断，不是物理概率。
A需至少一条D04-D09主要形态/构型strong_support，及实际信号支持，无未解决的limits_primary问题。B需实际形态/构型support及limits_primary问题。C需具体weak_or_equivocal的形态依据，或同观测有依据的可比普通解释。不能为了过校验添加无依据理由。
primary_image_ids写本次主要判断真正依赖的已测候选像ID；可以在含额外成员的H1内只选择已有主弧，不能凭空改变成员。recorded_concerns是本次调查已经提出的张力；影响主要像的每条都必须在reviewed_concerns明确处理：limits_primary、does_not_limit_primary或resolved及实际依据，不能在最终评级悄悄消失。resolved需引用新的实际证据；未解决但不影响主要路线可说明不依赖理由，不要求自动降级。
如果调查提供image_reviews，先比较各幅像的独立支持，再决定主路线；不得仅因为某成员出现在多个候选中就认定它为主弧。普通解释尚未排除只是未知，不能单凭此声称有实际竞争；没有保存另一前景拟合也不是实测形态不稳定。须写出同一观测上的具体对照支持，而不是把工具缺失换成反对证据。
同一批主要像素上的某个次要说法（如整圈连续发光）可以不影响主要分段弧路线，用critical_issues.impact=not_decisive_for_primary说明；optional_only只用于主要路线之外的额外成员。引用quantity从scalar_path_catalogue复制真实路径，不能把嵌套字段名字写成不存在的顶层量。几何端点未测连接信号，不是已测到无信号。
严格仅返回output_contract所列键的单个JSON；不用type、ABC_status或额外长文。最多6条basis、3条critical_issues。当前边界尚未最终校准，程序会标为暂定，不要求你假装已物理确认。'''


def scalar(facts,fid,quantity):
    if fid not in facts or not isinstance(quantity,str):raise ValueError('Actual fact and scalar path required')
    value=facts[fid]['values']
    try:
        for bit in quantity.split('.'):
            value=value[int(bit)] if isinstance(value,list) else value[bit]
    except (KeyError,IndexError,TypeError,ValueError):raise ValueError('Measurement leaf does not exist') from None
    if isinstance(value,(dict,list)):raise ValueError('Scalar measurement required')
    return value


def recorded_concerns(assessment,packet):
    result=[]
    if not assessment:return result
    for review in assessment['reviews']:
        for node in review['nodes']:
            if node['state']!='tension':continue
            refs=[f for f in node['fact_ids'] if f in packet['facts']]
            result.append(dict(id=review['hypothesis_id']+':'+node['node_id'],
                hypothesis_id=review['hypothesis_id'],node_id=node['node_id'],fact_ids=refs,
                members=sorted({a for f in refs for a in packet['facts'][f]['scope_members']}),reason=node['reason']))
    return result


def numeric_paths(value,prefix=''):
    result=[]
    if isinstance(value,dict):
        for key,v in value.items():result.extend(numeric_paths(v,prefix+'.'+key if prefix else key))
    elif isinstance(value,list):
        for i,v in enumerate(value):result.extend(numeric_paths(v,prefix+'.'+str(i)))
    elif type(value) in (int,float) or value is None:result.append(prefix)
    return result


def rating_payload(investigation):
    if investigation['status']!='completed' or investigation.get('final_assessment') is None:
        raise ValueError('Only a completed actual investigation can enter rating; keep failures separate')
    p=investigation['packet']
    contract=dict(proposed_rating='A|B|C|unresolved',hypothesis_id='actual H ID or null',route='single_arc|segmented_ring|arc_counter|fold_cusp|distributed_multiple|radial|mixed|not_established',
        primary_image_ids=['actual measured image ID, e.g. I...; select only images carrying primary interpretation'],
        basis=[dict(card_id='D04',fact_id='actual fact ID',quantity='actual scalar field path, e.g. local_tangent_angle_median_deg',
                    state='strong_support|support|weak_or_equivocal|tension|unknown',members=['actual atom IDs'],reason='实际测量如何承担此证据')],
        critical_issues=[dict(members=['actual atom IDs'],fact_ids=['actual fact IDs'],impact='limits_primary|not_decisive_for_primary|optional_only|unresolved_other',reason='具体问题影响哪套解释或只是次要命题')],
        ordinary_comparison=dict(outcome='lens_more_persuasive|comparable|ordinary_more_persuasive|unresolved',fact_ids=['actual fact IDs'],reason='同观测比较；未查不能排除'),
        reviewed_concerns=[dict(concern_id='actual recorded concern ID',disposition='limits_primary|does_not_limit_primary|resolved',fact_ids=['actual relevant fact IDs'],reason='具体为何仍限制、已解决或不依赖')],
        why_rating='为何当前支持/疑点对应此等级',why_not_adjacent='与相邻等级的具体区别，不以缺某个工具机械分级',remaining_unknowns=['还缺什么'])
    payload=dict(stage='terminal_rating',scene_id=p['scene_id'],scientific_handbook=decision_handbook(),question_card_bindings=bind_handbook(p),
                 hypotheses=p['scenarios'],facts=p['facts'],investigation_assessment=investigation['final_assessment'],
                 actual_query_replies=investigation['replies'],recorded_concerns=recorded_concerns(investigation['final_assessment'],p),
                 independent_image_assessments=investigation['final_assessment'].get('image_reviews',[]),
                 scalar_path_catalogue=[dict(fact_id=fid,quantities=numeric_paths(f['values'])) for fid,f in p['facts'].items() if numeric_paths(f['values'])],
                 ABC_boundaries_calibrated=False,output_contract=contract,
                 output_requirements='只综合本次查证。basis引用数值由程序回填，不填写observed；无关键疑点用[]。保留目前不能确定的事实。')
    assert_blind(payload);return payload


def _numeric(value):return type(value) in (int,float) and math.isfinite(value)


def _contains_numeric(value):
    if _numeric(value):return True
    if isinstance(value,dict):return any(_contains_numeric(v) for v in value.values())
    if isinstance(value,list):return any(_contains_numeric(v) for v in value)
    return False


def validate_rating(proposal,packet,assessment=None):
    assert_blind(proposal)
    if not isinstance(proposal,dict) or not FIELDS<=set(proposal) or set(proposal)-FIELDS-OPTIONAL_FIELDS:raise ValueError('Return only required terminal rating fields and primary-image/concern records')
    o=deepcopy(proposal);category=o['proposed_rating'];hs={h['id']:h for h in packet['scenarios']};facts=packet['facts']
    if category not in ('A','B','C','unresolved') or o['route'] not in ROUTES:raise ValueError('Known rating and scientific route required')
    if category!='unresolved' and (o['hypothesis_id'] not in hs or o['route']=='not_established'):
        raise ValueError('Rate an actually investigated hypothesis and explicit route')
    if o['hypothesis_id'] is not None and o['hypothesis_id'] not in hs:raise ValueError('Unknown selected hypothesis')
    primary=set()
    if o['hypothesis_id']:
        images={i['id']:i for i in hs[o['hypothesis_id']]['measured_images']}
        primary_ids=o.get('primary_image_ids',list(images))
        if not isinstance(primary_ids,list) or not primary_ids or len(primary_ids)!=len(set(primary_ids)) or not set(primary_ids)<=set(images):
            raise ValueError('Primary route must select actual measured image IDs from this hypothesis')
        primary={a for i in primary_ids for a in images[i]['atoms']}
        if o['route'] in ('single_arc','segmented_ring','radial') and len(primary_ids)!=1:raise ValueError('Single-image route must identify one actual primary image')
        o['primary_image_ids']=primary_ids
    allmembers={a for h in hs.values() for a in h['members']}
    if not isinstance(o['basis'],list) or len(o['basis'])>6:raise ValueError('At most six scoped evidence records')
    known={c['id'] for c in decision_handbook()['cards']}
    for b in o['basis']:
        required={'card_id','fact_id','quantity','state','members','reason'}
        if not required<=set(b) or set(b)-required-{'observed'} or b['card_id'] not in known or b['state'] not in STATES:
            raise ValueError('Scoped scientific basis with known card required')
        if not b['members'] or set(b['members'])!=set(facts.get(b['fact_id'],{}).get('scope_members',[])) or not set(b['members'])<=primary:
            raise ValueError('Evidence must describe its actual members within selected interpretation')
        value=scalar(facts,b['fact_id'],b['quantity'])
        if facts[b['fact_id']]['category'] not in CARD_CATEGORIES[b['card_id']]:raise ValueError('Scientific card cannot relabel an unrelated measurement family')
        if 'observed' in b and b['observed']!=value:raise ValueError('Model cannot alter actual numeric measurement')
        if b['state']!='unknown' and not _numeric(value):raise ValueError('Support, concern or weakness must cite actual numeric evidence')
        if not isinstance(b['reason'],str) or not b['reason'].strip():raise ValueError('Scientific evidence meaning required')
        b['observed']=value
    if not isinstance(o['critical_issues'],list) or len(o['critical_issues'])>3:raise ValueError('At most three specific issues')
    for issue in o['critical_issues']:
        if set(issue)!={'members','fact_ids','impact','reason'} or not issue['members'] or not set(issue['members'])<=allmembers:
            raise ValueError('Actual issue member scope required')
        if not issue['fact_ids'] or not set(issue['fact_ids'])<=set(facts):raise ValueError('Issue actual references required')
        covered={a for fid in issue['fact_ids'] for a in facts[fid]['scope_members']}
        if not set(issue['members'])<=covered:raise ValueError('Issue members not supported by cited scope')
        if issue['impact'] not in ('limits_primary','not_decisive_for_primary','optional_only','unresolved_other') or not issue['reason']:raise ValueError('Issue effect required')
        if issue['impact']=='limits_primary' and not primary.intersection(issue['members']):raise ValueError('Optional-only issue cannot limit independent selected route')
        if issue['impact']=='optional_only' and primary.intersection(issue['members']):raise ValueError('Selected primary member issue cannot be hidden as optional')
        if issue['impact']=='limits_primary':
            informative=[]
            for fid in issue['fact_ids']:
                fact=facts[fid]
                if fact['category']=='colour':
                    pair=fact['values'].get('pair',{})
                    meaningful=any(_numeric(pair.get(k)) for k in ('maximum_nominal_colour_pull','mean_absolute_colour_difference_mag','chi2_total'))
                else:meaningful=_contains_numeric(fact['values'])
                if meaningful and primary.intersection(fact['scope_members']):informative.append(fid)
            if not informative:raise ValueError('A missing-only status cannot manufacture a primary scientific limitation')
    comparison=o['ordinary_comparison']
    if set(comparison)!={'outcome','fact_ids','reason'} or comparison['outcome'] not in ('lens_more_persuasive','comparable','ordinary_more_persuasive','unresolved'):
        raise ValueError('Explicit ordinary-interpretation comparison required')
    if not comparison['reason'] or not set(comparison['fact_ids'])<=set(facts):raise ValueError('Actual ordinary comparison basis required')
    comparison_scope=primary if o['hypothesis_id'] is not None else allmembers
    if any(not set(facts[f]['scope_members'])<=comparison_scope for f in comparison['fact_ids']):raise ValueError('Ordinary comparison must address selected observations')
    concerns={c['id']:c for c in recorded_concerns(assessment,packet)}
    # Transfer shared-evidence concerns, not mere member overlap. A joint
    # colour/layout uncertainty is not automatically a single-arc uncertainty.
    # Repeated use of the SAME facts under other H IDs adds no duplicate task.
    expected=set();seen_scopes=set()
    ordered=sorted(concerns.items(),key=lambda item:item[1]['hypothesis_id']!=o['hypothesis_id'])
    for cid,c in ordered:
        refs=tuple(sorted(f for f in c['fact_ids'] if set(facts[f]['scope_members'])<=primary and set(facts[f]['scope_members']).intersection(primary)))
        key=(c['node_id'],refs)
        if refs and key not in seen_scopes:expected.add(cid);seen_scopes.add(key)
    dispositions=o.get('reviewed_concerns',[])
    if not isinstance(dispositions,list):raise ValueError('List recorded concern dispositions')
    seen=set();limiting_concerns=[]
    for review in dispositions:
        if set(review)!={'concern_id','disposition','fact_ids','reason'} or review['concern_id'] not in concerns or review['concern_id'] in seen:
            raise ValueError('Each concern disposition must refer to one actual recorded concern')
        seen.add(review['concern_id']);c=concerns[review['concern_id']]
        if review['disposition'] not in ('limits_primary','does_not_limit_primary','resolved') or not review['reason'] or not review['fact_ids'] or not set(review['fact_ids'])<=set(facts):
            raise ValueError('Explain actual concern disposition with real facts')
        if not any(set(facts[f]['scope_members']).intersection(c['members']) for f in review['fact_ids']):raise ValueError('Concern response cannot borrow unrelated evidence')
        if review['disposition']=='resolved' and not set(review['fact_ids'])-set(c['fact_ids']):raise ValueError('Resolving recorded tension requires additional actual evidence')
        if review['disposition']=='limits_primary' and review['concern_id'] in expected:limiting_concerns.append(review)
    if not expected<=seen:raise ValueError('Recorded primary concerns require explicit disposition: '+', '.join(sorted(expected-seen)))
    lens=[b for b in o['basis'] if b['card_id'] in MORPH_CARDS and b['state'] in ('support','strong_support') and facts[b['fact_id']]['category'] in ('shape','layout')]
    strong=[b for b in lens if b['state']=='strong_support']
    critical=[i for i in o['critical_issues'] if i['impact']=='limits_primary']
    signal=any(b['card_id']=='D01' and b['state'] in ('support','strong_support') and _numeric(b['observed']) and b['observed']>0 for b in o['basis'])
    if category=='A' and (not strong or not signal or critical or limiting_concerns or comparison['outcome'] in ('comparable','ordinary_more_persuasive')):
        raise ValueError('A needs actual strong morphology/layout plus signal and no unresolved issue limiting primary route')
    if category=='B' and (not lens or not critical):raise ValueError('B needs actual lens support plus a concrete issue affecting the primary interpretation')
    weak=any(b['card_id'] in MORPH_CARDS and b['state']=='weak_or_equivocal' for b in o['basis'])
    rival=comparison['outcome'] in ('comparable','ordinary_more_persuasive') and any(
        facts[f]['category'] in ('ordinary','shape','layout','reliability') and _contains_numeric(facts[f]['values']) for f in comparison['fact_ids'])
    if category=='C' and not (weak or rival):raise ValueError('C is not an automatic fallback for missing evidence or no A/B match')
    if any(not isinstance(o[k],str) or not o[k].strip() for k in ('why_rating','why_not_adjacent')) or not isinstance(o['remaining_unknowns'],list):
        raise ValueError('Rating explanation and remaining limitations required')
    return o


def finalize_rating(investigation,client,*,max_calls=2):
    payload=rating_payload(investigation);events=[];start=getattr(client,'calls',0);proposal=None;status='validation_failed'
    for _ in range(max_calls):
        try:
            raw,metadata=client.complete(PROMPT,deepcopy(payload));o=json.loads(raw)
            proposal=validate_rating(o,investigation['packet'],investigation['final_assessment']);events.append(dict(kind='accepted',raw=raw,metadata=metadata));status='completed_provisional';break
        except LLMServiceError as exc:
            events.append(dict(kind='transport_failed',detail=str(exc),metadata=exc.metadata));status='transport_failed';break
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            events.append(dict(kind='validation_failed',detail=str(exc)[:500],raw=locals().get('raw')))
            payload['format_feedback']=dict(error=str(exc)[:500],instruction='只修表示、真实引用和必要条件，不发明科学支持以迎合校验。')
    return dict(version=VERSION,status=status,proposal=proposal,events=events,input_payload=payload,
                actual_model_calls=(getattr(client,'calls',0)-start) if type(client) is DeepSeekClient else 0,ABC_boundaries_calibrated=False,
                execution_origin='live_model' if type(client) is DeepSeekClient else 'program_authored_fixture_or_record_replay',
                scientific_semantics_verified=False,production_replaced=False,
                evidence_origin='Same completed investigation, including actual queries; no independent feature-table classifier.')
