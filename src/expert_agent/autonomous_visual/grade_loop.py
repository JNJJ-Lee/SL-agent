"""Regional visual assessment with durable, native read-only follow-up."""
import json
from pathlib import Path

from ..core.llm_client import atomic_json
from ..visual_workflow.client import image_block
from ..visual_workflow.runtime import workflow_lock, clean_json
from .runtime import public, digest, sha, tool_result_status

VERSION = 'regional_grade_loop_20261123_v3'
ALLOWED = {'regional_morphology', 'foreground_dependence', 'geometry_coverage', 'robustness',
           'crop_evidence', 'aperture_contrast', 'local_profile', 'path_sample'}
PROMPT = """你是 Euclid Q1 视觉检验者。观察 VIS/RMS、旧选区和M1预测，结合程序给的精确区域、真实候选成员和实测判断。
原始曝光是唯一观测，网络和扣光均为相关派生。M1_Lens是前景预测，M1_Source是像平面的背景光预测，二者不是独立实证。有效域外未知。网络响应均值不能跨通道直接比较或当概率。
先给暂判，再主动用原生工具查会影响判断的具体问题，消费结果后重新判断。优先选择能区分解释的局部剖面、路径、regional_morphology（同范围局部峰分区和角段内/环/外亮度）或原图/扣光对照。部分/非正/控制区敏感要如实保留。物理同源性可能在当前图像下无法确认。
可以选择主弧、环、多个独立像或混合路线。独立多像不要求连续弧。已有系统的image_atom_groups必须逐组照抄真实注册，不能以分数决定评级。每个候选是待检验假设，普通解释应说明如何解释同一范围的实际可见特征。
每次只提交当前一次判断的一层JSON对象，直接以scope_atom_ids等字段开头，不加“暂判”或“终判”外层。feature_evidence和ordinary_evidence只放真实证据编号字符串，例如["R2_1"]，解释文字只写interpretation/ordinary_explanation。首轮没有R回执时这两个列表可以为空。不要把彩色mask颜色当真实天体颜色，不得跨M1通道比较数值大小推定身份：
scope_atom_ids（实际支撑主特征的原子），system_id（注册系统或null），image_atom_groups（所选系统真实分组，非系统时[]），lens_feature（arc/ring/multiple_images/mixed），visual_assessment（clear/probable/lens_like/insufficient），ordinary_comparison（weaker/competitive/unresolved），feature_evidence、ordinary_evidence（列表，新的工具引用为R编号），ordinary_explanation、interpretation（具体科学解释），decisive_unknowns（决定性疑点列表），confirmation_needed（后续证据或null）。
Q1 A表示清楚可见的透镜特征，B表示很可能且需进一步资料，C表示类透镜形态同时有可竞争的普通解释。缺工具、缺测量、缺连续弧或模型不认同本身不支持C。文字和成员必须对应。不得索取目录级别或人工绘制。
必须区分视觉定级与物理确认所需资料。多像可凭可见的整组构型形成明确视觉判断，缺光谱/颜色不自动推C，也不能仅因四个点就给A。透镜像可有不均匀亮度、不同半径和断口，普通解释需要在同范围给出积极可检验的特征。
局部孔径对比为支持域均值减相邻背景均值。它不是绝对通量。控制区含前景梯度时负对比不能等同原图中该结构不存在。先检查控制带和原图实际形态，不能用残差本身循环证明减除伪影。大角包络不等于发光环占满该角度。"""


def parse_assessment(text):
    text = text or ''
    if text.startswith('```json'):
        text = text[7:].rstrip().removesuffix('```').strip()
    proposal = json.loads(text)
    if isinstance(proposal,dict) and set(proposal) <= {'暂判','终判'} and isinstance(proposal.get('终判'),dict):
        return proposal['终判']
    return proposal


def verify_assessment(proposal, packet, receipts):
    result = dict(grade=None, status='unknown', scientific_agreement='not_adjudicated')
    if not isinstance(proposal, dict):
        return dict(result, reason='invalid_json')
    scope = proposal.get('scope_atom_ids', [])
    if not isinstance(scope, list) or not scope or any(not isinstance(a,str) for a in scope) or len(set(scope)) != len(scope) or not set(scope) <= packet['atoms'].keys():
        return dict(result, reason='invalid_scope')
    system_id = proposal.get('system_id')
    system = packet['system_candidates'].get(system_id) if isinstance(system_id,str) else None
    groups = proposal.get('image_atom_groups', [])
    if system_id is not None:
        if not system or groups != system['image_atom_groups'] or set(scope) != set(system['atom_ids']):
            return dict(result, reason='member_registry_mismatch')
    elif groups:
        return dict(result, reason='member_registry_mismatch')
    if proposal.get('lens_feature') == 'multiple_images' and (not system or len(groups) < 2):
        return dict(result, reason='multiple_images_unbound')
    def covered(key):
        refs = proposal.get(key)
        if not isinstance(refs,list) or any(not isinstance(ref,str) or ref not in receipts for ref in refs):
            return False
        atoms = set()
        for ref in refs:
            receipt = receipts[ref]
            value = receipt['result']
            if receipt['tool'] in ('foreground_dependence','regional_morphology') and tool_result_status(value) == 'measured':
                atoms.update(value.get('atom_ids', []))
        return set(scope) <= atoms
    if not covered('feature_evidence') or not covered('ordinary_evidence'):
        return dict(result, reason='scoped_native_comparison_missing')
    if any(not isinstance(proposal.get(k),str) or not proposal[k].strip() for k in ('interpretation','ordinary_explanation')):
        return dict(result, reason='explanation_missing')
    unknowns = proposal.get('decisive_unknowns')
    if not isinstance(unknowns,list) or any(not isinstance(u,str) for u in unknowns):
        return dict(result, reason='unknowns_invalid')
    visual, ordinary = proposal.get('visual_assessment'), proposal.get('ordinary_comparison')
    grade = None
    if visual == 'clear' and ordinary == 'weaker' and not unknowns:
        grade = 'A'
    elif visual == 'probable' and ordinary == 'weaker' and unknowns and isinstance(proposal.get('confirmation_needed'),str) and proposal['confirmation_needed'].strip():
        grade = 'B'
    elif visual == 'lens_like' and ordinary == 'competitive':
        grade = 'C'
    return dict(result, grade=grade, status='graded' if grade else 'unknown',
                reason='scoped_semantic_trial' if grade else 'visual_branch_unresolved',
                member_registry_valid=True, lens_feature=proposal.get('lens_feature'), system_id=system_id,
                image_atoms=groups, scope_atom_ids=scope,
                limitations=['Program checks membership and measured scope. It does not independently adjudicate the comparative scientific argument.'])


def run_grade_loop(bundle, state, packet, client, out, *, registry=None, root=None, max_rounds=6):
    from .tools import ToolRegistry
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(root) if root else Path(__file__).resolve().parents[3]
    registry = registry or ToolRegistry(root, bundle, out/'tools')
    definitions = [row for row in registry.definitions() if row['function']['name'] in ALLOWED]
    binding = dict(bundle=digest(bundle), packet=digest(packet), code=sha(__file__), prompt=digest(PROMPT),
                   tools=digest(definitions), max_rounds=max_rounds)
    with workflow_lock(out):
        path = out/'grade_loop.json'
        if path.exists():
            record = json.loads(path.read_bytes())
            if record['binding'] != binding:
                raise ValueError('Changed execution binding requires a fresh directory')
            if record['status'] in ('graded','unknown','bounded_stop'):
                return record
        else:
            images = []
            for entry in bundle['images']:
                if entry.get('status') == 'available':
                    if sha(entry['png_path']) != entry['sha256']:
                        raise ValueError('Input image changed')
                    images.extend([dict(type='text', text=entry['image_type']), image_block(entry['png_path'])])
            content = [dict(type='text', text=json.dumps(packet,ensure_ascii=False,allow_nan=False)), *images]
            record = dict(binding=binding, status='running', grade=None, events=[], receipts={},
                          messages=[dict(role='system',content=PROMPT),dict(role='user',content=content)])
            atomic_json(path,record)
        for index in range(len(record['events']), max_rounds):
            final = index == max_rounds-1
            request_path = out/f'request_{index+1}.json'
            reply_path = out/f'reply_{index+1}.json'
            request = dict(messages=record['messages'], tools=None if final or index==0 else definitions)
            if bundle['sample_id'] in json.dumps(request, ensure_ascii=False):
                raise ValueError('Identity present in outbound request')
            if reply_path.exists():
                saved = json.loads(reply_path.read_bytes())
                if saved['request_digest'] != digest(request):
                    raise ValueError('Saved reply/request binding changed')
                reply, metadata = saved['reply'], saved['metadata']
            else:
                if request_path.exists():
                    raise RuntimeError('Unconfirmed provider outcome requires receipt review')
                atomic_json(request_path, dict(request_digest=digest(request), **request))
                reply, metadata = client.complete(request['messages'], tools=request['tools'],
                                                   tool_choice='required' if index == 1 else 'auto')
                atomic_json(reply_path,dict(request_digest=digest(request),reply=reply,metadata=metadata))
            record['messages'].append(reply)
            event = dict(round=index+1, metadata=metadata, reply=reply, tools=[])
            calls = reply.get('tool_calls') or []
            for n, call in enumerate(calls):
                ref = f'R{index+1}_{n+1}'
                transaction = out/f'{ref}.json'
                if transaction.exists():
                    receipt = json.loads(transaction.read_bytes())
                    if receipt['call'] != call:
                        raise ValueError('Tool transaction changed')
                else:
                    try:
                        if final or index==0 or len(record['receipts']) >= 12 or call['function']['name'] not in ALLOWED:
                            raise ValueError('Follow-up tool outside bounded scope')
                        result = clean_json(registry.execute(call['function']['name'], json.loads(call['function']['arguments'])))
                    except (ValueError,KeyError,TypeError) as exc:
                        result = dict(status='unavailable',error=str(exc)[:300])
                    receipt = dict(call=call,tool=call['function']['name'],result=result)
                    atomic_json(transaction,receipt)
                record['receipts'][ref] = receipt
                event['tools'].append(ref)
                content = [dict(type='text', text=json.dumps(dict(evidence_id=ref,result=public(receipt['result'])),ensure_ascii=False,allow_nan=False))]
                image = receipt['result'].get('image')
                if image:
                    if sha(image['png_path']) != image['sha256']:
                        raise ValueError('Tool image changed')
                    content.append(image_block(image['png_path']))
                record['messages'].append(dict(role='tool',tool_call_id=call['id'],content=content))
            if not calls:
                try:
                    proposal = parse_assessment(reply.get('content'))
                except (ValueError,TypeError):
                    proposal = None
                checked = verify_assessment(proposal,packet,record['receipts'])
                event.update(proposal=proposal,verification=checked)
                if index == 0:
                    record['before'] = dict(proposal=proposal,verification=checked)
                    record['messages'].append(dict(role='user', content='暂判已保存。现在选能改变当前判断的具体疑点，实际调用工具。若有多像候选，请比较成员与同域普通解释；若已有数据无法区分，说明边界。补测结果返回后再复判，引用R编号。'))
                elif checked['reason'] in ('invalid_json','member_registry_mismatch','invalid_scope','scoped_native_comparison_missing') and not final:
                    selected = packet['system_candidates'].get(proposal.get('system_id')) if isinstance(proposal,dict) and isinstance(proposal.get('system_id'),str) else None
                    feedback = dict(validation_error=checked['reason'],selected_system=selected,
                                    available_new_evidence=list(record['receipts']),
                                    instruction='提交当前判断的一层裸JSON。若选择该系统，完整作用域和分组须与所列登记一致；若只解释子集，请选对应子集系统或将system_id设null。evidence列表只放已返回R编号。补测或修正引用后复判。')
                    record['messages'].append(dict(role='user',content=json.dumps(feedback,ensure_ascii=False)))
                elif checked.get('grade') in ('A','C') and not record.get('scientific_review_requested') and not final:
                    record['scientific_review_requested'] = True
                    record['messages'].append(dict(role='user',content='暂判已记录，请做一次科学复核，再给终判。逐条核对主要论据：1 每个系统成员与注册表是否一致；2 是角包络还是实际发光占据角；3 局部原图负对比是否因相邻背景梯度；4 若走多像，缺连续弧不能作为其不成立的主因；5 缺颜色/光谱是物理确认疑点，当前Q1依据是可见特征；6 亮度、半径不均匀可出现于真实透镜，若普通解释仍竞争，给出它解释同区具体形态的积极证据。可实际补测，证据不足时保留未决。不要因要求复核而强行改变结论。'))
                else:
                    record['after'] = dict(proposal=proposal,verification=checked)
                    record.update(grade=checked['grade'],status=checked['status'],witness=checked)
            record['events'].append(event)
            if final and calls:
                record.update(status='bounded_stop',grade=None)
            if index >= max_rounds-2 and calls:
                record['messages'].append(dict(role='user',content='下一轮收口。仅根据已返回证据提交最终JSON，保留无法区分的疑点。'))
            atomic_json(path,record)
            if index>0 and not calls and record['status'] != 'running':
                break
        return record
