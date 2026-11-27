"""Controlled candidate reranking versus exact-atom proposal experiments.

The same observations, candidate baseline and native measurements are supplied
to both arms. Only permission to create image/system hypotheses changes.
"""
from copy import deepcopy
import json
from pathlib import Path

from ..core.llm_client import atomic_json
from .algorithms import digest, file_sha
from .runtime import Agent, public, tool_result_status
from .tools import ToolRegistry


VERSION = 'stitch_comparison_20261123_v1'
ALLOWED = {'get_case_evidence', 'view_evidence', 'query_candidates', 'candidate_detail',
           'stitch_candidates', 'system_candidates', 'knowledge_search', 'scientific_node',
           'crop_evidence', 'aperture_contrast', 'local_profile', 'path_sample',
           'geometry_coverage', 'foreground_dependence', 'robustness'}
CONTEXT_ONLY = {'get_case_evidence','query_candidates','knowledge_search','scientific_node','view_evidence'}
FINAL_FIELDS = {'summary','partition','ranked_image_ids','ranked_system_ids','uncertainties','needs_split','evidence'}
PROMPT = """你执行LensAgent碎片拼接和系统组合对照实验。只研究已有精确Atom的关系，不输出最终等级，不修改像素。
图像包含VIS/RMS、旧视觉选区、M1 Lens/Source、冻结前景/残差及精确原子图。M1 Lens为前景光预测，Source为像平面背景光预测；所有派生量共享VIS曝光。RMS是噪声，彩色mask颜色是标记。使用本地原始数组测量，不从PNG反推通量。
baseline包含程序原有全部像候选和系统候选，分数仅为原排序优先度。先比较候选与可见结构，按疑点主动调用工具，再消费真实返回结果修正成员或排序。你需要至少一次有证据编号的原生工具结果，说明它怎样影响最终成员或排序。未知、失败、实测非正分别记录。
proposal_mode=B时只允许baseline已有像和系统，可以重排和测量。stitch_candidates只能查询已有原子组合，system_candidates只能比较已存在baseline系统。proposal_mode=C时可提出任意合法已有Atom组合，用stitch_candidates实际生成精确并集和新Image ID，再用system_candidates计算系统和子集。新提案不限旧Top-K。同一系统内原子不得重复。竞争方案可共享原子，但各自保存。两组使用同一观测、程序基线和测量工具，唯一差异是创建关系提案的权限。
科学判断可按需查N01–N08、D02/03/06/07/08/13/14。不要只因相邻就合并，也不要把弧上的亮结自动当多幅独立像；对置不自动同源，成员多和模型分高不自动优先。多像不要求连续弧。只在具体相关时查普通解释。若一个原子内部混合且需改像素，标needs_split，不能用bbox或文字伪造拆分。
最后仅提交一层JSON对象，字段严格为summary、partition、ranked_image_ids、ranked_system_ids、uncertainties、needs_split、evidence。summary简述首选关系和真实工具证据造成的变化；partition是当前优先像分组，每组为Atom ID列表，组内组间不得重复，允许未分配原子。每组必须对应已注册精确像候选。ranked_image_ids为已注册候选按优先顺序排列，ranked_system_ids为已注册系统按优先顺序排列，可保留竞争系统和合理子集。uncertainties为文字列表，needs_split为需要像素内拆分但本轮不支持的Atom ID列表。evidence只放VIS等已有image_type或已经返回的T编号，说明写summary。不要提供人工答案、目录等级或任何评级。
在剩余轮次内尽早调用会改变解释的工具，留一次响应读结果并提交JSON。已发工具请求但未收到结果不能声称已验证。"""
CLOSEOUT = '现在是收口轮，工具已关闭。只提交一层可解析JSON，字段为summary、partition、ranked_image_ids、ranked_system_ids、uncertainties、needs_split、evidence。使用已返回的真实T编号；保留未知和needs_split。不要输出等级或旧版interpretations字段。'


class ComparisonRegistry:
    def __init__(self, root, bundle, out, baseline, arm):
        if arm not in ('B','C'):
            raise ValueError('Comparison arm must be B or C')
        self.arm, self.baseline = arm, deepcopy(baseline)
        out = Path(out)
        resumed = (out/'algorithms/registry.json').exists()
        self.native = ToolRegistry(root,bundle,out)
        self.engine = self.native.engine
        self.known_evidence = self.native.known_evidence
        if self.engine.binding != baseline['binding']:
            raise ValueError('Comparison baseline belongs to another observation or model binding')
        images, systems = baseline['images'], baseline['systems']
        if not isinstance(images,dict) or not isinstance(systems,dict):
            raise ValueError('Baseline image/system registries must be objects')
        for ident,row in images.items():
            if ident != row['image_id'] or not set(row['atoms']) <= set(self.engine.masks):
                raise ValueError('Invalid baseline image registration')
            if file_sha(row['mask_path']) != row['mask_file_sha256']:
                raise ValueError('Baseline image mask changed')
        for ident,row in systems.items():
            if ident != row['system_id'] or not set(row['image_ids']) <= images.keys():
                raise ValueError('Invalid baseline system registration')
            all_atoms=[atom for image_id in row['image_ids'] for atom in images[image_id]['atoms']]
            if len(set(all_atoms)) != len(all_atoms):
                raise ValueError('Baseline system repeats an atom')
        if resumed:
            if not images.keys() <= self.engine.images.keys() or not systems.keys() <= self.engine.system_candidates.keys():
                raise ValueError('Resumed registry lost baseline candidates')
            for ident,row in images.items():
                if self.engine.images[ident]['atoms'] != row['atoms'] or self.engine.images[ident]['content_sha256'] != row['content_sha256']:
                    raise ValueError('Resumed baseline image registration changed')
            if arm == 'B' and (self.engine.images.keys() != images.keys() or self.engine.system_candidates.keys() != systems.keys()):
                raise ValueError('B registry contains a nonbaseline candidate')
        else:
            self.engine.images = deepcopy(images)
            self.engine.system_candidates = deepcopy(systems)
            self.engine.events.append(dict(operation='import_frozen_program_baseline',baseline_sha256=digest(baseline)))
            self.engine._save()
        self._baseline_groups = {tuple(sorted(row['atoms'])):ident for ident,row in images.items()}

    def definitions(self):
        return [deepcopy(row) for row in self.native.definitions() if row['function']['name'] in ALLOWED]

    def initial_evidence(self):
        image_fields=('image_id','atoms','content_sha256','pixels','features','mean_fragment_score','minimum_fragment_score')
        system_fields=('system_id','image_ids','image_atoms','ranking_score')
        images=[{key:row[key] for key in image_fields if key in row} for row in self.baseline['images'].values()]
        systems=[{key:row[key] for key in system_fields if key in row} for row in self.baseline['systems'].values()]
        first=next(iter(self.baseline['images'].values()),{})
        return public(dict(binding=self.baseline['binding'],images=images,systems=systems,
                           image_feature_names=first.get('feature_names',[]),
                           ranked_image_ids=self.baseline.get('ranked_image_ids',list(self.baseline['images'])),
                           ranked_system_ids=self.baseline.get('ranked_system_ids',list(self.baseline['systems'])),
                           program_partition=self.baseline.get('partition'),
                           score_meaning='existing learned proposal priority; neither source identity nor grade'))

    def execute(self, name, args):
        if name not in ALLOWED:
            raise ValueError('Tool is outside relation-only comparison scope')
        self.native.validate_request(name,args)
        if name == 'query_candidates':
            self.engine._verify_sources()
            return public(dict(status='completed',images=list(self.engine.images.values()),
                               system_candidates=list(self.engine.system_candidates.values()),
                               image_count=len(self.engine.images),system_count=len(self.engine.system_candidates),
                               baseline_image_ids=list(self.baseline['images']),baseline_system_ids=list(self.baseline['systems']),
                               source_masks_modified=False))
        if self.arm == 'B' and name == 'stitch_candidates':
            groups=[self.engine._members(group) for group in args['groups']]
            keys=[tuple(group) for group in groups]
            if any(key not in self._baseline_groups for key in keys):
                raise ValueError('B can inspect only baseline Atom combinations')
            rows=[self.engine.images[self._baseline_groups[key]] for key in keys]
            return dict(status='completed',images=deepcopy(rows),
                        image=self.engine._picture(rows,'baseline_stitch_'+digest(groups)[:16]),
                        operation=dict(operation='inspect_baseline_image',groups=groups),new_candidate_created=False)
        if self.arm == 'B' and name == 'system_candidates':
            ids=args['image_ids']
            if len(ids)!=len(set(ids)) or not set(ids)<=self.baseline['images'].keys():
                raise ValueError('B can inspect only baseline Image IDs')
            rows=[row for row in self.baseline['systems'].values() if set(row['image_ids']) <= set(ids)] if args['generate'] else [row for row in self.baseline['systems'].values() if set(row['image_ids'])==set(ids)]
            rows=sorted(rows,key=lambda row:(-row['ranking_score'],row['system_id']))
            if not rows:
                return dict(status='unavailable',reason='No such system in frozen baseline pool',candidates=[],not_negative_evidence=True,new_candidate_created=False)
            selected=rows[0]
            return dict(status='completed',candidates=deepcopy(rows),
                        requested_candidate=next((row for row in rows if set(row['image_ids'])==set(ids)),None),
                        image=self.engine._picture([self.engine.images[i] for i in selected['image_ids']], 'baseline_system_'+selected['system_id']),
                        new_candidate_created=False,ABC_executed=False)
        return self.native.execute(name,args)

    def validate_final(self,value):
        if not isinstance(value,dict) or set(value)!=FINAL_FIELDS:
            raise ValueError('Final JSON fields must be '+','.join(sorted(FINAL_FIELDS)))
        if not isinstance(value['summary'],str) or not value['summary'].strip():
            raise ValueError('Nonempty summary required')
        for key,known in [('ranked_image_ids',self.engine.images),('ranked_system_ids',self.engine.system_candidates),('evidence',self.known_evidence),('needs_split',self.engine.masks)]:
            entries=value[key]
            if not isinstance(entries,list) or any(not isinstance(x,str) or x not in known for x in entries) or len(entries)!=len(set(entries)):
                raise ValueError('Final '+key+' must contain unique registered IDs')
        if not value['evidence']:
            raise ValueError('Actual observed evidence references required')
        if not isinstance(value['uncertainties'],list) or any(not isinstance(x,str) for x in value['uncertainties']):
            raise ValueError('Explicit uncertainties list required')
        if not isinstance(value['partition'],list):
            raise ValueError('Partition must be a list of Atom groups')
        used=set()
        known_groups={tuple(sorted(row['atoms'])) for row in self.engine.images.values()}
        for group in value['partition']:
            atoms=self.engine._members(group)
            if used & set(atoms):
                raise ValueError('Partition groups overlap')
            if tuple(atoms) not in known_groups:
                raise ValueError('Partition must use registered exact image combinations')
            used.update(atoms)

    def check_decisions(self,answer,previous,consumed):
        # Retain the actual consumed/cited set. A completed explanation without a
        # scientific native result is reported separately by the result adapter.
        used=[dict(evidence_id=ref,tool=row['call']['function']['name'],status=tool_result_status(row['result']))
              for ref,row in consumed.items() if ref in answer['evidence']]
        return dict(cited_consumed_native_results=used),[]


class _ComparisonClient:
    def __init__(self,client,registry):
        self.client,self.registry=client,registry

    def complete(self,messages,**options):
        # Mutate the durable conversation in place before the transport computes
        # its receipt. The saved state then reconstructs the actual provider bytes.
        first=messages[1]['content'][0]
        payload=json.loads(first['text'])
        payload['task']='Compare frozen program candidates; perform native checks and return the comparison final schema.'
        payload['proposal_mode']=self.registry.arm
        payload['baseline']=self.registry.initial_evidence()
        first['text']=json.dumps(payload,ensure_ascii=False,allow_nan=False)
        for message in messages:
            if message['role']=='user' and isinstance(message.get('content'),str) and message['content'].startswith('现在是收口轮'):
                message['content']=CLOSEOUT
        return self.client.complete(messages,**options)


def run_comparison(root,bundle,baseline,arm,client,out,*,max_rounds=4,max_tools=12,deadline_seconds=1800):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    binding=dict(version=VERSION,arm=arm,baseline_sha256=digest(baseline),bundle_sha256=digest(bundle),
                 adapter_sha256=file_sha(__file__),max_rounds=max_rounds,max_tools=max_tools,deadline_seconds=deadline_seconds)
    marker=out/'comparison_binding.json'
    if marker.exists() and json.loads(marker.read_bytes())!=binding:
        raise ValueError('Comparison binding changed; use a fresh run directory')
    atomic_json(marker,binding)
    prompt=out/'comparison_prompt.md'
    expected=PROMPT+'\nAdapter source SHA256 '+binding['adapter_sha256']+'\n'
    if prompt.exists() and prompt.read_text(encoding='utf-8')!=expected:
        raise ValueError('Comparison prompt changed')
    prompt.write_text(expected,encoding='utf-8')
    registry=ComparisonRegistry(root,bundle,out/'tools',baseline,arm)
    agent=Agent(root,bundle,out,_ComparisonClient(client,registry),registry=registry,
                max_rounds=max_rounds,max_tools=max_tools,deadline_seconds=deadline_seconds)
    agent.prompt_path=prompt
    state=agent.run()
    final=state.get('final_interpretation')
    cited=set(final['evidence']) if final else set()
    tools=[row for event in state['events'] for row in event['tools']
           if row['returned_to_model'] and row['evidence_id'] in cited
           and row['call']['function']['name'] not in CONTEXT_ONLY
           and tool_result_status(row['result']) in ('completed','measured')]
    result=dict(version=VERSION,arm=arm,status=state['status'],partition=final['partition'] if final else [],
                ranked_image_ids=final['ranked_image_ids'] if final else [],ranked_system_ids=final['ranked_system_ids'] if final else [],
                ranked_images=[registry.engine.images[i]['atoms'] for i in final['ranked_image_ids']] if final else [],
                ranked_systems=[registry.engine.system_candidates[i]['image_atoms'] for i in final['ranked_system_ids']] if final else [],
                summary=final['summary'] if final else None,uncertainties=final['uncertainties'] if final else [],
                needs_split=final['needs_split'] if final else [],scientific_loop_complete=bool(tools),
                scientific_loop_status='consumed_and_cited_native_result' if tools else 'scientific_loop_incomplete',
                completed_responses=state['round'],tool_count=state['tool_count'],
                new_image_groups=[row['atoms'] for ident,row in registry.engine.images.items() if ident not in baseline['images']],
                new_systems=[row['image_atoms'] for ident,row in registry.engine.system_candidates.items() if ident not in baseline['systems']],
                binding=binding,analysis_sha256=file_sha(out/'analysis.json'),production_changed=False,ABC_executed=False)
    atomic_json(out/'comparison_result.json',result)
    return result
