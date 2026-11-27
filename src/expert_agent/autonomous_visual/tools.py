"""Closed native tool registry joining exact geometry, algorithms and science measurements."""
from pathlib import Path
import json,hashlib,re
from ..core.llm_client import atomic_json
from ..visual_workflow import tools as legacy
from .runtime import public, tool_result_status

CONTEXT_TOOLS = {'get_case_evidence', 'knowledge_search', 'query_candidates',
                 'save_hypotheses', 'scientific_node'}
RATIONALE_ARGUMENTS = {'purpose', 'discriminator', 'change_condition'}


def _measurement_scope(arguments):
    return {name: value for name, value in arguments.items() if name not in RATIONALE_ARGUMENTS}

def spec(name,description,properties,required=None):
    return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':properties,'required':list(properties) if required is None else required,'additionalProperties':False}}}
class ToolRegistry:
    def __init__(self,root,bundle,out,*,knowledge_config=None):
        from .algorithms import AtomEngine
        from .science import ScienceTools, definitions as science_definitions
        self.known_evidence={e['image_type'] for e in bundle['images'] if e.get('status')=='available'};self.root=Path(root);self.bundle=bundle;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.science_definitions=science_definitions;self.engine=AtomEngine(self.root,bundle,self.out/'algorithms');self.science=ScienceTools(self.root,bundle,self.out/'science',knowledge_config=knowledge_config)
    def knowledge_binding(self):
        from . import hypotheses,evidence_refs
        return dict(self.science.knowledge_binding(),hypothesis_protocol=hypotheses.VERSION,
                    hypothesis_source_sha256=hashlib.sha256(Path(hypotheses.__file__).read_bytes()).hexdigest(),
                    reference_source_sha256=hashlib.sha256(Path(evidence_refs.__file__).read_bytes()).hexdigest())
    def bind_evidence(self,events,initial):
        from .hypotheses import project_history
        self._history_events=events
        self._evidence_context=({t['evidence_id']:t for e in events for t in e['tools'] if t.get('returned_to_model')},
                                {r['image_type']:r for r in initial},project_history([
                                    {**e,'tools':[t for t in e['tools'] if t.get('returned_to_model')]} for e in events]))
    def definitions(self):
        from .hypotheses import hypothesis_schema
        text={'type':'string','minLength':1,'maxLength':4000}; ids={'type':'array','items':{'type':'string'},'minItems':1,'maxItems':64,'uniqueItems':True}
        return legacy.definitions()+self.science_definitions()+[
            spec('get_case_evidence','获取本例真实证据与全部原子注册表，不含人工答案。',{}),
            spec('regional_morphology','Compare native PSF-scale raw and residual peak partitions inside the chosen atoms and eight same-exposure angular sectors with inner/on/outer radial bands. Use for mixed structure, compact members or annular light.',{'atom_ids':ids,'purpose':text}),
            spec('view_evidence','返回指定输入图像PNG，包含全部原子分页可检索名称。',{'image_types':ids}),
            spec('query_candidates','查询当前全部可用像候选及生成/排序来源。',{}),
            spec('stitch_candidates','用精确原子mask测量、生成并评分LLM新拼接，不限旧候选池；groups可包含多套竞争方案。',{'groups':{'type':'array','items':ids,'minItems':1,'maxItems':12},'purpose':text}),
            spec('system_candidates','generate=true 从可重叠竞争像池选内部原子不重复的系统。池有重叠时 requested_candidate 为 null。有合并候选时可返回 same_scope_partition_control，将同一范围的原子视作单独像供比较。generate=false 只评分指定的无重叠系统。',{'image_ids':ids,'generate':{'type':'boolean'},'width':{'type':'integer','minimum':1,'maximum':16},'purpose':text}),
            spec('candidate_detail','获取某候选完整成员、特征与精确支持域。',{'candidate_id':text}),
            spec('save_hypotheses','追加保存竞争假设版本。assessment链接已消费T回执的实际对象ID/特征名，也兼容JSON Pointer；basis为知识，supports/conflicts为观测，排序仅context，失败仅inconclusive。不修改mask；可先提假设并记录knowledge_gap，不强制工具顺序。',{'hypotheses':{'type':'array','items':hypothesis_schema(),'minItems':1,'maxItems':12},'purpose':text}),
            spec('request_region_observation','登记现有原子未覆盖的可疑ROI并返回裁剪；无重分割工具时明确记录unsupported，不伪造mask。',{'x':{'type':'integer'},'y':{'type':'integer'},'half':{'type':'integer','minimum':2,'maximum':64},'purpose':text})]
    def validate_request(self, name, args):
        entry=next((x['function']['parameters'] for x in self.definitions() if x['function']['name']==name),None)
        if entry is None or not isinstance(args,dict) or set(args)!=set(entry['required']):raise ValueError('Unknown tool or closed arguments mismatch')
        # Schema validation also runs locally; provider conformance is not trusted.
        self._validate(args,entry)

    def execute(self,name,args):
        result=self._execute(name,args)
        if name in ('query_candidates','stitch_candidates','system_candidates','candidate_detail','geometry_coverage'):
            from .evidence_refs import measurement_semantics
            result['measurement_semantics']=measurement_semantics(getattr(self.engine,'context',None))
        return result

    def _execute(self,name,args):
        self.validate_request(name, args)
        if hasattr(self, 'prepare_arguments'):
            args=self.prepare_arguments(name,args)
        if name in [x['function']['name'] for x in legacy.definitions()]:
            if name=='crop_evidence' and args['image_type'].startswith('atoms_'):raise ValueError('Atom display pages are not native 300x300 planes; use view_evidence or native VIS crop')
            return legacy.execute(name,args,self.bundle,self.out/'local')
        if name in [x['function']['name'] for x in self.science_definitions()]:return self.science.execute(name,args)
        if name=='regional_morphology':
            from .regional_morphology import measure_regional_morphology
            return measure_regional_morphology(self.engine.context, args['atom_ids'], self.out/'regional_masks')
        if name=='get_case_evidence':return {'status':'completed','evidence':public(self.bundle)}
        if name=='view_evidence':
            entries=[]
            for kind in args['image_types']:
                row=next((e for e in self.bundle['images'] if e['image_type']==kind and e.get('status')=='available'),None)
                if row is None:raise ValueError('Unknown/unavailable image type')
                entries.append(row)
            return {'status':'completed','images':entries}
        if name=='query_candidates':return self.engine.query()
        if name=='stitch_candidates':return self.engine.stitch(args['groups'])
        if name=='system_candidates':return self.engine.systems(args['image_ids'],generate=args['generate'],width=args['width'])
        if name=='candidate_detail':return {'status':'completed','candidate':self.engine.detail(args['candidate_id'])}
        if name=='save_hypotheses':
            from .hypotheses import project_history
            self.validate_hypotheses(args['hypotheses'])
            self.validate_associations(args['hypotheses'])
            value={'sample_id':self.bundle['sample_id'],'hypotheses':args['hypotheses'],'reason':args['purpose'],'operation':'append_interpretation_not_geometry'}
            key=hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            atomic_json(self.out/'hypotheses'/(key+'.json'),value)
            projection=project_history(self._history_events+[{'tools':[{'evidence_id':'pending_save',
                'call':{'function':{'name':'save_hypotheses'}},'result':{'status':'completed','hypotheses':args['hypotheses']}}]}])
            versions={v['hypothesis']['id']:v for v in projection}
            return {'status':'completed','record_id':key,'hypotheses':args['hypotheses'],
                    'versions':[{'id':r['id'],'revision':versions[r['id']]['revision']} for r in args['hypotheses']],
                    'mask_modified':False,'old_hypotheses_preserved':True}
        if name=='request_region_observation':
            result=legacy.execute('crop_evidence',{'image_type':'VIS','cx':args['x'],'cy':args['y'],'half':args['half'],'purpose':args['purpose'],'discriminator':'uncovered region observation','change_condition':'new observed support'},self.bundle,self.out/'regions')
            result.update(mask_generation_status='unsupported',precise_mask_created=False,limitation='No registered local resegmentation executor; observation request retained')
            key=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest();atomic_json(self.out/'regions'/(key+'.json'),{'request':args,'result':result});return result
        raise ValueError('Unsupported tool')
    @classmethod
    def _validate(cls,value,schema):
        typ=schema.get('type')
        if isinstance(typ,list):
            for option in typ:
                try:
                    cls._validate(value,{**schema,'type':option})
                    return
                except ValueError:
                    pass
            raise ValueError('Invalid nullable argument type')
        if typ=='null':
            if value is not None:raise ValueError('Expected null')
            return
        valid={'object':isinstance(value,dict),'array':isinstance(value,list),'string':isinstance(value,str),'integer':type(value) is int,'number':type(value) in (int,float),'boolean':type(value) is bool}
        if typ in valid and not valid[typ]:raise ValueError('Invalid tool argument type')
        if 'enum' in schema and value not in schema['enum']:raise ValueError('Unknown argument enum')
        if typ=='object':
            props=schema.get('properties')
            if props is not None:
                if schema.get('additionalProperties') is False and not set(value)<=set(props):raise ValueError('Unknown argument')
                missing=set(schema.get('required',[]))-set(value)
                if missing:raise ValueError('Missing argument: '+','.join(sorted(missing)))
                for k,v in value.items():
                    if k in props:
                        try:cls._validate(v,props[k])
                        except ValueError as exc:raise ValueError(k+': '+str(exc)) from None
        if typ=='array':
            if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',10000):raise ValueError('Invalid argument count')
            if schema.get('uniqueItems') and len(set(map(lambda x:json.dumps(x,sort_keys=True),value)))!=len(value):raise ValueError('Duplicate argument')
            for v in value:cls._validate(v,schema.get('items',{}))
        if typ=='string' and not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',100000):raise ValueError('Invalid text length')
        if typ in ('integer','number') and not schema.get('minimum',float('-inf'))<=value<=schema.get('maximum',float('inf')):raise ValueError('Argument out of range')



    def validate_hypotheses(self,rows):
        if not isinstance(rows,list) or len(rows)>16:raise ValueError('Bounded interpretations required')
        atoms={r['atom_id'] for r in self.bundle['atom_registry']};seen=set()
        fields={'id','statement','atom_ids','image_ids','system_ids','evidence','uncertainty'}
        for row in rows:
            if not isinstance(row,dict) or set(row)-{'assessment'}!=fields or not isinstance(row['id'],str) or not row['id'] or row['id'] in seen:raise ValueError('Closed unique interpretation object required')
            seen.add(row['id'])
            if not isinstance(row['statement'],str) or not row['statement'].strip():raise ValueError('Interpretation statement required')
            # The flat list is a compatibility index. Only model-declared links
            # may populate it; never infer links from all available receipts.
            if isinstance(row.get('assessment'),dict) and isinstance(row.get('evidence'),list):
                for association in row['assessment'].get('links',[]):
                    eid=association.get('evidence_id') if isinstance(association,dict) else None
                    if isinstance(eid,str) and eid not in row['evidence']:row['evidence'].append(eid)
            for key,known in [('atom_ids',atoms),('image_ids',set(self.engine.images)),('system_ids',set(self.engine.system_candidates)),('evidence',self.known_evidence)]:
                values=row[key]
                if key == 'evidence' and isinstance(values, list):
                    # Canonical references keep only an exact registered prefix before a colon.
                    values = [re.split(r'[:：]', value, maxsplit=1)[0].strip() if isinstance(value, str) else value for value in values]
                if not isinstance(values,list) or any(not isinstance(x,str) or x not in known for x in values) or len(values)!=len(set(values)):raise ValueError('Unregistered interpretation '+key)
                if key == 'evidence':
                    row[key] = values
            if not row['evidence']:raise ValueError('Interpretation evidence required')
            if not isinstance(row['uncertainty'],list) or any(not isinstance(x,str) for x in row['uncertainty']):raise ValueError('Explicit uncertainty list required')
    def validate_final(self,value):
        fields={'summary','interpretations','support','opposition','uncertainties','next_questions','stop_reason'}
        if not isinstance(value,dict) or set(value)-{'decision_checks'}!=fields:raise ValueError('Closed final interpretation contract required')
        if any(not isinstance(value[k],str) or not value[k].strip() for k in ('summary','stop_reason')):raise ValueError('Final summary and stop reason required')
        if isinstance(value['interpretations'], list):
            for row in value['interpretations']:
                uncertainty = row.get('uncertainty') if isinstance(row, dict) else None
                if isinstance(uncertainty, str) and uncertainty.strip():
                    row['uncertainty'] = [uncertainty]
        self.validate_hypotheses(value['interpretations'])
        if hasattr(self,'_evidence_context'):
            from .hypotheses import validate_global_knowledge
            resolved=self.validate_associations(value['interpretations'],final=True)
            validate_global_knowledge(value,resolved)
        if not value['interpretations']:
            raise ValueError('At least one evidence-bound interpretation, including an unresolved interpretation, is required')
        for key in ('support','opposition','uncertainties','next_questions'):
            if not isinstance(value[key],list) or any(not isinstance(x,str) for x in value[key]):raise ValueError('Final text lists required')

    def validate_associations(self,rows,*,final=False):
        from .hypotheses import validate_assessments,hypothesis_schema
        if not hasattr(self,'_evidence_context'):raise ValueError('Live consumed evidence context is required')
        for row in rows:self._validate(row,hypothesis_schema())
        return validate_assessments(rows,*self._evidence_context,final=final)

    def check_decisions(self, answer, previous, consumed):
        """Retain material questions across rounds and bind answers to consumed native results."""
        if 'decision_checks' not in answer:
            cited = {item for hypothesis in answer['interpretations'] for item in hypothesis['evidence']}
            has_verified_result = any(
                evidence_id in cited and row['call']['function']['name'] not in CONTEXT_TOOLS
                and tool_result_status(row['result']) in ('measured', 'completed')
                for evidence_id, row in consumed.items()
            )
            if previous or answer['next_questions'] or not has_verified_result:
                return previous, ['请提供decision_checks并保留已登记问题编号']
            return previous, []

        rows = answer['decision_checks']
        if not isinstance(rows, list) or len(rows) > 12:
            raise ValueError('decision_checks requires a list of up to 12 material questions')
        fields = {'id', 'question', 'impact', 'tool', 'arguments', 'evidence_id', 'unresolved_reason'}
        checks = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != fields:
                raise ValueError('Closed decision_checks item required')
            for field in ('id', 'question', 'impact'):
                if not isinstance(row[field], str) or not 0 < len(row[field].strip()) <= 1000:
                    raise ValueError('Decision check needs a nonempty bounded ' + field)
            ident = row['id']
            if len(ident) > 40 or ident in checks:
                raise ValueError('Unique bounded decision check ID required')
            for field in ('evidence_id', 'unresolved_reason'):
                value = row[field]
                if value is not None and (not isinstance(value, str) or not 0 < len(value.strip()) <= 1000):
                    raise ValueError(f'{ident} requires a nonempty bounded {field} or null')
            name, args = row['tool'], row['arguments']
            if name is None:
                if args is not None or row['evidence_id'] is not None or not row['unresolved_reason']:
                    raise ValueError(f'{ident} requires a reason for a currently unavailable capability, with null arguments and evidence_id')
            else:
                if not isinstance(name, str) or name in CONTEXT_TOOLS:
                    raise ValueError(f'{ident} requires a registered evidence tool or null for a currently unavailable capability')
                if args is None and row['evidence_id'] in consumed:
                    fn = consumed[row['evidence_id']]['call']['function']
                    if fn['name'] == name:
                        args = json.loads(fn['arguments'])
                try:
                    self.validate_request(name, args)
                except ValueError as exc:
                    raise ValueError(f'{ident} tool arguments: {exc}') from None
            if ident in previous:
                earlier = previous[ident]
                if any(row[k] != earlier[k] for k in ('question', 'impact', 'tool')) or (
                    name is not None and _measurement_scope(args) != _measurement_scope(earlier['arguments'])
                ):
                    raise ValueError(f'{ident} changed an already declared decision check')
            checks[ident] = {**row, 'arguments': args, 'status': 'unresolved' if name is None else 'awaiting_matching_result'}

        missing = previous.keys() - checks.keys()
        issues = [f'{ident} cannot be dropped' for ident in sorted(missing)]
        for ident, check in checks.items():
            if check['tool'] is None:
                continue
            transaction = consumed.get(check['evidence_id'])
            function = transaction['call']['function'] if transaction else {}
            if function.get('name') != check['tool']:
                issues.append(f"{ident} requires the consumed native {check['tool']} result for the declared arguments")
                continue
            measured_args = json.loads(function['arguments'])
            if _measurement_scope(measured_args) != _measurement_scope(check['arguments']):
                issues.append(f"{ident} does not match the scientific scope of the cited {check['tool']} result")
                continue
            check['arguments'] = measured_args
            if check['unresolved_reason']:
                check['status'] = 'unresolved'
            elif tool_result_status(transaction['result']) in ('measured', 'completed'):
                check['status'] = 'answered'
            else:
                issues.append(f'{ident} needs an unresolved_reason for unavailable or incomplete evidence')
        return {**previous, **checks}, issues
