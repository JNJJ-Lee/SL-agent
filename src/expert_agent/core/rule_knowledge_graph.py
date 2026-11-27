"""Executable condition rules and typed reasoning graph over saved numbers.

No image readers, tools, discovery, source selection or grading live here.
Conditions describe their exact operands; physical interpretation is separate.
"""
import math
from .numeric_scene_contract import assert_blind, leaf
from .backend_system_graph import validate_backend


def tri_all(values):
    values=list(values)
    return False if False in values else (None if not values or None in values else True)


def tri_any(values):
    values=list(values)
    return True if True in values else (None if not values or None in values else False)


def rule_catalog():
    definitions=[
        ('R_MEMBER_RESIDUAL_POSITIVE','候选成员的已存局部残差对比均为正','all','仅为局部对比符号，不是信号显著性或透镜身份'),
        ('R_MEMBER_RAW_POSITIVE','候选成员的已存原图局部对比均为正','all','非正原图局部对比不能否定被前景混入的源'),
        ('R_PROFILE_AXIS_COMPARISON','至少一成员沿旧Hessian切向的观测剖面比法向更宽','any','旧局部轴不是相对透镜中心的切向；宽度不是源本征宽或弧身份'),
        ('R_POSITION_GEOMETRY','候选成员的位置间距和径向差已有有限数值','all','几何已知不等于几何透镜兼容'),
        ('R_PATH_POINT_POSITIVITY','相关已存请求路径全部采样孔径的残差对比为正','all','仅对实际请求路径；不证明发光连续、完整环或同源'),
        ('R_CAPTURED_MODEL_POSITIVITY','相关固定孔径在全部已捕获前景模型下残差对比为正','all','仅所查孔径及相关模型，不是独立投票或校准后验'),
        ('R_ISOLATED_COLOUR_READY','成员的孤立背景源颜色已经被验证可用','all','原始混合局部颜色存在不满足孤立源颜色前提'),
        ('R_SOURCE_MAPPING','特定背景源分区方案已有映射支持','all','同源方案与多源方案分开，不是同系统必须同源'),
        ('R_SYSTEM_MAPPING','候选成员已有共同透镜映射兼容性支持','all','多背景源允许共属同一系统；符号、几何或规则数不能替代映射'),
        ('R_PHYSICAL_RING','有独立于处理接触的物理闭合支持','all','处理大圈或闭合请求路径不建立物理环'),
        ('R_DISCOVERY_COMPLETE','输入发现覆盖及召回已被验证完整','all','未知覆盖不转为未见结构不存在，也不阻止图谱建设')]
    return {key:dict(id=key,title=title,operator=op,scope_limit=limit,
        status='development_condition_not_ABC_threshold',unknown_policy='retain_missing_premises_continue_graph',
        negative_result_rejects_lens_system=False) for key,title,op,limit in definitions}


EDGE_TYPES={
    'measured_within':({'local_measurement'},{'processing_observation'}),
    'processing_contact':({'processing_observation','local_measurement'},{'processing_observation','local_measurement'}),
    'hypothetical_member':({'local_measurement'},{'lens_system_hypothesis','background_source_hypothesis'}),
    'source_partition_option_for':({'background_source_hypothesis'},{'lens_system_hypothesis'}),
    'competes_with':({'alternative_explanation'},{'lens_system_hypothesis'}),
    'premise_for':({'measurement_fact'},{'rule_application'}),
    'instantiates':({'rule_definition'},{'rule_application'}),
    'evaluates_condition_for':({'rule_application'},{'lens_system_hypothesis','background_source_hypothesis','coverage_context'}),
    'same_exposure':({'measurement_fact','local_measurement','query_reply'},{'exposure_context'}),
    'derived_from':({'measurement_fact'},{'local_measurement','query_reply','lens_system_hypothesis','coverage_context'})}


def _number(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _predicate(kind,values):
    if kind=='positive':return values[0]>0 if len(values)==1 and _number(values[0]) else None
    if kind=='greater':return values[0]>values[1] if len(values)==2 and all(_number(v) and v>0 for v in values) else None
    if kind=='finite_geometry':return True if values and all(_number(v) for v in values) else None
    if kind=='validated_ready':return True if values and all(v is True for v in values) else None
    if kind=='unresolved_physical':return None
    raise ValueError('Unsupported condition predicate')


def _addressed(probe,scene):
    args=probe.get('arguments',{})
    points=([[v['x'],v['y']] for v in args.get('vertices',[])] if probe['tool']=='measure_path'
            else ([args['relative_xy']] if 'relative_xy' in args else []))
    found=[mid for mid,m in scene['measurements'].items() if any(math.dist(m['relative_xy'],p)<1e-8 for p in points)]
    if 'measurement_id' in args and args['measurement_id'] in scene['measurements']:found=[args['measurement_id']]
    return found


def _build_rule_graph(scene,sid='S'):
    validate_backend(scene,sid)
    catalog=rule_catalog();nodes={};edges=[];packet={'scenes':{sid:scene}}
    result=dict(schema='lens_rule_knowledge_graph_v1',nodes=nodes,edges=edges,
        abc_mapping='not_executed',automatic_visual_requests=[],construction_blocked_by_unknowns=False,
        independent_vote_score=None,rule_catalog_version='20261028_v1')
    def node(key,kind,**attrs):
        if key in nodes:raise ValueError('Duplicate graph node')
        nodes[key]=dict(kind=kind,**attrs);return key
    def edge(a,b,relation):edges.append(dict(source=a,target=b,relation=relation))
    exposure=node('EXPOSURE','exposure_context',correlation_group=scene['source_contract']['exposure_group'])
    coverage=node('COVERAGE','coverage_context',missing_signal_is_absent=False)
    for uid,u in scene['units'].items():node('O:'+uid,'processing_observation',role=u['node_role'],source_pixels=u['processing_footprint_pixels'])
    for mid,m in scene['measurements'].items():
        key=node('M:'+mid,'local_measurement',relative_xy=m['relative_xy'],parent_observation=m['unit_id'])
        edge(key,'O:'+m['unit_id'],'measured_within');edge(key,exposure,'same_exposure')
    for rid,r in scene['relations'].items():edge('O:'+r['a'],'O:'+r['b'],'processing_contact')
    for e in scene.get('measurement_geometry',{}).get('support_geometry',{}).get('adjacency',[]):
        edge('M:'+e['members'][0],'M:'+e['members'][1],'processing_contact')
    for rid,r in catalog.items():node('RULE:'+rid,'rule_definition',**r)
    for qid,p in scene['probes'].items():
        key=node('Q:'+qid,'query_reply',tool=p['tool'],status=p['answer']['status'],new_measurement=False)
        edge(key,exposure,'same_exposure')

    def fact(name,predicate,refs,origin,missing):
        values=[leaf(packet,ref,sid) for ref in refs];value=_predicate(predicate,values)
        key='F:'+name
        node(key,'measurement_fact',predicate=predicate,refs=refs,value=value,
            missing_premises=[missing] if value is None else [],correlation_group=scene['source_contract']['exposure_group'])
        edge(key,origin,'derived_from');edge(key,exposure,'same_exposure');return key
    def apply(name,rid,facts,target,scope_members,missing_if_empty,scope='candidate_local_conditions_only'):
        values=[nodes[f]['value'] for f in facts];op=catalog[rid]['operator']
        value=(tri_all if op=='all' else tri_any)(values)
        missing=sorted({s for f in facts for s in nodes[f]['missing_premises']})
        if not facts:missing=[missing_if_empty]
        key='A:'+name
        node(key,'rule_application',rule_id=rid,fact_ids=facts,state={True:'satisfied',False:'contradicted',None:'unknown'}[value],
            scope_members=list(scope_members),scope=scope,missing_premises=missing,
            target=target,negative_result_rejects_lens_system=False)
        edge('RULE:'+rid,key,'instantiates');edge(key,target,'evaluates_condition_for')
        for f in facts:edge(f,key,'premise_for')

    local={}
    for mid,m in scene['measurements'].items():
        base=f'{sid}.measurements.{mid}';local[mid]={}
        for name,field in [('residual','residual_contrast'),('raw','raw_contrast')]:
            refs=[base+'.aperture.'+(field if m['aperture'].get('status')=='measured' and field in m['aperture'] else 'status')]
            local[mid][name]=fact(mid+':'+name,'positive',refs,'M:'+mid,'local_'+name+'_contrast_not_measured')
        refs=[]
        for axis in ('tangent','normal'):
            p=m[axis];key='residual_observed_width_px' if 'residual_observed_width_px' in p else 'status'
            refs.append(base+'.'+axis+'.'+key)
        local[mid]['profile']=fact(mid+':profile','greater',refs,'M:'+mid,'cached_directional_profile_width_not_measurable')
        refs=[base+f'.colour.{b}.source_colour_established' for b in m['colour']]
        if not refs:refs=[base+'.physical_source_identity']
        local[mid]['colour']=fact(mid+':colour','validated_ready',refs,'M:'+mid,'isolated_source_photometry_not_validated')
    cf=fact('coverage','validated_ready',[f'{sid}.coverage.source_recall_established'],coverage,'discovery_recall_not_validated')
    apply('coverage','R_DISCOVERY_COMPLETE',[cf],coverage,[],'discovery_recall_not_validated')

    for hid,h in scene['backend']['candidate_systems'].items():
        system=node('H:'+hid,'lens_system_hypothesis',status='unresolved',members=h['members'],
            independent_image_count=None,source_count=None)
        for mid in h['members']:edge('M:'+mid,system,'hypothetical_member')
        for name in h['competing_explanations']:
            alt=node('ALT:'+hid+':'+name,'alternative_explanation',name=name,status='unresolved')
            edge(alt,system,'competes_with')
        for name,rule in [('residual','R_MEMBER_RESIDUAL_POSITIVE'),('raw','R_MEMBER_RAW_POSITIVE'),
                          ('profile','R_PROFILE_AXIS_COMPARISON'),('colour','R_ISOLATED_COLOUR_READY')]:
            apply(hid+':'+rule,rule,[local[m][name] for m in h['members']],system,h['members'],'no_candidate_members')
        grefs=[]
        if 'relation_fact' in h:
            grefs=[f'{sid}.backend.relation_facts.{h["relation_fact"]}.{field}' for field in ('distance_px','radius_difference_px','angular_separation_deg')]
        if not grefs:grefs=[f'{sid}.backend.candidate_systems.{hid}.status']
        gf=fact(hid+':geometry','finite_geometry',grefs,system,'pair_sampling_geometry_not_defined')
        apply(hid+':geometry','R_POSITION_GEOMETRY',[gf],system,h['members'],'geometry_not_defined')
        for mode in ('one_source','multiple_sources'):
            partition=([dict(members=h['members'])] if mode=='one_source' else [dict(members=[m]) for m in h['members']])
            src=node('SRC:'+hid+':'+mode,'background_source_hypothesis',partition_mode=mode,partition=partition,status='unresolved')
            edge(src,system,'source_partition_option_for')
            for mid in h['members']:edge('M:'+mid,src,'hypothetical_member')
            sf=fact(hid+':source:'+mode,'unresolved_physical',[f'{sid}.backend.candidate_systems.{hid}.same_background_source'],system,
                'source_partition_mapping_not_attached:'+mode)
            apply(hid+':source:'+mode,'R_SOURCE_MAPPING',[sf],src,h['members'],'source_partition_mapping_missing')
        jf=fact(hid+':system','unresolved_physical',[f'{sid}.backend.candidate_systems.{hid}.same_lens_system'],system,'joint_lens_mapping_not_attached')
        apply(hid+':system','R_SYSTEM_MAPPING',[jf,gf],system,h['members'],'joint_mapping_missing')
        rf=fact(hid+':ring','unresolved_physical',[f'{sid}.backend.candidate_systems.{hid}.physical_ring'],system,'physical_closure_not_established')
        apply(hid+':ring','R_PHYSICAL_RING',[rf],system,h['members'],'physical_closure_missing')
        for tool,rid in [('measure_path','R_PATH_POINT_POSITIVITY'),('foreground_sensitivity','R_CAPTURED_MODEL_POSITIVITY')]:
            used=False
            for qid,p in scene['probes'].items():
                scope=sorted(set(_addressed(p,scene)) & set(h['members']))
                if p['tool']!=tool or not scope:continue
                used=True;facts=[];answer=p['answer']
                rows=answer.get('samples',[]) if tool=='measure_path' else answer.get('models',[])
                for i,row in enumerate(rows):
                    ap=row.get('measurement',{}) if tool=='measure_path' else row.get('aperture',{})
                    measured=(row.get('status')=='measured') if tool=='measure_path' else (ap.get('status')=='measured')
                    prefix=f'{sid}.probes.{qid}.answer.'+('samples' if tool=='measure_path' else 'models')+f'.{i}.'
                    prefix+=('measurement.' if tool=='measure_path' else 'aperture.')
                    ref=(prefix+'residual_contrast' if measured and 'residual_contrast' in ap else
                         (f'{sid}.probes.{qid}.answer.samples.{i}.status' if tool=='measure_path' else prefix+'status'))
                    # Shared query facts reused by all relevant hypotheses.
                    fk=f'F:{qid}:{i}'
                    if fk not in nodes:fact(qid+':'+str(i),'positive',[ref],'Q:'+qid,'query_sample_or_model_not_measured')
                    facts.append(fk)
                apply(hid+':'+qid,rid,facts,system,scope,'no_measurable_saved_reply',scope='exact_saved_query_only; not_all_system_members')
            if not used:apply(hid+':'+rid,rid,[],system,[],'no_relevant_saved_query_reply')
    return result


def evaluate_rule_graph(scene,sid='S'):
    result=_build_rule_graph(scene,sid)
    validate_rule_graph(result,scene,sid)
    return result


def validate_rule_graph(result,scene,sid='S'):
    assert_blind(result);catalog=rule_catalog();nodes=result['nodes'];packet={'scenes':{sid:scene}};refs=0
    if result['abc_mapping']!='not_executed' or result['automatic_visual_requests'] or result['construction_blocked_by_unknowns']:
        raise ValueError('Rules must continue without automatic visual rework or grading')
    if {k[2:] for k,n in nodes.items() if n['kind']=='local_measurement'}!=set(scene['measurements']):raise ValueError('Lost local measurements')
    if {k[2:] for k,n in nodes.items() if n['kind']=='processing_observation'}!=set(scene['units']):raise ValueError('Lost BWT observations')
    for e in result['edges']:
        if e['source'] not in nodes or e['target'] not in nodes or e['relation'] not in EDGE_TYPES:raise ValueError('Unbound typed edge')
        a,b=EDGE_TYPES[e['relation']]
        if nodes[e['source']]['kind'] not in a or nodes[e['target']]['kind'] not in b:raise ValueError('Edge endpoint type mismatch')
    for n in nodes.values():
        if n['kind']=='measurement_fact':
            values=[leaf(packet,ref,sid) for ref in n['refs']];refs+=len(values)
            if _predicate(n['predicate'],values) is not n['value']:raise ValueError('Fact contradicts referenced operands')
            if n['correlation_group']!=scene['source_contract']['exposure_group']:raise ValueError('Exposure group drift')
        elif n['kind']=='rule_application':
            if n['rule_id'] not in catalog or n['target'] not in nodes:raise ValueError('Unbound rule target')
            if not set(n['scope_members'])<=set(scene['measurements']):raise ValueError('Unbound condition members')
            facts=[nodes[f] for f in n['fact_ids']]
            if any(f['kind']!='measurement_fact' for f in facts):raise ValueError('Rule needs factual operands')
            operator=tri_all if catalog[n['rule_id']]['operator']=='all' else tri_any
            value=operator(f['value'] for f in facts)
            if n['state']!={True:'satisfied',False:'contradicted',None:'unknown'}[value]:raise ValueError('Incorrect rule evaluation')
            if n['negative_result_rejects_lens_system'] is not False:raise ValueError('Condition is not system verdict')
        elif n['kind'] in ('lens_system_hypothesis','background_source_hypothesis','alternative_explanation'):
            if n['status']!='unresolved':raise ValueError('Uncalibrated physical identity')
    # A valid reference is not sufficient: it must be the operand of this
    # specific rule, in its exact source/query scope, with all typed edges.
    # v1 accepts the canonical deterministic contract, not arbitrary proofs.
    if result!=_build_rule_graph(scene,sid):raise ValueError('Noncanonical rule operands, scope or graph structure')
    return dict(valid=True,nodes=len(nodes),edges=len(result['edges']),scalar_references=refs,
                new_visual_measurements=0,scientific_system_identity_validated=False)
