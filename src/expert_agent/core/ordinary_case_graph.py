"""Source-bound ontology instances with explicit, non-LLM hypothesis seeds.

Only local contrast signs and sampling geometry are computed here. Scientific
compatibility, source identity, alternative comparison and ABC remain unresolved.
"""
from copy import deepcopy
from itertools import combinations
import math
import re

from .integrated_numeric_facts import bind_numeric_facts
from .numeric_scene_contract import assert_blind, leaf
from .ordinary_case_selection import digest
from .scientific_foundation import validate_foundation, check_relation, check_application


def seed_proposals(scene: dict) -> list[dict]:
    """Processing-only seeds, not discovered astronomical systems."""
    all_members = list(scene['measurements'])
    if not all_members: return []
    body = next((u for u in scene['units'].values() if u['node_role']=='observed_body' and u['measurement_ids']), None)
    primary = list(body['measurement_ids']) if body else all_members[:1]
    sets = [primary] + ([all_members] if set(primary)!=set(all_members) else [])
    result = []
    for i, members in enumerate(sets, 1):
        partitions = [dict(id='ONE', groups=[dict(members=members)])]
        by_parent = {}
        for mid in members: by_parent.setdefault(scene['measurements'][mid]['unit_id'], []).append(mid)
        if len(by_parent)>1:
            partitions.append(dict(id='BY_PARENT', groups=[dict(members=v) for v in by_parent.values()]))
        result.append(dict(id=f'H{i}', members=members, source_partitions=partitions,
            reason='Program processing-scope seed for comparison; grouping, identity and lens origin untested.'))
    return result


def _proposals(values, scene):
    if not isinstance(values,list) or not values: raise ValueError('At least one registered proposal required')
    seen = set()
    valid_id = lambda v: isinstance(v,str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',v)
    for p in values:
        if (not isinstance(p,dict) or set(p)!={'id','members','source_partitions','reason'} or
                not valid_id(p['id']) or p['id'] in seen): raise ValueError('Invalid/repeated hypothesis ID')
        seen.add(p['id']);members=p['members']
        if (not isinstance(members,list) or not members or len(members)!=len(set(members)) or
                not set(members)<=set(scene['measurements']) or not isinstance(p['reason'],str) or not p['reason'].strip()):
            raise ValueError('Invalid hypothesis members or reason')
        if not isinstance(p['source_partitions'],list) or not p['source_partitions']: raise ValueError('Source partition required')
        partition_ids=set()
        for partition in p['source_partitions']:
            if (not isinstance(partition,dict) or set(partition)!={'id','groups'} or not valid_id(partition['id']) or
                    partition['id'] in partition_ids): raise ValueError('Invalid source partition')
            partition_ids.add(partition['id']);groups=partition['groups']
            if not isinstance(groups,list) or not groups: raise ValueError('Nonempty source groups required')
            flat=[]
            for g in groups:
                if not isinstance(g,dict) or set(g)!={'members'} or not isinstance(g['members'],list) or not g['members']:
                    raise ValueError('Invalid source group')
                flat.extend(g['members'])
            if len(flat)!=len(set(flat)) or set(flat)!=set(members): raise ValueError('Source partition member coverage mismatch')
    assert_blind(values)
    return deepcopy(values)


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _construct(source, sid, foundation, proposals):
    validate_foundation(foundation)
    context=bind_numeric_facts(source,sid,foundation)
    scene=context.public_scene()
    proposed=_proposals(seed_proposals(scene) if proposals is None else proposals, scene)
    registry={p['id']:p for p in proposed}
    packet={'scenes':{sid:dict(scene,registered_hypotheses=registry)}}
    nodes,edges,edge_keys,edge_types={},[],set(),set()
    def node(key,kind,**attrs):
        if key in nodes: raise ValueError('Duplicate ontology instance')
        nodes[key]=dict(kind=kind,**attrs);return key
    def edge(a,b,relation,**attrs):
        types=(nodes[a]['kind'],relation,nodes[b]['kind'])
        if types not in edge_types:
            mode=foundation['ontology']['relations'][relation]['assertion_kind']
            check_relation(foundation,*types,assertion_kind=mode)
            edge_types.add(types)
        key=(a,b,relation)
        if key not in edge_keys:
            edges.append(dict(source=a,target=b,relation=relation,**attrs));edge_keys.add(key)
    def refs(values,scope):
        for ref in values:
            leaf(packet,ref,sid)
            parts=ref.split('.')
            if len(parts)>2 and parts[1]=='measurements' and parts[2] not in scope:
                raise ValueError('Cross-member scientific reference')
    def application(key,rule_id,target,members,*,condition='unknown',stance='unknown',
                    applicability='applicable',availability='unavailable',calibration='descriptive',
                    premises=None,reason,**attrs):
        rule=foundation['rules'][rule_id]
        a=dict(subject_kind=nodes[target]['kind'],scope_members=list(members),applicability=applicability,
            premise_state=availability,condition_state=condition,calibration_state=calibration,
            conclusion=rule['allowed_propositions'][0] if stance in ('supports','opposes') else 'undetermined',
            stance=stance,premises=premises or {},reason=reason)
        check_application(foundation,rule_id,a)
        for p in a['premises'].values(): refs(p['refs'],members)
        ident=node('A:'+key,'RuleApplication',rule_id=rule_id,target=target,application=a,
            origin='program_numeric_or_explicit_unknown',**attrs)
        edge('RULE:'+rule_id,ident,'instantiates');edge(ident,target,'applies_to')
        for mid in members: edge(ident,'M:'+mid,'has_premise')
        e=node('E:'+key,'EvidenceItem',target=target,rule_application=ident,scope_members=list(members),
            proposition=a['conclusion'],stance=stance,correlation_group='EXPOSURE_1',independent_votes=0,
            origin='program_condition_not_scientific_identity')
        edge(e,ident,{'supports':'supports','opposes':'opposes','unknown':'unknown_for'}[stance])
        for mid in members:edge(e,'M:'+mid,'derived_from')
    node('FOREGROUND','ForegroundReference',reference='fixed_light_reference_not_mass_model',
        psf_fwhm_px=scene['psf_fwhm_px'],coordinates=scene['source_contract']['coordinates'],
        source_refs=[sid+'.psf_fwhm_px',sid+'.source_contract.coordinates'])
    node('COVERAGE','CoverageLimitation',source_recall_established=scene['coverage']['source_recall_established'],
        absence_outside_pool_is_negative_evidence=False,source_refs=[sid+'.coverage.source_recall_established'])
    for uid,u in scene['units'].items():
        node('O:'+uid,'ObservationRegion',observation_class=u['observation_class'],processing_unit_id=uid,
            processing_pixels=u['processing_footprint_pixels'],physical_identity='unresolved')
        edge('COVERAGE','O:'+uid,'limits')
    for mid,m in scene['measurements'].items():
        node('M:'+mid,'LocalMeasurement',measurement_id=mid,measurement=deepcopy(m),
            correlation_group='EXPOSURE_1',physical_identity='unresolved')
        edge('M:'+mid,'O:'+m['unit_id'],'measured_within')
    for r in scene['relations'].values():edge('O:'+r['a'],'O:'+r['b'],'processing_contact')
    for rid,r in foundation['rules'].items():
        node('RULE:'+rid,'ScientificRule',rule_id=rid,rule_version=r['version'],title=r['title'],
            statement=r['statement'],source_ids=r['source_ids'])
    for mid,m in scene['measurements'].items():
        base=f'{sid}.measurements.{mid}';ap=m['aperture'];value=ap.get('residual_contrast')
        measured=ap.get('status')=='measured' and _number(value)
        reference=base+'.aperture.'+('residual_contrast' if measured else 'status')
        application(mid+':signal','SCI-SIGNAL','M:'+mid,[mid],
            condition=('satisfied' if value>0 else 'contradicted') if measured else 'unknown',
            stance=('supports' if value>0 else 'opposes') if measured else 'unknown',
            availability='available' if measured else 'unavailable',
            premises={'local_contrast_measured':dict(status='established' if measured else 'missing',refs=[reference])},
            reason='Only positivity of this measured local residual contrast; no source or lens identity conclusion.')
        raw=ap.get('raw_contrast')
        if measured and _number(raw):
            rkey=node('R:'+mid+':views','RelationFact',relation_kind='raw_residual_sign_pattern',members=[mid],
                raw_positive=raw>0,residual_positive=value>0,
                same_sign=((raw>0)-(raw<0))==((value>0)-(value<0)),
                source_refs=[base+'.aperture.raw_contrast',base+'.aperture.residual_contrast'],
                interpretation='Signed local view comparison; neither source truth nor artifact verdict.')
            edge(rkey,'M:'+mid,'has_operand')
    for i,(a,b) in enumerate(combinations(scene['measurements'],2),1):
        pa,pb=scene['measurements'][a]['relative_xy'],scene['measurements'][b]['relative_xy']
        ra,rb=math.hypot(*pa),math.hypot(*pb)
        angle=math.degrees(math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(pa,pb))/(ra*rb))))) if ra*rb else None
        source_refs=[f'{sid}.measurements.{m}.relative_xy.{axis}' for m in (a,b) for axis in (0,1)]
        key=node(f'R:P{i:04}','RelationFact',relation_kind='sampling_position_geometry',members=[a,b],
            distance_px=math.dist(pa,pb),radius_difference_px=abs(ra-rb),angular_separation_deg=angle,
            source_refs=source_refs,lens_compatibility_established=False,same_source_established=False)
        refs(source_refs,[a,b]);edge(key,'M:'+a,'has_operand');edge(key,'M:'+b,'has_operand')
    for p in proposed:
        hid=p['id'];members=p['members'];target=node('H:'+hid,'LensSystemHypothesis',
            members=members,status='unresolved',origin='registered_program_proposal_no_LLM_execution',
            reason=p['reason'],nonmembers={m:'retained_pending_other_explanations' for m in scene['measurements'] if m not in members},
            same_source='unresolved',same_system='unresolved',independent_image_count=None)
        edge(target,'FOREGROUND','foreground_reference');edge('COVERAGE',target,'limits')
        for mid in members: edge('M:'+mid,target,'proposed_member_of')
        positions=[f'{sid}.measurements.{mid}.relative_xy.{axis}' for mid in members for axis in (0,1)]
        application(hid+':geometry','SCI-GEOMETRY',target,members,availability='available',calibration='uncalibrated',
            premises={'member_positions_bound':dict(status='established',refs=positions)},
            reason='Sampling positions are known; type-specific lens compatibility is not calibrated or inferred.')
        by_parent={}
        for mid in members:by_parent.setdefault(scene['measurements'][mid]['unit_id'],[]).append(mid)
        image=node('IMG:'+hid,'ImageGroupingHypothesis',members=members,
            groups=[dict(members=v) for v in by_parent.values()],status='untested_processing_parent_seed',
            independent_image_count=None,group_count_is_physical_image_count=False)
        edge(image,target,'image_grouping_for')
        for mid in members:edge('M:'+mid,image,'proposed_image_member')
        for k,partition in enumerate(p['source_partitions']):
            src=node('SRC:'+hid+':'+partition['id'],'SourcePartitionHypothesis',
                members=members,groups=partition['groups'],status='unresolved',physical_source_count=None)
            edge(src,target,'partition_for')
            for group_index,group in enumerate(partition['groups']):
                for mid in group['members']:
                    edge('M:'+mid,src,'proposed_same_source',source_group_index=group_index)
            for group_index,group in enumerate(partition['groups']):
                subset=group['members']
                flags=[f'{sid}.measurements.{m}.colour.{b}.source_colour_established'
                       for m in subset for b in scene['measurements'][m]['colour']]
                application(hid+':colour:'+partition['id']+':'+str(group_index),'SCI-COLOUR-SOURCE',src,subset,
                    applicability='undetermined',source_group_index=group_index,
                    premises={'same_source_partition_declared':dict(status='established',refs=[
                        f'{sid}.registered_hypotheses.{hid}.source_partitions.{k}.id']),
                        'source_colour_applicable':dict(status='missing',refs=flags)},
                    reason='Raw cached colours may be foreground mixed; isolated/source-related photometry is not established for this source group.')
        application(hid+':models','SCI-FOREGROUND',target,members,
            premises={'same_aperture_models_bound':dict(status='missing',refs=[])},
            reason='No captured-model comparison attached to this frozen starting scene; no new measurement was run.')
        for name,missing in (
            ('ordinary_neighbours_or_projection','Member identity and joint morphology/colour discrimination remain untested.'),
            ('intrinsic_galaxy_structure','No reliable disk/arm/ring comparison has been performed on these members.'),
            ('foreground_or_measurement_bias','Signed raw/residual values are available, but foreground-systematic/source separation is untested.')):
            alt=node('ALT:'+hid+':'+name,'AlternativeExplanation',name=name,scope_members=members,
                comparison_state='not_tested',conclusion='unresolved',
                available_diagnostic_refs=[f'{sid}.measurements.{m}.aperture.status' for m in members],
                missing_distinguishing_evidence=missing)
            edge(alt,target,'competes_with')
            application(hid+':alt:'+name,'SCI-ALTERNATIVES',alt,members,availability='available',
                premises={'alternative_target_bound':dict(status='established',refs=[
                    f'{sid}.registered_hypotheses.{hid}.id'])},
                reason='Target members and cached diagnostics are bound; naming this alternative is not a completed comparison.')
    node('PARAMETERS','ParameterProfile',status='uncalibrated_reference_only',active_empirical_values={})
    assessment=node('ASSESSMENT','Assessment',state='diagnostic_ungraded',ABC_status='not_executed',
        scientific_interpretation='not_executed_no_LLM',physical_confirmation='not_tested',
        reason='First ontology instances bind facts, seeds and rule scopes; no system selection or calibrated grade.')
    for p in proposed:edge(assessment,'H:'+p['id'],'assesses')
    for key,n in list(nodes.items()):
        if n['kind']=='RuleApplication' and n['rule_id']=='SCI-GEOMETRY':edge(key,'PARAMETERS','uses_parameter')
    result=dict(schema='ordinary_case_ontology_graph_v1',scene_id=sid,scene=scene,
        source_digest=context.source_digest,foundation_digest=digest(foundation),proposals=proposed,
        nodes=nodes,edges=edges,ABC_status='not_executed',LLM_execution_count=0,new_measurements=0,
        uninstantiated_rule_ids=sorted(set(foundation['rules'])-{n['rule_id'] for n in nodes.values() if n['kind']=='RuleApplication'}),
        interpretation_limit='Program facts and declared hypotheses only; no physical membership or scientific grading validated.')
    assert_blind(result)
    return result


def build_case_graph(scene: dict, scene_id: str, foundation: dict, proposals=None) -> dict:
    result=_construct(scene,scene_id,foundation,proposals)
    validate_case_graph(result,scene,scene_id,foundation)
    return result


def resolve_graph_reference(graph: dict, reference: str):
    """Resolve frozen scene leaves or the separately registered proposal overlay."""
    registry={p['id']:p for p in graph['proposals']}
    packet={'scenes':{graph['scene_id']:dict(graph['scene'],registered_hypotheses=registry)}}
    return leaf(packet,reference,graph['scene_id'])


def validate_case_graph(graph: dict, source: dict, scene_id: str, foundation: dict) -> dict:
    assert_blind(graph)
    if graph.get('scene_id')!=scene_id:raise ValueError('Cross-case graph binding')
    # Registry proposals may vary. Facts, calculations, scopes and edges must be
    # rebuilt from bound source + those legal proposals, never from output totals.
    expected=_construct(source,scene_id,foundation,graph.get('proposals'))
    if graph!=expected:raise ValueError('Graph differs from bound facts, registered proposals or scientific rule contracts')
    return dict(valid=True,nodes=len(graph['nodes']),edges=len(graph['edges']),
        observations=len(graph['scene']['units']),measurements=len(graph['scene']['measurements']),
        registered_hypotheses=len(graph['proposals']),physical_identity_validated=False,
        scientific_comparison_completed=False,ABC_executed=False)
