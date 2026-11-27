"""Source-bound scientific descriptors and explicitly incomplete rule applications.

No pixels, empirical cuts, physical identity decisions or ABC. A local profile
axis is not an astronomical source major axis; sample span is not arc coverage.
"""
from copy import deepcopy
import math

from .numeric_scene_contract import assert_blind
from .ordinary_case_graph import build_case_graph, resolve_graph_reference
from .ordinary_case_selection import digest
from .scientific_foundation import check_application, validate_foundation


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _positive(value):return _finite(value) and value>0


def _ratio(a,b):
    if not (_positive(a) and _positive(b)):return None
    value=a/b
    return value if math.isfinite(value) else None


def _axis_angle(xy,axis):
    if (not isinstance(axis,list) or len(axis)!=2 or not all(_finite(v) for v in axis)
            or not any(xy) or not any(axis)):return None
    # Normalize after scaling so both axis magnitude and sign are irrelevant.
    x,y=xy;rx=max(abs(x),abs(y));r=math.hypot(x/rx,y/rx)
    a,b=axis;scale=max(abs(a),abs(b));norm=math.hypot(a/scale,b/scale)
    dot=abs((-y/rx/r)*(a/scale/norm)+(x/rx/r)*(b/scale/norm))
    return math.degrees(math.acos(min(1.,max(0.,dot))))


def _span(angles):
    values=sorted(a for a in angles if a is not None)
    if not values:return None
    gaps=[b-a for a,b in zip(values,values[1:])]+[values[0]+360.-values[-1]]
    return max(0.,360.-max(gaps))


def rule_readiness(foundation):
    validate_foundation(foundation)
    descriptive={'SCI-SIGNAL','SCI-RAW-RESIDUAL','SCI-GEOMETRY','SCI-ARC','SCI-RING','SCI-COLOUR-READY'}
    bound={'SCI-DATA','SCI-COVERAGE','SCI-DEFINITIONS','SCI-MEMBERSHIP','SCI-SOURCE-PARTITION',
           'SCI-IMAGE-GROUPING','SCI-SCOPE','SCI-CORRELATION'}
    partial={'SCI-FOLD-CUSP','SCI-COMPACT','SCI-MIXED','SCI-COLOUR-SOURCE','SCI-MULTI-SOURCE',
             'SCI-FOREGROUND','SCI-ALTERNATIVES'}
    result={}
    for rid,rule in foundation['rules'].items():
        mode=('descriptive_operator' if rid in descriptive else 'existing_binding_contract' if rid in bound else
              'guarded_missing_or_partial_premises' if rid in partial else
              'deferred_calibration' if rid in {'SCI-GRADING','SCI-EVALUATION'} else 'existing_process_or_policy_contract')
        result[rid]=dict(title=rule['title'],mode=mode,source_ids=rule['source_ids'],
            scientific_compatibility_validated=False,numeric_policy=rule['numeric_policy'],
            note='Coverage of definitions/process is separate from scientific decision readiness; no new empirical cuts.')
    return result


def _compile(source,sid,foundation,proposals):
    graph=build_case_graph(source,sid,foundation,proposals=proposals)
    scene=graph['scene'];facts={};apps={};edges=[]
    def fact(fid,kind,members,values,refs,limitations,hypothesis_id=None):
        for ref in refs:
            resolve_graph_reference(graph,ref)
            parts=ref.split('.')
            if len(parts)>2 and parts[1]=='measurements' and parts[2] not in members:
                raise ValueError('Scientific operand outside scope')
        facts[fid]=dict(kind=kind,scope_members=list(members),hypothesis_id=hypothesis_id,
            values=deepcopy(values),source_refs=list(dict.fromkeys(refs)),limitations=limitations,
            correlation_group='EXPOSURE_1',independent_evidence_added=0)
    def refs(mid,section,fields):
        data=scene['measurements'][mid][section]
        result=[]
        for field in fields:
            if field not in data:continue
            value=data[field]
            if isinstance(value,list):result += [f'{sid}.measurements.{mid}.{section}.{field}.{i}' for i in range(len(value))]
            elif not isinstance(value,dict):result.append(f'{sid}.measurements.{mid}.{section}.{field}')
        return result
    def app(aid,rid,hid,members,fids,missing,allowed,subject_kind='LensSystemHypothesis',partition=None):
        operands=list(dict.fromkeys(r for fid in fids for r in facts[fid]['source_refs']))
        rule=foundation['rules'][rid]
        premises={name:dict(status='missing' if missing else 'established',refs=operands)
                  for name in rule['required_premises']}
        # Registered target/partition and a photometry definition are known even
        # when a distinguishing test or source-related photometry is missing.
        if rid=='SCI-ALTERNATIVES':
            premises['alternative_target_bound']=dict(status='established',refs=[r for fid in fids
                if facts[fid]['kind']=='alternative_comparison_frontier' for r in facts[fid]['source_refs']])
        if rid=='SCI-COLOUR-SOURCE':
            premises['same_source_partition_declared']=dict(status='established',refs=[r for fid in fids
                if facts[fid]['kind']=='declared_source_group' for r in facts[fid]['source_refs']])
        if rid=='SCI-COLOUR-READY':
            premises['photometry_definition_bound']=dict(status='established',refs=[sid+'.measurement_definitions.colour'])
        a=dict(subject_kind=subject_kind,scope_members=list(members),applicability='undetermined' if missing else 'applicable',
            premise_state='partial' if operands else 'unavailable',condition_state='unknown',calibration_state='uncalibrated'
            if rid=='SCI-GEOMETRY' else 'descriptive',conclusion='undetermined',stance='unknown',premises=premises,
            reason='Bound descriptive operands; scientific conclusion is not program-established. '+ '; '.join(missing))
        # Available means these premises are known, not that compatibility passed.
        if not missing and operands:a['premise_state']='available'
        check_application(foundation,rid,a)
        apps[aid]=dict(rule_id=rid,hypothesis_id=hid,scope_members=list(members),
            source_partition=partition,required_fact_ids=list(fids),missing_premises=missing,
            program_application=a,allowed_assessments=allowed,proposition=rule['allowed_propositions'][0],
            source_ids=rule['source_ids'],qualitative_opinion_is_verified=False)
        for fid in fids:edges.append(dict(source=fid,target=aid,relation='has_scientific_operand'))
        edges.append(dict(source=aid,target='H:'+hid,relation='scoped_scientific_question'))
    for mid,m in scene['measurements'].items():
        xy=m['relative_xy'];radius=math.hypot(*xy)
        positionrefs=[f'{sid}.measurements.{mid}.relative_xy.{i}' for i in range(2)]
        fact(f'F:{mid}:position','sample_position',[mid],dict(radius_px=radius,
            angle_deg=math.degrees(math.atan2(xy[1],xy[0]))%360 if radius else None),positionrefs,
            ['Fixed foreground light reference; not validated mass centre or source centroid.'])
        aperture=m['aperture'];measured=aperture.get('status')=='measured'
        sign=lambda v:(1 if v>0 else -1 if v<0 else 0) if measured and _finite(v) else None
        rawsign=sign(aperture.get('raw_contrast'));ressign=sign(aperture.get('residual_contrast'))
        fact(f'F:{mid}:views','same_aperture_view_comparison',[mid],dict(aperture=aperture,
            raw_sign=rawsign,residual_sign=ressign,
            sign_changed=rawsign!=ressign if rawsign is not None and ressign is not None else None),
            refs(mid,'aperture',list(aperture)),
            ['Same-exposure correlated views; nonpositive raw contrast is not absence of source.',
             'Sign agreement cannot establish multi-model robustness; positive residual cannot establish lens identity.'])
        tangent=m['tangent'];normal=m['normal'];profile_refs=[]
        for name,value in [('normal',normal),('tangent',tangent)]:profile_refs+=refs(mid,name,list(value))
        usable=lambda p:p.get('status')=='measured' and p.get('measurement_plane')=='native_profile_with_endpoint_baseline'
        profile=dict(normal=normal,tangent=tangent,
            hessian_axis_to_light_azimuth_deg=_axis_angle(xy,tangent.get('direction_xy')) if usable(tangent) else None,
            residual_axis_width_ratio=_ratio(tangent.get('residual_observed_width_px'),normal.get('residual_observed_width_px'))
                if usable(tangent) and usable(normal) else None,
            raw_axis_width_ratio=_ratio(tangent.get('raw_observed_width_px'),normal.get('raw_observed_width_px'))
                if usable(tangent) and usable(normal) else None,
            source_shape_applicability='not_established',curvature_measured=False)
        fact(f'F:{mid}:profiles','cached_local_profile_descriptors',[mid],profile,positionrefs+profile_refs,
            ['Hessian axis alignment is a local descriptor, not measured source major-axis alignment.',
             'Endpoint-baseline widths are observed local profile widths; no source elongation, PSF deconvolution or intrinsic width established.'])
        colour_refs=[]
        for band,record in m['colour'].items():
            for key,value in record.items():
                if not isinstance(value,(dict,list)):colour_refs.append(f'{sid}.measurements.{mid}.colour.{band}.{key}')
        if not colour_refs:colour_refs=[f'{sid}.measurements.{mid}.unit_id']
        fact(f'F:{mid}:colour','cached_colour_applicability',[mid],dict(bands=m['colour'],
            source_colour_status='not_established',source_colour_differences=None),colour_refs,
            ['Frozen source-colour applicability flags are not established; retain signed values, nulls and unavailable reasons.',
             'Do not compute source-colour agreement/conflict from foreground-mixed local colours.'])
    for p in graph['proposals']:
        hid=p['id'];members=p['members'];base=f'S:{hid}:'
        radii=[facts[f'F:{m}:position']['values']['radius_px'] for m in members]
        angles=[facts[f'F:{m}:position']['values']['angle_deg'] for m in members]
        geometry_id=f'F:{hid}:geometry'
        fact(geometry_id,'hypothesis_sample_geometry',members,dict(minimum_sample_radius_px=min(radii),
            maximum_sample_radius_px=max(radii),sample_enclosing_span_deg=_span(angles),
            origin_samples=sum(a is None for a in angles),continuous_arc_coverage_established=False,
            independent_image_count=None),[r for m in members for r in facts[f'F:{m}:position']['source_refs']],
            ['Circular span encloses only sampled positions; not arc aperture, observed azimuthal coverage, winding or a ring.'],hid)
        app(base+'geometry','SCI-GEOMETRY',hid,members,[geometry_id],[],
            ['qualitatively_compatible','qualitative_tension','unresolved'])
        profile_ids=[f'F:{m}:profiles' for m in members]
        view_ids=[f'F:{m}:views' for m in members]
        view_missing=(['One or more required same-aperture raw/residual values are not measured.']
                      if any(facts[fid]['values']['raw_sign'] is None or facts[fid]['values']['residual_sign'] is None
                             for fid in view_ids) else [])
        app(base+'views','SCI-RAW-RESIDUAL',hid,members,view_ids,view_missing,['requires_model_comparison','unresolved'])
        app(base+'arc','SCI-ARC',hid,members,profile_ids,['Applicable whole-structure shape/curvature not established by local profiles.'],
            ['unresolved','measurement_limited'])
        for key,rid,missing in [
            ('ring','SCI-RING','Measured continuous azimuthal coverage/gaps not established by sampled positions.'),
            ('fold_cusp','SCI-FOLD-CUSP','Qualified physical-image grouping/topology not established by processing samples.'),
            ('compact','SCI-COMPACT','Applicable compact-source shapes are not established by local profile widths.'),
            ('mixed','SCI-MIXED','Qualified compact/extended member roles not established.')]:
            app(base+key,rid,hid,members,[geometry_id]+profile_ids,[missing],['unresolved','measurement_limited'])
        # These three inputs contain no captured same-aperture alternative models.
        saved_models=[probe for probe in scene['probes'].values() if probe['tool']=='foreground_sensitivity']
        missing_models=('Captured models exist but are not mapped to this membership/same aperture by this compiler.'
                        if saved_models else 'No captured same-aperture alternate-model comparison is attached.')
        app(base+'models','SCI-FOREGROUND',hid,members,view_ids,[missing_models],['unresolved','measurement_limited'])
        for k,partition in enumerate(p['source_partitions']):
            for i,group in enumerate(partition['groups']):
                subset=group['members'];fids=[f'F:{m}:colour' for m in subset]
                partition_id=f'F:{hid}:partition:{partition["id"]}:{i}'
                fact(partition_id,'declared_source_group',subset,dict(partition_id=partition['id'],source_group_index=i,
                    declared_members=subset,physical_source_count=None),
                    [f'{sid}.registered_hypotheses.{hid}.source_partitions.{k}.groups.{i}.members.{j}' for j in range(len(subset))],
                    ['Declared source partition is a hypothesis, not established physical identity.'],hid)
                for key,rid in [('colour_ready','SCI-COLOUR-READY'),('colour','SCI-COLOUR-SOURCE')]:
                    app(base+key+':'+partition['id']+':'+str(i),rid,hid,subset,fids+[partition_id],
                        ['Applicable source-related photometry is not established for these members.'],
                        ['unresolved','measurement_limited'],subject_kind='SourcePartitionHypothesis',
                        partition=dict(id=partition['id'],group_index=i))
        for name in ('ordinary_neighbours_or_projection','intrinsic_galaxy_structure','foreground_or_measurement_bias'):
            alt=f'F:{hid}:alternative:{name}'
            fact(alt,'alternative_comparison_frontier',members,dict(name=name,comparison_test_state='not_performed',
                exclusion_established=False,distinguishing_measurement_missing=True),
                [f'{sid}.registered_hypotheses.{hid}.id'],
                ['Available descriptors can motivate comparisons but do not execute a distinguishing test.'],hid)
            selected=([geometry_id]+profile_ids if name=='ordinary_neighbours_or_projection' else
                      profile_ids+[geometry_id] if name=='intrinsic_galaxy_structure' else view_ids+profile_ids)
            app(base+'alt:'+name,'SCI-ALTERNATIVES',hid,members,[alt]+selected,
                ['No distinguishing comparison has been executed.'],['unresolved','comparison_needed'],subject_kind='AlternativeExplanation')
    result=dict(schema='scientific_evidence_nodes_v1',scene_id=sid,source_digest=graph['source_digest'],
        graph_digest=digest(graph),public_scene_digest=digest(scene),
        base_program_applications_digest=digest({k:v for k,v in graph['nodes'].items() if v['kind']=='RuleApplication'}),
        foundation_digest=digest(foundation),scientific_rules_digest=digest(foundation['rules']),proposals=deepcopy(graph['proposals']),
        facts=facts,applications=apps,dependency_edges=edges,rule_readiness=rule_readiness(foundation),
        program_empirical_values={},new_measurements=0,actual_model_calls=0,ABC_status='not_executed',
        scientific_compatibility_validated=False)
    assert_blind(result)
    return result


def compile_scientific_evidence(source,sid,foundation,proposals=None):
    return _compile(source,sid,foundation,proposals)


def validate_scientific_evidence(packet,source,sid,foundation):
    expected=_compile(source,sid,foundation,packet.get('proposals'))
    if packet!=expected:raise ValueError('Scientific evidence differs from source-bound reconstruction')
    return dict(valid=True,facts=len(packet['facts']),applications=len(packet['applications']),
                scientific_compatibility_validated=False,ABC_executed=False)
