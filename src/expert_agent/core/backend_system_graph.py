"""Numeric backend over retained observations; no identity classifier or grades.

Candidate retrieval is deliberately uncalibrated and budgeted. All measurements,
including T and signed values, remain queryable regardless of retrieval rank.
"""
from copy import deepcopy
from itertools import combinations
import math

from .numeric_scene_contract import assert_blind, leaf
from .uncertain_observation_graph import build_observation_graph


def adapt_observations(scene, psf, foreground_context, exposure_group):
    graph, index = build_observation_graph(scene, psf, foreground_context)
    graph['schema'] = 'backend_observation_v1'
    # The existing graph intentionally compacts some fields. Keep its complete
    # numeric parent too: mask sums, spine provenance, colour operands, etc.
    graph['retained_numeric_observation'] = deepcopy(scene)
    for mid, bound in index.items():
        graph['measurements'][mid]['retained_source_reference'] = (
            f'retained_numeric_observation.units.{bound["source_unit_id"]}.local_samples.{bound["source_local_id"]}')
    for old_id, uid in zip(scene['units'],graph['units']):
        graph['units'][uid]['retained_source_unit']=old_id
    graph['source_contract'] = dict(policy='frozen_all100_BWT', exposure_group=exposure_group,
        coordinates='native_pixel_xy_relative_to_fixed_foreground_center',
        sky_orientation_established=False, discovery_recall_validated=False,
        cached_values_are_historical=True, source_physical_identities_validated=False)
    graph['tools'].update(available=graph['tools']['available']+['measure_path'],
        maximum_requests_per_round=2,maximum_rounds=1,maximum_path_vertices=64,
        query_domain_definition='probe_centers_in_analysis_domain; controls_use_bound_full_native_plane')
    assert_blind(graph)
    return graph, index


def _geometry(graph):
    facts = {}
    for a, b in combinations(graph['measurements'], 2):
        pa, pb = (graph['measurements'][m]['relative_xy'] for m in (a, b))
        ra, rb = math.hypot(*pa), math.hypot(*pb)
        angle = math.degrees(math.acos(max(-1., min(1., sum(x*y for x,y in zip(pa,pb))/(ra*rb))))) if ra*rb else None
        colours={}
        for band in graph['measurements'][a]['colour'].keys() & graph['measurements'][b]['colour'].keys():
            ca,cb=(graph['measurements'][m]['colour'][band].get('raw_local_colour_mag') for m in (a,b))
            colours[band]=dict(raw_local_colour_difference_mag=ca-cb if ca is not None and cb is not None else None,
                source_colour_consistency_established=False,reason='foreground_mixed_or_nonpositive_contrast; shared_VIS')
        facts[f'P{len(facts)+1:05d}'] = dict(members=[a,b], distance_px=math.dist(pa,pb),
            radius_a_px=ra, radius_b_px=rb, radius_difference_px=abs(ra-rb),
            angular_separation_deg=angle, kind='sampling_position_geometry',
            same_source_established=False, same_system_established=False,
            alignment_with_center_is_lensing_proof=False,paired_colour=colours)
    return facts


def analyse_systems(graph, sid='S', candidate_budget=4):
    if not isinstance(candidate_budget,int) or not 1 <= candidate_budget <= 16:
        raise ValueError('Bounded development candidate budget required')
    facts = _geometry(graph)
    result = dict(schema='backend_system_evidence_v1', relation_facts=facts,
        candidate_systems={}, evidence={}, probe_updates={},
        coverage_interpretation='unlocated_signal_not_excluded',
        candidate_policy='uncalibrated_numeric_retrieval_no_acceptance_threshold',
        candidates_are_exhaustive=False, candidate_budget=candidate_budget,
        abc_mapping='not_executed', independent_evidence_score=None)
    group = graph['source_contract']['exposure_group']

    def evidence(question, stance, text, refs, members=(), hypotheses=()):
        key=f'E{len(result["evidence"])+1:05d}'
        result['evidence'][key]=dict(question=question, stance=stance, text=text,
            refs=refs, members=list(members), hypotheses=list(hypotheses),
            correlation_group=group, independent_votes=0,
            limitations='Shared exposure/foreground; nominal noise omits covariance and foreground fit error.')
        return key

    # Unknown discovery coverage is evidence about a missing premise, not
    # counterevidence to lensing. This holds for every case, including empty ones.
    evidence('discovery_completeness','unknown','Unlocated signals remain possible; no absence conclusion.',
        [f'{sid}.coverage.source_recall_established'])
    for mid, m in graph['measurements'].items():
        base=f'{sid}.measurements.{mid}'; ap=m['aperture']
        if ap.get('status')=='measured' and ap.get('residual_contrast') is not None:
            positive=ap['residual_contrast']>0
            evidence('positive_local_residual','supports' if positive else 'opposes',
                'Signed local residual contrast; not a source identity or lens verdict.',
                [base+'.aperture.residual_contrast'],[mid])
            if ap.get('raw_contrast') is not None and ap['raw_contrast']<=0<ap['residual_contrast']:
                evidence('positive_contrast_without_subtraction','opposes',
                    'This aperture becomes positive after subtraction; source reality remains unresolved.',
                    [base+'.aperture.raw_contrast',base+'.aperture.foreground_contrast',base+'.aperture.residual_contrast'],[mid])
        else:
            evidence('local_photometry','unknown','Measurement unavailable, not evidence of absence.',
                [base+'.aperture.status'],[mid])
        for band, colour in m['colour'].items():
            evidence('isolated_source_colour','unknown',
                'Existing same-aperture paired photometry is retained; foreground-mixed colour is not source colour.',
                [base+f'.colour.{band}.source_colour_established'],[mid])

    # All local positions participate, even within a single B and within T.
    # Ranking is a query/proposal budget, never a calibrated physical condition.
    def rank(item):
        _,p=item
        angle=p['angular_separation_deg']
        return (p['radius_difference_px']/graph['psf_fwhm_px'] +
                (abs(180-angle)/180 if angle is not None else 2), item[0])
    ranked=sorted(facts.items(),key=rank)
    selected=ranked[:candidate_budget]
    # Explicitly retain a within-parent split alternative when present. This
    # prevents a connected parent footprint from defining the image count.
    within=[item for item in ranked if graph['measurements'][item[1]['members'][0]]['unit_id']==graph['measurements'][item[1]['members'][1]]['unit_id']]
    if within and within[0] not in selected:
        selected=(selected[:candidate_budget-1]+[within[0]])
    if not selected and graph['measurements']:
        selected=[(None,dict(members=[next(iter(graph['measurements']))]))]
    for pid,pair in selected:
        hid=f'H{len(result["candidate_systems"])+1:02d}'; members=pair['members']
        parents=sorted({graph['measurements'][m]['unit_id'] for m in members})
        h=dict(members=members,parent_processing_units=parents,status='unresolved',
            interpretation='Possible jointly lensed local observations; a proposal for testing, not physical grouping.',
            same_background_source='unresolved', same_lens_system='unresolved',
            physical_ring='not_established',member_count_is_image_count=False,
            nonmembers={m:'pending_other_combinations; no contaminant identity assigned' for m in graph['measurements'] if m not in members},
            competing_explanations=['ordinary_neighbours_or_projection','foreground_structure_or_subtraction_bias','noise_or_measurement_inadequacy'],
            unresolved_questions=['resolved_tangential_source_shape','foreground_mixed_photometry',
                                 'joint_lens_mapping_or_source_consistency','unobserved_extensions'], evidence_ids=[],probe_evidence_ids=[],
            interpretation_facets={},source_partitions=['one_background_source_possible','multiple_background_sources_possible'])
        result['candidate_systems'][hid]=h
        h['evidence_ids'].extend(k for k,e in result['evidence'].items() if set(e['members']) & set(members))
        if pid:
            h['relation_fact']=pid
            h['evidence_ids'].append(evidence('relative_sampling_geometry','supports',
                'Separation and radial difference measured; numerical retrieval is not a lens compatibility test.',
                [f'{sid}.backend.relation_facts.{pid}.{k}' for k in ('distance_px','radius_difference_px','angular_separation_deg')],members,[hid]))
        h['evidence_ids'].append(evidence('lensing_identity','unknown',
            'Geometry, signed contrast and processing contact do not establish a common source or lens system.',
            [f'{sid}.measurements.{m}.physical_source_identity' for m in members],members,[hid]))

    for qid, probe in graph['probes'].items():
        ans=probe['answer'];base=f'{sid}.probes.{qid}.answer'
        args=probe.get('arguments',{})
        targets=([[v['x'],v['y']] for v in args.get('vertices',[])] if probe['tool']=='measure_path'
                 else ([args['relative_xy']] if 'relative_xy' in args else []))
        addressed=[m for m,v in graph['measurements'].items() if any(math.dist(v['relative_xy'],p)<1e-8 for p in targets)]
        if 'measurement_id' in args:addressed=[args['measurement_id']]
        update=dict(tool=probe['tool'],status=ans['status'], system_membership_changed=False,
            explanation='Measurement narrows this question; physical identity remains unresolved.', evidence_ids=[])
        update['addressed_measurements']=addressed
        result['probe_updates'][qid]=update
        if probe['tool']=='measure_path':
            samples=ans.get('samples',[])
            usable=[(i,s['measurement']) for i,s in enumerate(samples) if s['status']=='measured']
            update.update(measured_samples=len(usable),unavailable_samples=len(samples)-len(usable),
                negative_samples=sum(a['residual_contrast']<=0 for _,a in usable),
                residual_contrast_min=min((a['residual_contrast'] for _,a in usable),default=None),
                residual_contrast_max=max((a['residual_contrast'] for _,a in usable),default=None),
                nominal_snr_min=min((a['nominal_residual_snr'] for _,a in usable),default=None),
                observed_continuity='not_established', full_ring='not_established')
            if usable:
                refs=[f'{base}.samples.{i}.measurement.residual_contrast' for i,_ in usable]
                update['evidence_ids'].append(evidence('positive_contrast_at_all_sampled_path_positions',
                    'opposes' if update['negative_samples'] else ('supports' if len(usable)==len(samples) else 'unknown'),
                    'Pointwise path apertures only; sampling and a positive sign do not establish continuous emission or a physical ring.',refs))
            update['evidence_ids'].append(evidence('physical_emission_continuity','unknown',
                'Requested paths, control-annulus curvature and shared foreground do not resolve physical continuity.',[base+'.status']))
            update['explanation']=(f'{len(usable)} sampled positions measured; {update["negative_samples"]} nonpositive and '
                f'{update["unavailable_samples"]} unavailable. Pointwise positivity is '
                + ('contradicted on this requested path.' if update['negative_samples'] else 'measured only where available.')
                + ' Physical continuity, source identity and full-ring status remain unresolved.')
        elif probe['tool']=='foreground_sensitivity' and ans['status']=='measured':
            vals=[m['aperture']['residual_contrast'] for m in ans['models'] if m['aperture']['status']=='measured']
            update.update(model_contrast_min=min(vals,default=None),model_contrast_max=max(vals,default=None),
                available_models=len(vals),total_models=len(ans['models']),unavailable_models=len(ans['models'])-len(vals),models_are_independent=False)
            sign=('changes_sign' if vals and min(vals)<=0<max(vals) else
                  ('partially_measured' if len(vals)<len(ans['models']) else
                   ('all_positive' if vals and min(vals)>0 else ('all_nonpositive' if vals else 'unavailable'))))
            update['contrast_sign_across_models']=sign
            update['explanation']=f'{len(vals)}/{len(ans["models"])} captured models measured: local contrast sign is {sign}; range is sensitivity only. No source or system identity established.'
            update['evidence_ids'].append(evidence('calibrated_foreground_error','unknown',
                'Captured alternatives share exposure and fitting assumptions; range is sensitivity, not a posterior or independent votes.',
                [base+'.models_are_independent',base+'.calibrated_error_or_probability']))
            if vals:
                update['evidence_ids'].append(evidence('positive_contrast_across_captured_models',
                    'supports' if sign=='all_positive' else ('opposes' if min(vals)<=0 else 'unknown'),
                    'Sign robustness is limited to these captured, correlated foreground models at this exact aperture.',
                    [f'{base}.models.{i}.aperture.residual_contrast' for i,m in enumerate(ans['models']) if m['aperture']['status']=='measured'],addressed))
        else:
            update['evidence_ids'].append(evidence('measurement_adequacy','unknown',
                'Tool result retained with its scope; unavailable or mixed measurements do not determine identity.',[base+'.status']))
            if probe['tool']=='cached_colour' and ans['status']=='measured':
                bands=ans.get('bands',{})
                mags={b:v.get('raw_local_colour_mag') for b,v in bands.items()}
                update['available_raw_local_magnitudes']=mags
                update['explanation']=f'Cached exact-position paired photometry retained for {len(bands)} bands; {sum(v is not None for v in mags.values())} formal local colours. Foreground-mixed source colour remains unknown.'
        for h in result['candidate_systems'].values():
            overlap=sorted(set(h['members']) & set(addressed))
            if overlap:
                h['probe_evidence_ids'].extend(update['evidence_ids'])
                h['interpretation_facets'][qid]=dict(addressed_members=overlap,summary=update['explanation'],
                    scope='query_specific_only; not all candidate members or its entire source',evidence_ids=update['evidence_ids'])
    assert_blind(result)
    return result


def validate_backend(graph, sid='S'):
    assert_blind(graph)
    a=graph['backend'];packet={'scenes':{sid:graph}}
    for h in a['candidate_systems'].values():
        if not h['members'] or not set(h['members'])<=set(graph['measurements']):raise ValueError('Unbound system member')
        if h['same_background_source']!='unresolved' or h['same_lens_system']!='unresolved' or h['physical_ring']!='not_established':
            raise ValueError('Uncalibrated physical conclusion')
        if h['member_count_is_image_count'] is not False:raise ValueError('Processing count is not image count')
        if set(h['members']) | set(h['nonmembers']) != set(graph['measurements']):raise ValueError('Lost observations')
        if any(k not in a['evidence'] for k in h['evidence_ids']):raise ValueError('Missing hypothesis evidence')
    count=0
    for e in a['evidence'].values():
        if e['stance'] not in ('supports','opposes','unknown') or not e['refs']:raise ValueError('Unbound evidence')
        if e['question'] in ('lensing_identity','same_background_source','same_lens_system','physical_ring') and e['stance']!='unknown':raise ValueError('Local facts do not certify identity')
        if e['correlation_group']!=graph['source_contract']['exposure_group'] or e['independent_votes']!=0:
            raise ValueError('Same exposure cannot create independent votes')
        values=[]
        for ref in e['refs']:values.append(leaf(packet,ref,sid));count+=1
        if e['question']=='positive_local_residual':
            if len(values)!=1 or not isinstance(values[0],(int,float)) or e['stance']!=('supports' if values[0]>0 else 'opposes'):
                raise ValueError('Contrast sign claim disagrees with measurement')
    return dict(valid=True,scalar_references=count,physical_identity_validated=False)
