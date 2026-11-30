"""B-only adapter to existing measurements, rules, and expert workflow.

No detection or foreground fit is run here. No old Observation/grade is loaded.
"""
from dataclasses import asdict
from pathlib import Path
import hashlib,json
import numpy as np
from expert_agent.core.config import VisionConfig,ReasoningConfig
from expert_agent.core.state import ExpertState
from expert_agent.core.workflow import ExpertWorkflow
from expert_agent.core.scientific_rule_registry import load_rule_catalog,catalog_digest
from expert_agent.schemas.observation import ObservationDocument,DataQuality,Provenance,SceneGeometryObservation
from expert_agent.vision.structure_measurement import ImageContext,MeasurementContext,measure_structure,context_trace


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def evaluate_document(document):
    # The shared workflow never receives catalogue/expert labels from B inputs.
    state=ExpertWorkflow().run(ExpertState(observation_document=document))
    assessment=state.expert_assessment
    conditions=next(e['content'] for e in state.reasoning_trace if e['action']=='decision_conditions')
    catalog=load_rule_catalog();refs=[]
    knowledge=Path(__file__).resolve().parents[2]/'src/expert_agent/knowledge'
    for name in ('lens_geometry','arc_morphology','artifacts_subtraction','intrinsic_galaxy_morphology','color_multiband'):
        p=knowledge/(name+'.md');raw=p.read_bytes()
        refs.append(dict(topic=name,path=str(p),sha256=hashlib.sha256(raw).hexdigest(),
            excerpt='\n'.join(raw.decode('utf8').splitlines()[:9]),role='interpretation_reference_not_measurement_or_grade_vote'))
    boundary=conditions.get('geometry_boundary_shadow',{})
    return dict(engine='expert_agent.core.workflow.ExpertWorkflow',grade=assessment.vote_category if assessment.vote_category in ('A','B','C','X') else 'insufficient',
        rationale=assessment.assessment_rationale,assessment=assessment.model_dump(mode='json'),
        decision_conditions=conditions,audit=state.decision_audit.model_dump(mode='json'),
        configuration_evidence=state.configuration_local_evidence,document_sha256=digest(document.model_dump(mode='json')),
        rule_catalog=dict(version=catalog['version'],sha256=catalog_digest(catalog),
            abc_mapping=catalog['abc_mapping'],role='scientific_meanings_reference; executable_mapping_is_ExpertWorkflow'),
        knowledge_references=refs,knowledge_read_by_LLM=False,
        primary_A_blocks=boundary.get('blocking_reasons',[])+boundary.get('confidence_blocking_reasons',[]),
        rule_config=asdict(ReasoningConfig()),independent_validation=False)


def make_document(arrays,masks,center,image_groups,psf,foreground_method):
    if not image_groups or len(image_groups)!=len(set(image_groups)):raise ValueError('Distinct image hypotheses required')
    center=tuple(map(float,center));shape=np.asarray(arrays['data']).shape
    if shape!=(300,300):raise ValueError('Requires bound native300 image')
    all_support=np.logical_or.reduce([np.asarray(m,bool) for m in masks.values()])
    cfg=VisionConfig();seen=np.zeros(shape,bool);structures=[];bindings={};contexts={}
    image=ImageContext(shape,center,arrays,comparison_success=False)
    for iid,members in sorted(image_groups.items()):
        if not members or len(members)!=len(set(members)) or not set(members)<=set(masks):raise ValueError('Unknown/repeated S in image')
        mask=np.logical_or.reduce([masks[s] for s in members])
        if (mask&seen).any():raise ValueError('H images reuse source pixels')
        seen|=mask
        context=MeasurementContext(comparison_threshold=cfg.structure_snr_low,inner_radius=cfg.ring_inner_px,
            core_radius=cfg.near_core_radius_px,psf_fwhm=float(psf),control_exclusion=all_support,
            threshold_levels=None,survival_min_area=cfg.snr_min_area,survival_domain=None,
            structure_id=iid,candidate_ids=(iid,),flags=('b_current_exact_image_union','physical_identity_hypothesis_not_confirmed'))
        measured,*_=measure_structure(mask,image,context);structures.append(measured)
        contexts[iid]=context_trace(context)
        bindings[iid]=dict(structures=sorted(members),pixels=int(mask.sum()),mask_sha256=hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest())
    rms=np.asarray(arrays['rms']);data=np.asarray(arrays['data']);res=np.asarray(arrays['residual'])
    valid=np.isfinite(data)&np.isfinite(rms)&(rms>0)&np.isfinite(res)
    if not valid.any():raise ValueError('No valid raw/RMS/residual pixels')
    # A successful cache is not an independently refitted comparison model.
    nominal=float(np.median(rms[valid]));scatter=float(1.4826*np.median(abs(res[valid]-np.median(res[valid]))))
    bins=set().union(*(s.occupied_angle_bins_5deg for s in structures));radii=np.array([s.median_radius_px for s in structures])
    angles=[s.tangential_misalignment_deg for s in structures if s.tangential_misalignment_deg is not None]
    doc=ObservationDocument(object_id='B_anonymous_current_H',input_path='B_hash_bound_raw',input_format='fits',band='VIS',image_shape=shape,nucleus_xy=center,
        data_quality=DataQuality(usable=bool(valid[seen].all()),supplied_rms=True,finite_fraction=float(valid.mean()),
            background_median=float(np.median(data[valid])),background_rms=nominal,model_method=foreground_method,model_success=True,
            residual_median=float(np.median(res[valid])),residual_robust_rms=scatter,flags=['b_reused_verified_traditional_foreground']),
        structures=structures,scene_geometry=SceneGeometryObservation(structure_count=len(structures),
            common_radius_cv=float(radii.std()/radii.mean()) if radii.mean()>0 else None,total_angular_coverage_deg=5*len(bins),
            mean_tangential_misalignment_deg=float(np.mean(angles)) if angles else None,
            tangential_alignment_fraction=float(np.mean(np.array(angles)<=ReasoningConfig().tangential_misalignment_max_deg)) if angles else None),
        supplementary_diagnostics=dict(psf_fwhm_px=float(psf),multiband=dict(status='not_measured',reason='B run has not measured calibrated per-image colour'),
            b_image_bindings=bindings,b_measurement_context=contexts),
        limitations=['H members are proposed, not confirmed same-source images.','No independent comparison foreground is available.',
            'Unknown colour/persistence is not negative evidence.','Nominal RMS excludes correlated noise, foreground uncertainty and selection effects.'],
        provenance=Provenance(pipeline='B_exact_H_adapter',parameters=dict(measurement=asdict(cfg),comparison_model_fabricated=False)))
    return doc,bindings
