"""Same-run current-mask grading; no reference labels enter this module."""
import contextlib,io,json
from .existing_rule_grading import make_document,evaluate_document
from .shadow_grading import grade_run
from .multiband import clean
from expert_agent.core.llm_client import atomic_json
from expert_agent.autonomous_visual.algorithms import file_sha


def apply_foreground_quality(doc,quality,fresh):
    if quality:
        doc.data_quality.model_success=bool(quality['model_success'])
        doc.data_quality.model_method=quality['model_method']
        doc.data_quality.flags=list(quality.get('flags',[]))+(['b_fresh_traditional_foreground'] if fresh else ['b_verified_traditional_cache'])
        doc.supplementary_diagnostics['b_actual_foreground_quality']=quality
    elif fresh:
        # Absence of a success receipt is not a successful fit.
        doc.data_quality.model_success=False
        doc.data_quality.flags=['b_fresh_foreground_quality_unknown']


def finalize_legacy(tools,grading,complete):
    s=tools.s;out=s.directory/'grading';out.mkdir(exist_ok=True);rows=[];errors=[]
    # Only explicit final current-version selections, never fall back to drafts.
    ids=grading['preferred_systems'] if complete else []
    if tools.colour:tools.colour.protected_support=__import__('numpy').logical_or.reduce(list(s.masks.values()))
    for hid in ids:
        try:
            groups={iid:s.relations['images'][iid] for iid in s.relations['systems'][hid]}
            masks={sid:s.masks[sid] for sid in s.active}
            doc,bindings=make_document(s.arrays,masks,s.center,groups,tools._psf(),tools.foreground_method)
            apply_foreground_quality(doc,tools.foreground_quality,tools.fresh_foreground)
            if tools.colour and tools.colour.foreground_galaxy:
                from expert_agent.schemas.observation import ForegroundGalaxyObservation
                doc.foreground_galaxy=ForegroundGalaxyObservation.model_validate(tools.colour.foreground_galaxy)
            colours=tools.colour.measure(s.arrays,{iid:__import__('numpy').logical_or.reduce([masks[k] for k in group]) for iid,group in groups.items()},s.center,tools._psf(),tools.foreground_method) if tools.colour else dict(status='unavailable',reason='raw_multiband_not_bound')
            doc.supplementary_diagnostics['multiband']=colours
            atomic_json(out/(hid+'_observation.json'),clean(doc.model_dump(mode='json')))
            with contextlib.redirect_stdout(io.StringIO()):result=evaluate_document(doc)
            result.update(system_id=hid,mask_version=s.version,mask_bindings=bindings,colour_cache_key=colours.get('cache_key'))
            target=out/(hid+'_assessment.json');atomic_json(target,clean(result))
            rows.append(dict(system_id=hid,mask_version=s.version,grade=result['grade'],rationale=result['rationale'],
                primary_A_blocks=result['primary_A_blocks'],document_sha256=result['document_sha256'],mask_bindings=bindings,
                evidence_file='grading/'+target.name,evidence_sha256=file_sha(target),rules_engine=result['engine'],
                colour_status=colours.get('status'),colour_cache_key=colours.get('cache_key')))
        except Exception as exc:errors.append(dict(system_id=hid,error=type(exc).__name__,detail=str(exc)[:800]))
    state=json.loads((s.directory/'state.json').read_text(encoding='utf8'))
    # Empty preferred list must not silently pick an earlier system node.
    if not ids:state['nodes']['system']=dict(decision=dict(outcome='incomplete',ids=[]))
    colour=tools.colour.audit if tools.colour else dict(status='unavailable')
    shadow=grade_run(state,grading,colour,rows)
    shadow.update(mask_version=s.version,input_bundle_sha256=tools.input_bundle_sha256,
        raw_input_sha256=tools.colour.audit['source_sha256'] if tools.colour else None,
        workflow_completed=complete,read_only_post_run=False,same_run=True,errors=errors,
        expert_reference_used=False,calibrated=False)
    atomic_json(s.directory/'shadow_grade.json',clean(shadow));return shadow


def finalize(tools,grading,complete):
    """Final frozen rating from new-run measurements; no silent legacy fallback."""
    from .final_rating.adapter import grade_saved,ENGINE
    from .shadow_grading import _official
    s=tools.s;colour=getattr(tools,'colour',None)
    try:
        if not complete or not grading.get('preferred_systems'):
            result=dict(shadow_grade='insufficient',grade_status='not_ready',reason_code='incomplete_workflow',rules_engine=ENGINE,calibrated=True,expert_reference_used=False,errors=[])
        else:
            if colour:
                colour.protected_support=__import__('numpy').logical_or.reduce(list(s.masks.values()))
                selected_members=sorted({sid for hid in grading['preferred_systems'] for iid in s.relations['systems'][hid] for sid in s.relations['images'][iid]})
                colour.measure(s.arrays,{sid:s.masks[sid] for sid in selected_members},s.center,tools._psf(),tools.foreground_method)
            result=grade_saved(s.directory,preferred=grading['preferred_systems'])
    except Exception as exc:
        result=dict(shadow_grade='insufficient',grade_status='grading_failed',reason_code='final_rating_measurements_failed',rules_engine=ENGINE,calibrated=True,expert_reference_used=False,
            errors=[dict(error=type(exc).__name__,detail=str(exc)[:800])],reason='新评级测量失败；未退回旧评级。')
    result['official_grade']=_official(grading)
    result['colour']=clean(colour.audit) if colour else dict(status='unavailable')
    atomic_json(s.directory/'shadow_grade.json',clean(result));return result
