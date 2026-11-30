import json


def test_vis_only_colour_is_unavailable_and_never_grade_support():
    from experiments.hybrid_line_b.colour_evidence import audit_bundle
    out=audit_bundle({'images':[{'image_type':'VIS'},{'image_type':'RMS'}]})
    assert out['status']=='unavailable'
    assert out['grade_effect']=='none'
    assert out['bands']==['VIS']


def test_multiband_colour_is_measurement_input_not_visual_guess():
    from experiments.hybrid_line_b.colour_evidence import audit_bundle
    out=audit_bundle({'images':[{'image_type':'VIS'},{'image_type':'Y'},{'image_type':'J'}]})
    assert out['status']=='available'
    assert out['bands']==['J','VIS','Y']
    assert out['grade_effect']=='pending_quality_control'
    assert out['pair_status']=='not_measured'


def test_euclid_NIR_names_and_unavailable_planes_are_handled():
    from experiments.hybrid_line_b.colour_evidence import audit_bundle
    out=audit_bundle({'images':[dict(image_type='VIS'),dict(image_type='NIR_Y'),dict(image_type='NIR_J')]})
    assert out['status']=='available' and out['science_band_count']==3
    assert audit_bundle({'images':[dict(image_type='VIS'),dict(image_type='NIR_Y',status='missing')]})['status']=='unavailable'


def test_shadow_grade_is_separate_from_official_grade():
    from experiments.hybrid_line_b.shadow_grading import grade_run
    state={'version':0,'nodes':{'system':{'status':'completed','decision':{
        'outcome':'selected','ids':['H1'],'reason_codes':['evidence_insufficient'],
        'uncertainties':['missing colour']}}}}
    grading={'preferred_systems':['H1'],'status':'awaiting_calibration','ABC':None}
    out=grade_run(state,grading,{'status':'unavailable'})
    assert out['shadow_grade']=='insufficient'
    assert out['official_grade']['status']=='not_loaded'
    assert out['shadow_grade']!='A'
    assert 'colour_unavailable' in out['missing_evidence']


def test_multiple_retained_systems_are_not_automatically_c():
    from experiments.hybrid_line_b.shadow_grading import grade_run
    state={'version':0,'nodes':{'system':{'status':'completed','decision':{
        'outcome':'selected','ids':['H1','H2'],'reason_codes':['investigation_complete'],
        'uncertainties':[]}}}}
    out=grade_run(state,{'preferred_systems':['H1','H2']},{'status':'unavailable'})
    assert out['shadow_grade']=='insufficient'
    assert out['reason_code']=='measured_rule_results_missing'


def test_only_explicit_equal_alternative_yields_c():
    from experiments.hybrid_line_b.shadow_grading import grade_run
    state={'version':0,'nodes':{'system':{'status':'completed','decision':{
        'outcome':'selected','ids':['H1','H2'],'reason_codes':['investigation_complete'],
        'uncertainties':[]}}}}
    out=grade_run(state,{'preferred_systems':['H1','H2'],'equally_strong_alternative':True},{'status':'unavailable'})
    assert out['shadow_grade']=='insufficient'  # Unverified flags cannot determine ABC.


def test_explicit_official_grade_is_display_only():
    from experiments.hybrid_line_b.shadow_grading import grade_run
    state={'version':0,'nodes':{'system':{'status':'completed','decision':{
        'outcome':'selected','ids':['H1'],'reason_codes':['investigation_complete'],
        'uncertainties':[]}}}}
    out=grade_run(state,{'preferred_systems':['H1'],'reference_grade':'A'},{'status':'unavailable'})
    assert out['official_grade']=={'status':'loaded','grade':'A','source':'grading_input.reference_grade'}
    assert out['shadow_grade']=='insufficient'


def test_existing_rules_match_existing_workflow_without_label_inputs():
    from experiments.hybrid_line_b.existing_rule_grading import evaluate_document
    from tests.test_missing_evidence_policy import fold,assess
    doc=fold();expected=assess(doc)[0].expert_assessment.vote_category
    result=evaluate_document(doc)
    assert result['grade']==expected
    assert result['engine']=='expert_agent.core.workflow.ExpertWorkflow'
    assert result['rule_catalog']['version']
    assert result['knowledge_references'] and not result['knowledge_read_by_LLM']


def test_exact_H_adapter_preserves_measured_tangential_scene_and_rejects_overlap():
    import numpy as np
    import pytest
    from experiments.hybrid_line_b.existing_rule_grading import make_document
    m=np.zeros((300,300),bool);m[145:156,174:176]=True
    n=np.zeros_like(m);n[145:156,124:126]=True
    data=np.ones(m.shape);data[m|n]=10
    arrays=dict(data=data,rms=np.ones(m.shape),residual=data-1)
    doc,_=make_document(arrays,{'S1':m,'S2':n},[150,150],{'I1':['S1'],'I2':['S2']},3.,'traditional_verified')
    assert doc.scene_geometry.mean_tangential_misalignment_deg is not None
    assert doc.scene_geometry.tangential_alignment_fraction==1.
    assert doc.foreground_model_comparison is None
    with pytest.raises(ValueError,match='reuse'):
        make_document(arrays,{'S1':m,'S2':n},[150,150],{'I1':['S1'],'I2':['S1','S2']},3.,'traditional_verified')


def test_grade_display_distinguishes_missing_official_and_shadow_results():
    from experiments.hybrid_line_b.shadow_grading import display_payload
    view=display_payload({'shadow_grade':'B','official_grade':{'status':'not_loaded'}})
    assert view['official_grade']['status']=='not_loaded'
    assert view['shadow_grade']=='B' and view['comparison']=='unknown'


def test_rejecting_selected_H_does_not_reject_the_whole_object():
    from experiments.hybrid_line_b.shadow_grading import grade_run
    state=dict(version=0,nodes={'system':{'decision':dict(outcome='selected',ids=['H1'],version=0)}})
    result=grade_run(state,{},dict(status='unavailable'),[dict(system_id='H1',mask_version=0,grade='X')])
    assert result['shadow_grade']=='insufficient'
    assert result['per_hypothesis'][0]['grade']=='X'
