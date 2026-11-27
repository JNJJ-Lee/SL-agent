def test_only_predeclared_current_batch_runs_are_recommended():
    from experiments.hybrid_line_b.reading_guide import annotate
    rows=[dict(case='C030',name='C030_r1',dataset='joint_arc_20261126'),
          dict(case='C030',name='C030_r4',dataset='joint_arc_20261126'),
          dict(case='C104',name='C104_r1',dataset='arc_deblend_20261126')]
    annotate(rows)
    assert [r['recommended'] for r in rows]==[False,True,False]
    assert rows[1]['reading_guide']['result'] and '前景' in rows[1]['reading_guide']['foreground']


def test_closure_replaces_per_case_legacy_recommendation_and_uses_actual_decisions():
    from experiments.hybrid_line_b.reading_guide import annotate
    rows=[dict(case='C104',name='C104_r1',dataset='joint_arc_20261126'),
          dict(case='C030',name='C030_r4',dataset='joint_arc_20261126'),
          dict(case='C104',name='C104_r1',dataset='closure_batch_20261126',stages=[
              dict(id='stitch',status='completed',selection_summary=dict(outcome='deferred',selected=[])),
              dict(id='system',status='incomplete',selection_summary=dict(outcome='incomplete',selected=[]))])]
    annotate(rows)
    assert [r['recommended'] for r in rows]==[False,True,True]
    guide=rows[-1]['reading_guide']
    assert '主动暂缓' in guide['result'] and '未完成' in guide['result']
    assert '两小块' not in guide['result'] and '尚无参考评估' in guide['problem']


def test_closure_reference_and_frozen_audit_are_labelled_by_available_evidence():
    from experiments.hybrid_line_b.reading_guide import annotate
    row=dict(case='C030',name='C030_r1',dataset='closure_batch_20261126',reference={'evaluation':{'valid':False}},
        stages=[dict(id='foreground',foreground_story={'is_replay':True,'is_reused_audit':True}),
                dict(id='stitch',status='completed',selection_summary=dict(outcome='reused',selected=[{'id':'I1'}]))])
    annotate([row])
    assert '明确沿用，1个' in row['reading_guide']['result']
    assert '已有封存后参考评估' in row['reading_guide']['problem']
    assert '不是本批新拟合' in row['reading_guide']['foreground']


def test_no_fit_history_is_not_displayed_as_single_successful_attempt():
    from experiments.hybrid_line_b.reading_guide import foreground_story
    story=foreground_story(None)
    assert story['attempt_count'] is None and story['mode']=='cached_final_only'
    assert '不是' in story['explanation'] and '一次' in story['explanation']


def test_actual_capture_lists_candidates_without_claiming_scientific_acceptance():
    from experiments.hybrid_line_b.reading_guide import foreground_story
    story=foreground_story(dict(status='completed',candidates=[dict(candidate_id='a',success=False),dict(candidate_id='b',success=True)],
        metadata={'final':{'method':'test'}}))
    assert story['mode']=='captured' and story['recorded_candidates']==2
    assert story['scientific_acceptance'] is None
    assert story['steps'][0]['id']=='a' and not story['steps'][0]['numerical_success']
