from experiments.hybrid_line_b.selection_view import summarize
from experiments.hybrid_line_b.reading_guide import annotate


def test_scoped_decision_keeps_choices_labels_and_support_separate():
    labels=[dict(image_id='I1',disposition='single_independent',reason='separate'),
            dict(image_id='I2',disposition='assembled_complete',reason='complete')]
    support=[dict(image_id='I1',structures=['S1'],support_kind='single_structure'),
             dict(image_id='I2',structures=['S2','S3'],support_kind='multi_structure')]
    decision=dict(version=1,outcome='selected',ids=['I1','I2'],reason='retained',
                  validation_warnings=['legacy global reason'],image_dispositions=labels,support_facts=support)
    state=dict(version=1,relations={'images':{'I1':['S1'],'I2':['S2','S3']},'systems':{}},
               nodes={'stitch':{'decision':decision}})
    result=summarize('stitch',state,[])
    assert [r['id'] for r in result['selected']]==['I1','I2']
    assert result['validation_warnings']==['legacy global reason']
    assert result['image_dispositions']==labels and result['support_facts']==support


def test_rejected_drafts_are_current_node_context_and_never_final_choices():
    draft=dict(operation='decision_draft',node='stitch',version=1,valid_ids=['I1'],invalid_ids=['BAD'],
               submitted_arguments={'ids':['I1','BAD']})
    state=dict(version=1,relations={'images':{'I1':['S1']},'systems':{}},events=[draft,
        dict(draft,node='system'),dict(draft,version=0)])
    result=summarize('stitch',state,[])
    assert result['status']=='not_submitted' and result['selected']==[]
    assert result['decision_drafts']==[draft]


def test_scoped_batch_recommends_only_its_three_cases_and_retains_per_case_history():
    rows=[dict(case=case,name=case+'_r1',dataset=root) for root in
        ('closure_batch_v2_20261126','scoped_handoff_20261126') for case in ('C104','C250','C006')]
    rows.append(dict(case='C030',name='C030_r4',dataset='joint_arc_20261126'))
    annotate(rows)
    assert [r['recommended'] for r in rows]==[False,False,False,True,True,True,True]
    assert all('本批逐像收尾' in r['reading_guide']['result'] for r in rows[3:6])
    assert all('前一版协议验收' in r['reading_guide']['result'] for r in rows[:3])


def test_scoped_retry_replaces_only_available_case_and_keeps_scoped_history():
    rows=[dict(case=case,name=case+'_r1',dataset='scoped_handoff_20261126') for case in ('C104','C250','C006')]
    rows.append(dict(case='C104',name='C104_r1',dataset='scoped_handoff_retry_20261126',stages=[
        dict(id='stitch',status='completed',selection_summary=dict(outcome='selected',selected=[{'id':'I1'}])),
        dict(id='system',status='completed',selection_summary=dict(outcome='deferred',selected=[]))]))
    annotate(rows)
    assert [r['recommended'] for r in rows]==[False,True,True,True]
    assert '前一次逐像收尾记录' in rows[0]['reading_guide']['result']
    assert '本批逐像收尾' in rows[-1]['reading_guide']['result']
    assert '明确选择，1个' in rows[-1]['reading_guide']['result']
