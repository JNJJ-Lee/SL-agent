def turn(attempt,name,args,status='saved'):
    import json
    return dict(attempt=attempt,actions=[dict(name=name,arguments=json.dumps(args),result={'status':status})])


def test_missing_choice_is_not_silently_treated_as_abstention():
    from experiments.hybrid_line_b.selection_view import summarize
    s=dict(version=1,relations={'images':{},'systems':{}})
    summary=summarize('system',s,[])
    assert summary['status']=='not_submitted' and summary['selected']==[]


def test_final_phase_ignores_preliminary_selection_and_resolves_members():
    from experiments.hybrid_line_b.selection_view import summarize
    s=dict(version=0,relations={'images':{'I1':['S1','S2'],'I2':['S3']},'systems':{'H1':['I1','I2']}})
    rounds=[turn('1_system','select',{'ids':['H0'],'reason':'preliminary'}),
            turn('6_system','select',{'ids':['H1'],'reason':'final'})]
    x=summarize('system',s,rounds)
    assert x['status']=='selected' and x['selected'][0]['groups']==[['S1','S2'],['S3']]
    assert x['reason']=='final' and x['phase_directories']==['6_system']


def test_empty_explicit_selection_and_rejected_selection_are_distinct():
    from experiments.hybrid_line_b.selection_view import summarize
    s=dict(version=0,relations={'images':{},'systems':{}})
    assert summarize('stitch',s,[turn('3_stitch','select',{'ids':[],'reason':'unknown'})])['status']=='abstained'
    assert summarize('stitch',s,[turn('3_stitch','select',{'ids':['bad'],'reason':'test'},'rejected')])['status']=='not_submitted'


def test_old_mask_version_choice_is_not_presented_as_current():
    from experiments.hybrid_line_b.selection_view import summarize
    s=dict(version=1,relations={'images':{'I1':['S1']},'systems':{}})
    row=turn('3_stitch','select',{'ids':['I1'],'reason':'before change'});row['mask_version']=0
    assert summarize('stitch',s,[row])['status']=='not_submitted'


def test_later_phase_without_choice_does_not_inherit_preliminary_choice():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=0,relations={'images':{'I1':['S1']},'systems':{}})
    rounds=[turn('1_stitch','select',{'ids':['I1'],'reason':'initial'}),
            turn('5_stitch','finish',{'reason':'done'},'completed')]
    result=summarize('stitch',state,rounds)
    assert result['status']=='not_submitted' and result['phase_directories']==['5_stitch']


def test_current_decision_supersedes_accepted_select_and_keeps_saved_reason():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=1,relations={'images':{'I2':['S2']},'systems':{'H2':['I2']}},
        nodes={'system':{'decision':dict(version=1,outcome='deferred',ids=[],
            reason_codes=['insufficient_evidence'],reason='Need independent evidence')}})
    result=summarize('system',state,[turn('5_system','select',{'ids':['H2'],'reason':'earlier'})])
    assert result['status']=='abstained' and result['outcome']=='deferred'
    assert result['selected']==[] and result['reason']=='Need independent evidence'
    assert result['reason_codes']==['insufficient_evidence']


def test_reused_selection_resolves_current_relations_and_flags_missing_members():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=2,relations={'images':{'I1':['S3','S4']},'systems':{'H1':['I1']}},
        nodes={'system':{'decision':dict(version=2,outcome='reused',ids=['H1','H_missing'],
            reason_codes=['reuse_previous'],reason='Unchanged evidence')}})
    result=summarize('system',state,[])
    assert result['outcome']=='reused' and result['status']=='selected'
    assert result['selected'][0]['groups']==[['S3','S4']]
    assert result['selected'][1]['resolved'] is False


def test_program_interruption_does_not_inherit_selection_or_become_abstention():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=0,relations={'images':{'I1':['S1']},'systems':{}},
        nodes={'stitch':{'status':'incomplete','decision':dict(version=0,outcome='incomplete',
            actor='program',ids=[],reason_codes=['budget_exhausted'],reason='call limit')}})
    result=summarize('stitch',state,[turn('3_stitch','select',{'ids':['I1'],'reason':'earlier'})])
    assert result['status']=='incomplete' and result['selected']==[]
    assert result['actor']=='program' and result['reason_codes']==['budget_exhausted']


def test_stale_decision_does_not_override_current_saved_select():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=1,relations={'images':{'I1':['S1']},'systems':{}},
        nodes={'stitch':{'decision':dict(version=0,outcome='deferred',ids=[],reason='stale')}})
    result=summarize('stitch',state,[turn('3_stitch','select',{'ids':['I1'],'reason':'current'})])
    assert result['status']=='selected' and result['reason']=='current'
    assert 'outcome' not in result and 'reason_codes' not in result


def test_absent_legacy_choice_does_not_invent_reason_from_end_node():
    from experiments.hybrid_line_b.selection_view import summarize
    state=dict(version=0,relations={'images':{},'systems':{}},
        nodes={'stitch':{'reason':'finished investigating','status':'completed'}})
    result=summarize('stitch',state,[])
    assert result['status']=='not_submitted' and result['reason'] is None
    assert 'reason_codes' not in result
