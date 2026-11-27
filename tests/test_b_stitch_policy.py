def test_defaults_not_lost_when_only_merges_or_none_submitted():
    from experiments.hybrid_line_b.stitch_policy import normalize,call_limit,group_display
    images={'I1':['S1'],'I2':['S2'],'I3':['S3'],'I12':['S1','S2']}
    p=normalize(['I12'],images,{'S1','S2','S3'})
    assert p['merge_ids']==['I12'] and set(p['effective_ids'])==set(images)
    assert normalize([],images,{'S1','S2','S3'})['merge_ids']==[]
    rows=[dict(id=k,groups=[v],resolved=True) for k,v in images.items()]
    d=group_display(rows)
    assert [r['id'] for r in d['merge_proposals']]==['I12']
    assert [r['id'] for r in d['standalone_preserved']]==['I3']
    assert {r['id'] for r in d['separate_alternatives']}=={'I1','I2'}
    assert call_limit('system',3,1)>call_limit('system',3,0)
    assert call_limit('visual',14)==8

def test_selected_singletons_are_not_displayed_as_merging_schemes():
    from experiments.hybrid_line_b.selection_view import summarize
    state={'version':0,'relations':{'images':{'I1':['S1'],'I2':['S2'],'I12':['S1','S2']},'systems':{}},
        'nodes':{'stitch':{'decision':dict(version=0,outcome='selected',ids=['I1','I2','I12'],actor='llm',reason='retain')}}}
    result=summarize('stitch',state,[])
    assert len(result['merge_proposals'])==1 and len(result['separate_alternatives'])==2

def test_no_merges_closes_with_program_defaults_and_preserves_origin(tmp_path):
    import numpy as np
    from astropy.io import fits
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    m=np.zeros((300,300),bool);m[150,150]=True;n=np.zeros_like(m);n[150,160]=True
    s=Workspace(tmp_path/'run',dict(data=np.zeros(m.shape),rms=np.ones(m.shape),model=np.zeros(m.shape),residual=np.zeros(m.shape)),{'S1':m,'S2':n},[150,150],fits.Header())
    s.relations['images']={'I1':['S1'],'I2':['S2']};s.consume_view(0)
    t=ActiveTools(s,None,tmp_path)
    result=t.execute('stitch','end_node',dict(outcome='selected',ids=[],reason_codes=['investigation_complete'],reason='no merges supported',uncertainties=[],upstream_policy='none'))
    d=result['decision']
    assert d['submitted_arguments']['ids']==[] and d['merge_selected_ids']==[]
    assert set(d['implicit_singleton_ids'])=={'I1','I2'} and set(t.selections['stitch'])=={'I1','I2'}
    assert d['implicit_origin']=='program_default_availability_not_LLM_selection'

def test_brief_decision_removes_repeated_submission_without_mutation():
    from experiments.hybrid_line_b.stitch_policy import brief_decision
    d={'ids':['I1'],'submitted_arguments':{'reason':'x'*10000},'reason':'r'*1000}
    assert 'submitted_arguments' not in brief_decision(d)
    assert len(brief_decision(d)['reason'])==500 and len(d['reason'])==1000

def test_pending_real_proposal_allows_bounded_extension():
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    from types import SimpleNamespace
    t=ActiveTools.__new__(ActiveTools);t.s=SimpleNamespace(version=0,consumed={0});t.reviewed={};t.partitions={'Q1':{'version':0}}
    assert t.extension_reason('visual',[])=='pending_partition_review'
    t.reviewed={'Q1':['visual']}
    assert t.extension_reason('visual',[]) is None

def test_implicit_images_not_labelled_model_choices_in_packet(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    from experiments.hybrid_line_b.scoped_handoff.tools import ScopedTools
    d=dict(stitch_policy='merges_plus_implicit_singletons',ids=['I1'],merge_selected_ids=[],implicit_singleton_ids=['I1'])
    shared={'stitch':['I1']}
    monkeypatch.setattr(ScopedTools,'packet',lambda *a:dict(version=0,images=['raw','overlay'],evidence_ids=[],text=dict(images=[dict(id='I1',origin='model_requested_or_selected')],recent_evidence={},selection=shared)))
    t=ActiveTools.__new__(ActiveTools);m=np.zeros((12,12),bool);m[5,7]=True
    t.s=SimpleNamespace(version=0,active={'S1'},masks={'S1':m},center=[5,5],arrays=dict(data=m.astype(float),model=np.zeros(m.shape)),nodes={'stitch':dict(decision=d)},receipts={})
    t.pending_images=[];t.pending_versions={};t.partitions={};t.reviewed={};t._psf=lambda:2.
    p=t.packet('system')
    assert p['text']['images'][0]['origin']=='program_default_singleton_availability'
    assert p['text']['selection']['stitch']==[]
    assert shared['stitch']==['I1']
