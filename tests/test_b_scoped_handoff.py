import pytest
import numpy as np
from astropy.io import fits
def make(tmp_path):
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.scoped_handoff.tools import ScopedTools
    masks={}
    for i,x in enumerate((100,120,150),1):
        m=np.zeros((300,300),bool);m[140:145,x:x+4]=True;masks['S'+str(i)]=m
    s=Workspace(tmp_path/'run',dict(data=np.ones((300,300)),rms=np.ones((300,300)),model=np.zeros((300,300)),residual=np.ones((300,300))),masks,[149.,149.],fits.Header())
    s.consume_view(0);s.relations={'images':{'I1':['S1'],'I2':['S2','S3']},'systems':{'H1':['I1','I2']}}
    return s,ScopedTools(s,None,tmp_path)
def args():return dict(outcome='selected',ids=['I1','I2'],reason_codes=['no_stitch_needed'],reason='I1 stays single; I2 is already assembled',uncertainties=[],upstream_policy='none')
def test_mixed_valid_selection_survives_legacy_global_reason(tmp_path):
    s,t=make(tmp_path);t.execute('stitch','end_node',args())
    d=s.nodes['stitch']['decision'];assert d['ids']==['I1','I2'] and d['validation_warnings']
    assert d['submitted_arguments']['reason_codes']==['no_stitch_needed']
def test_scoped_independent_and_assembled_can_coexist(tmp_path):
    s,t=make(tmp_path);a=args();a.update(reason_codes=['investigation_complete'],image_dispositions=[dict(image_id='I1',disposition='single_independent',reason='single structure retained'),dict(image_id='I2',disposition='assembled_complete',reason='assembled, no extra merge')])
    t.execute('stitch','end_node',a)
    assert s.nodes['stitch']['decision']['image_dispositions']==a['image_dispositions']
def test_unknown_ids_do_not_erase_valid_draft(tmp_path):
    s,t=make(tmp_path);a=args();a['ids']=['I1','BAD']
    with pytest.raises(ValueError):t.execute('stitch','end_node',a)
    assert 'stitch' not in s.nodes
    assert s.events[-1]['operation']=='decision_draft' and s.events[-1]['valid_ids']==['I1']
def test_scope_mismatch_warns_without_discarding_ids(tmp_path):
    s,t=make(tmp_path);a=args();a.update(reason_codes=['investigation_complete'],image_dispositions=[dict(image_id='I2',disposition='single_independent',reason='wrong scope label')])
    t.execute('stitch','end_node',a)
    assert s.nodes['stitch']['decision']['ids']==['I1','I2']
    assert s.nodes['stitch']['decision']['validation_warnings']

def test_own_system_is_not_lost_behind_neutral_pool_cap(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.closure_batch.tools import ClosureTools
    s,t=make(tmp_path);t.authored=[dict(id='H1',kind='system',version=0)]
    monkeypatch.setattr(ClosureTools,'packet',lambda self,node:dict(text=dict(systems=[dict(id='POOL'+str(i),images=[]) for i in range(24)],images=[]),images=[],version=0))
    p=t.packet('system')['text']
    assert p['systems'][0]['id']=='H1'
    assert {r['id'] for r in p['images']} >= {'I1','I2'}

def test_authorized_call_extension_stays_bounded():
    from expert_agent.visual_workflow.client import VisionConfig
    assert VisionConfig(max_calls=12,experiment_id='B-b-scoped-handoff-test').max_calls==12
    with pytest.raises(ValueError):VisionConfig(max_calls=13,experiment_id='B-b-scoped-handoff-test')
    with pytest.raises(ValueError):VisionConfig(max_calls=9)

def test_wrong_handoff_label_does_not_erase_valid_system(tmp_path):
    s,t=make(tmp_path);a=args();a.update(ids=['H1'],reason_codes=['investigation_complete'],upstream_policy='selected_or_reused')
    t.execute('system','end_node',a)
    assert s.nodes['system']['decision']['ids']==['H1']
    assert s.nodes['system']['decision']['upstream_policy']=='exploratory'
    assert s.nodes['system']['decision']['validation_warnings']

def test_review_ids_are_not_published_as_image_choices(tmp_path):
    s,t=make(tmp_path);a=args();a.update(ids=['I1'],reason_codes=['investigation_complete'])
    t.execute('review','end_node',a)
    assert s.nodes['review']['decision']['ids']==[]
    assert s.nodes['review']['decision']['submitted_arguments']['ids']==['I1']
