import pytest
import numpy as np
from astropy.io import fits
def make_state(path):
    from experiments.hybrid_line_b.pipeline.state import Workspace
    masks={}
    for i,x in enumerate((100,120,150),1):
        m=np.zeros((300,300),bool);m[140:145,x:x+4]=True;masks['S'+str(i)]=m
    return Workspace(path,dict(data=np.ones((300,300)),rms=np.ones((300,300)),model=np.zeros((300,300)),residual=np.ones((300,300))),masks,[149.,149.],fits.Header())

def tool(tmp_path):
    from experiments.hybrid_line_b.closure_batch.tools import ClosureTools
    s=make_state(tmp_path/'run');s.consume_view(0)
    s.relations={'images':{'I1':['S1'],'I2':['S2','S3']},'systems':{'H1':['I1','I2']}}
    return s,ClosureTools(s,None,tmp_path)

def args(**kw):
    return dict(outcome='deferred',ids=[],reason_codes=['evidence_insufficient'],
        reason='Cannot distinguish competing explanations',uncertainties=['source identity'],upstream_policy='none',**kw)

def test_end_requires_explicit_decision(tmp_path):
    s,t=tool(tmp_path)
    with pytest.raises(ValueError):t.execute('stitch','end_node',{'reason':'done','uncertainties':[]})
    assert 'stitch' not in s.nodes

def test_atomic_multiple_selection_and_defer(tmp_path):
    s,t=tool(tmp_path)
    a=args();a.update(outcome='selected',ids=['I1','I2'],reason_codes=['investigation_complete'])
    t.execute('stitch','end_node',a)
    assert t.selections['stitch']==['I1','I2']
    assert s.nodes['stitch']['decision']['outcome']=='selected'
    t.execute('system','end_node',args())
    assert s.nodes['system']['decision']['ids']==[]

def test_no_implicit_reuse_or_false_no_stitch(tmp_path):
    s,t=tool(tmp_path);a=args();a.update(outcome='reused',ids=['I1'],reason_codes=['reuse_previous'])
    with pytest.raises(ValueError,match='previous'):t.execute('stitch','end_node',a)
    a.update(outcome='selected',ids=['I2'],reason_codes=['no_stitch_needed'])
    with pytest.raises(ValueError,match='singleton'):t.execute('stitch','end_node',a)

def test_interruption_is_program_record_not_abstention(tmp_path):
    s,t=tool(tmp_path);t.record_interruption('system','budget_exhausted','call limit reached')
    d=s.nodes['system']['decision']
    assert d['outcome']=='incomplete' and d['actor']=='program' and d['ids']==[]

def test_reuse_and_system_exploration_are_explicit(tmp_path):
    s,t=tool(tmp_path);a=args();a.update(outcome='selected',ids=['I1'],reason_codes=['no_stitch_needed'])
    t.execute('stitch','end_node',a)
    a.update(outcome='reused',reason_codes=['reuse_previous'])
    t.execute('stitch','end_node',a)
    assert s.nodes['stitch']['decision']['reused_from']['ids']==['I1']
    a.update(outcome='selected',ids=['H1'],reason_codes=['investigation_complete'],upstream_policy='selected_or_reused')
    with pytest.raises(ValueError,match='unapproved'):t.execute('system','end_node',a)
    assert 'system' not in s.nodes
    a.update(upstream_policy='exploratory',reason='Explore I2 in addition to the upstream I1 because joining remains uncertain')
    t.execute('system','end_node',a)
    assert s.nodes['system']['decision']['upstream_policy']=='exploratory'

def test_no_stitch_cannot_mean_abstention(tmp_path):
    s,t=tool(tmp_path);a=args();a['reason_codes']=['evidence_insufficient','no_stitch_needed']
    with pytest.raises(ValueError,match='no_stitch_needed'):t.execute('stitch','end_node',a)

def test_budget_error_is_not_model_error(tmp_path):
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    from expert_agent.core.llm_client import LLMServiceError
    s,t=tool(tmp_path)
    t.packet=lambda node:dict(text={},images=[],version=0)
    class Client:
        def complete(self,*args,**kwargs):raise LLMServiceError('budget_exhausted')
    node_loop(s,t,Client(),'system',tmp_path/'node',1)
    assert s.nodes['system']['decision']['reason_codes']==['budget_exhausted']
