from types import SimpleNamespace
import json
import pytest

def tools():
    from experiments.hybrid_line_b.science_tools import ScienceTools
    return SimpleNamespace(review_enabled=ScienceTools.review_enabled,
        phase_plan=[('visual',2),('stitch',2),('system',2),('review',2)],
        revisit_plan=[('visual',2),('stitch',2),('system',2),('review',2)],
        final_phase_index=0,atomic_closeout=True,selections={'stitch':[],'system':[]},selection_versions={})

@pytest.mark.parametrize('revisit',[False,True])
def test_science_run_skips_review_preserves_selection_and_upstream_revisit(tmp_path,monkeypatch,revisit):
    from experiments.hybrid_line_b.joint_arc import run
    state=SimpleNamespace(directory=tmp_path,version=0,nodes={},revisits=[],save=lambda:None)
    t=tools();seen=[];graded=[]
    def loop(s,t,c,node,directory,limit):
        seen.append(node)
        if node=='system':
            t.selections[node]=['H1'];t.selection_versions[node]=s.version
            if revisit and not s.revisits:s.revisits.append({'status':'requested','target':'visual'})
        s.nodes[node]=dict(version=s.version,status='completed',uncertainties=[])
        return dict(status='completed',records=[])
    t.finalize_grade=lambda grade,complete:graded.append((grade['preferred_systems'],complete)) or {'shadow_grade':'B'}
    monkeypatch.setattr(run,'node_loop',loop)
    def client(node):
        assert node!='review';return None
    result=run.orchestrate(state,t,client,tmp_path/'nodes')
    assert seen==['visual','stitch','system']*(2 if revisit else 1)
    assert result['workflow_completed'] and result['grade']['preferred_systems']==['H1']
    assert graded==[(['H1'],True)] and 'review' not in state.nodes
    assert result['review']['status']=='disabled' and result['review']['model_calls']==0
    assert result['required_nodes']==['visual','stitch','system']
    assert result['revisit_executed']==revisit

def test_disabled_review_does_not_mask_upstream_failure(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    state=SimpleNamespace(directory=tmp_path,version=0,nodes={},revisits=[],save=lambda:None)
    def loop(s,t,c,node,directory,limit):
        s.nodes[node]=dict(version=0,status='incomplete',uncertainties=[])
        return dict(status='model_error',records=[])
    monkeypatch.setattr(run,'node_loop',loop)
    result=run.orchestrate(state,tools(),lambda _:None,tmp_path/'nodes')
    assert not result['workflow_completed'] and result['grade']['preferred_systems']==[]

def test_dashboard_distinguishes_disabled_review_from_missing_history(tmp_path):
    from experiments.hybrid_line_b.dashboard import _stage,Images
    run=tmp_path/'run';run.mkdir()
    state=dict(version=0,nodes={},claims=[])
    (run/'workflow.json').write_text(json.dumps(dict(review=dict(status='disabled',reason='user temporarily disabled independent review',model_calls=0))))
    stage=_stage('review',run,state,Images(tmp_path))
    assert stage['status']=='disabled' and stage['rounds']==[]
    from experiments.hybrid_line_b.process_records import project_stage
    assert project_stage(stage)[0]['status']=='disabled'
    (run/'workflow.json').unlink()
    assert _stage('review',run,state,Images(tmp_path))['status']=='not_run'

def test_disabled_review_still_requires_current_mask_version(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    state=SimpleNamespace(directory=tmp_path,version=1,nodes={},revisits=[],save=lambda:None)
    def loop(s,t,c,node,directory,limit):
        s.nodes[node]=dict(version=0 if node=='visual' else 1,status='completed',uncertainties=[])
        return dict(status='completed',records=[])
    monkeypatch.setattr(run,'node_loop',loop)
    result=run.orchestrate(state,tools(),lambda _:None,tmp_path/'nodes')
    assert not result['workflow_completed'] and result['grade']['status']=='upstream_incomplete'
