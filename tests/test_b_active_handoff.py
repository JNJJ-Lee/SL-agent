from types import SimpleNamespace
def test_visual_first_schedule_preserves_selected_system(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    state=SimpleNamespace(directory=tmp_path,version=0,nodes={},revisits=[],save=lambda:None)
    tools=SimpleNamespace(phase_plan=[('visual',1),('stitch',1),('system',1),('review',1)],
        final_phase_index=getattr(ActiveTools,'final_phase_index',3),atomic_closeout=True,selections={'stitch':[],'system':[]},selection_versions={},revisit_plan=[])
    def loop(s,t,c,node,directory,limit):
        if node in ('stitch','system'):
            t.selections[node]=['I1' if node=='stitch' else 'H1'];t.selection_versions[node]=0
        if node=='review':assert t.selections['system']==['H1']
        s.nodes[node]={'version':0,'status':'completed','uncertainties':[]}
        return {'status':'completed','records':[]}
    monkeypatch.setattr(run,'node_loop',loop)
    result=run.orchestrate(state,tools,lambda _:None,tmp_path/'nodes')
    assert result['workflow_completed'] and result['grade']['preferred_systems']==['H1']
