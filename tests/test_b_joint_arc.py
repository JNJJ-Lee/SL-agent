import numpy as np
import pytest


def field():
    y,x=np.indices((100,100));r=np.hypot(x-50,y-50);a=np.arctan2(y-50,x-50)
    arc=(abs(r-25)<1.5)&(a>.2)&(a<2.8)
    target=arc&(a>1)&(a<1.6);refs=arc&~target
    point=[52,81];peak=(x-52)**2+(y-81)**2<3**2;target|=peak
    data=arc*4.+25*np.exp(-((x-52)**2+(y-81)**2)/2)
    return target,refs,point,dict(data=data,residual=data,rms=np.ones(data.shape))


def test_reference_fit_never_uses_target_pixels():
    from experiments.hybrid_line_b.joint_arc.geometry import investigate
    target,refs,point,arrays=field()
    result=investigate(target,refs,point,arrays,2.4)
    assert result['geometry']['training_pixels']==int(refs.sum())
    assert not (result['training']&target).any()
    assert 'distance_map' in result
    assert result['geometry']['target_used_for_fit'] is False
    for q in result['proposals']:
        assert np.array_equal(q['kept']|q['separated'],target)
        assert not (q['kept']&q['separated']).any()


def test_short_references_do_not_disable_intensity_partition():
    from experiments.hybrid_line_b.joint_arc.geometry import investigate
    target,refs,point,arrays=field();refs[:]=False;refs[40,50]=True
    result=investigate(target,refs,point,arrays,2.4)
    assert result['geometry']['status']=='insufficient_reference_support'
    assert result['geometry']['watershed_attempted']
    assert any(q['method']=='seeded_residual_watershed' for q in result['proposals'])


def test_overlapping_reference_is_rejected():
    from experiments.hybrid_line_b.joint_arc.geometry import investigate
    target,refs,point,arrays=field()
    with pytest.raises(ValueError,match='disjoint'):investigate(target,target|refs,point,arrays,2.4)


def make_tools(tmp_path):
    from astropy.io import fits
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.joint_arc.tools import JointTools
    target,refs,point,arrays=field()
    arrays={k:np.pad(v,((0,200),(0,200)),constant_values=1 if k=='rms' else 0) for k,v in arrays.items()}
    state=Workspace(tmp_path/'workspace',arrays,{'S1':np.pad(target,((0,200),(0,200))),
        'S2':np.pad(refs,((0,200),(0,200)))},[50,50],fits.Header())
    return state,JointTools(state,None,tmp_path),point


def test_diagnostic_is_pinned_and_review_must_consume_and_choose(tmp_path):
    s,t,p=make_tools(tmp_path)
    result=t.execute('visual','investigate_arc',dict(target='S1',references=['S2'],point=p,reason='same arc is a hypothesis'))
    pid=result['proposals'][0]['id'];eid=result['evidence']
    packet=t.packet('visual');assert t.partitions[pid]['image_path'] in packet['images']
    t.pending_images=[]
    assert t.partitions[pid]['image_path'] in t.packet('review')['images']
    with pytest.raises(ValueError,match='seen'):t.execute('review','choose_partition',dict(proposal=pid,decision='keep',reason='test'))
    t.after_consumed('review',packet);s.receipts[eid]['consumed']=True;s.receipts[eid]['consumed_by']=['review']
    for qid in result['proposals']:
        t.execute('review','choose_partition',dict(proposal=qid['id'],decision='keep',reason='unresolved'))
    s.consume_view(0)
    t.execute('review','end_node',dict(reason='checked',uncertainties=['identity unknown']))
    assert s.version==0


def test_stitch_and_system_tools_remain_available(tmp_path):
    s,t,p=make_tools(tmp_path)
    assert 'stitch' in {d['function']['name'] for d in t.definitions('stitch')}
    assert 'system' in {d['function']['name'] for d in t.definitions('system')}


def test_uncertain_split_preserves_union_and_rebuilds_version(tmp_path):
    s,t,p=make_tools(tmp_path);original=s.masks['S1'].copy()
    result=t.execute('visual','investigate_arc',dict(target='S1',references=['S2'],point=p,reason='hypothesis'))
    packet=t.packet('visual');s.consume_view(0);t.after_consumed('visual',packet)
    s.receipts[result['evidence']]['consumed']=True;s.receipts[result['evidence']]['consumed_by']=['visual']
    pid=result['proposals'][0]['id']
    t.execute('visual','choose_partition',dict(proposal=pid,decision='separate_uncertain',reason='two pieces without physical exclusion'))
    assert s.version==1 and len(s.active)==3
    assert np.array_equal(s.masks['S1']|s.masks['S3'],original)
    assert not s.relations['images']
    packet=t.packet('review')
    assert packet['text']['changed_partition_history'][0]['proposal']==pid
    assert t.partitions[pid]['image_path'] in packet['images']


def test_full_chain_includes_preliminary_and_final_relations(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    s,t,p=make_tools(tmp_path);seen=[]
    def fake_loop(state,tools,client,node,directory,limit):
        seen.append(node);state.consume_view(state.version);state.finish(node,'unknown allowed',[])
        return dict(status='completed',node=node)
    monkeypatch.setattr(run,'node_loop',fake_loop)
    result=run.orchestrate(s,t,lambda node:None,s.directory/'nodes')
    assert seen==['stitch','system','visual','stitch','system','review']
    assert result['workflow_completed'] and result['grade']['ABC'] is None


def test_reference_evaluation_refuses_incomplete_cohort(tmp_path):
    import json
    from experiments.hybrid_line_b.joint_arc.report import report
    root=tmp_path/'outputs/hybrid_line_b/joint_arc_20261126';root.mkdir(parents=True)
    (root/'inputs_manifest.json').write_text(json.dumps({'cases':[],'source_files':{}}))
    with pytest.raises(ValueError,match='Cohort incomplete'):report(tmp_path)
    assert not (root/'predictions_sealed.json').exists()


def test_atomic_closeout_uses_full_phase_budget(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    s,t,p=make_tools(tmp_path);t.atomic_closeout=True;limits=[]
    def fake(state,tools,client,node,directory,limit):
        limits.append(limit);state.consume_view(state.version);state.finish(node,'done',[])
        return dict(status='completed')
    monkeypatch.setattr(run,'node_loop',fake)
    run.orchestrate(s,t,lambda node:None,s.directory/'nodes')
    assert limits==[3,3,8,5,5,5]


def test_preliminary_system_not_exported_after_visual_service_failure(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    s,t,p=make_tools(tmp_path)
    def fake(state,tools,client,node,directory,limit):
        if node=='visual':return dict(status='model_error')
        state.consume_view(state.version);state.finish(node,'preliminary',[])
        if node=='system':tools.selections['system']=['PRELIM'];tools.selection_versions['system']=state.version
        return dict(status='completed')
    monkeypatch.setattr(run,'node_loop',fake)
    result=run.orchestrate(s,t,lambda node:None,s.directory/'nodes')
    assert not result['workflow_completed'] and result['grade']['preferred_systems']==[]


def test_orchestrator_reserves_closeout_inside_original_budget(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.joint_arc import run
    s,t,p=make_tools(tmp_path);calls=[]
    def fake_loop(state,tools,client,node,directory,limit):
        calls.append((node,limit,bool(tools.final_decision_actions)))
        if not tools.final_decision_actions:
            state.consume_view(state.version);state.finish(node,'explicit model closeout',[])
            return dict(status='completed',node=node)
        return dict(status='bounded_stop',node=node)
    monkeypatch.setattr(run,'node_loop',fake_loop)
    result=run.orchestrate(s,t,lambda node:None,s.directory/'nodes')
    assert result['workflow_completed']
    assert [x[1] for x in calls]==[2,1,2,1,7,1,4,1,4,1,4,1]
    assert all(not x[2] for x in calls[1::2])


def test_review_can_save_keep_on_last_call_then_end(tmp_path):
    import json
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    s,t,p=make_tools(tmp_path)
    t.execute('visual','investigate_arc',dict(target='S1',references=['S2'],point=p,reason='hypothesis'))
    class Client:
        calls=0
        def complete(self,messages,tools,**kw):
            self.calls+=1
            names={x['function']['name'] for x in tools}
            if self.calls==2:
                assert 'choose_partition' in names
                assert 'record_claim' not in names
                calls=[('choose_partition',dict(proposal=pid,decision='keep',reason='unresolved')) for pid in t.partitions]
                calls.append(('end_node',dict(reason='explicit review done',uncertainties=[])))
            else:calls=[('inspect',dict(bounds=[20,20,90,90],plane='raw',reason='check'))]
            return dict(role='assistant',content=None,tool_calls=[dict(id=str(i),type='function',function=dict(name=n,arguments=json.dumps(a))) for i,(n,a) in enumerate(calls)]),{}
    result=node_loop(s,t,Client(),'review',tmp_path/'review',2)
    assert result['status']=='completed' and s.version==0
