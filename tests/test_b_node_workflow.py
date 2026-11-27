import json
import numpy as np
import pytest
from astropy.io import fits


def make_state(tmp_path):
    from experiments.hybrid_line_b.pipeline.state import Workspace
    masks={}
    for i,x in enumerate((100,120,150),1):
        m=np.zeros((300,300),bool);m[140:145,x:x+4]=True;masks['S'+str(i)]=m
    arrays=dict(data=np.ones((300,300)),rms=np.ones((300,300)),
                model=np.zeros((300,300)),residual=np.ones((300,300)))
    return Workspace(tmp_path,arrays,masks,[149.,149.],fits.Header())


def test_new_mask_invalidates_relations_and_evidence(tmp_path):
    s=make_state(tmp_path);e=s.evidence('measurement',{'pixels':20})
    s.relations['images']={'I1':['S1','S2']}
    m=s.masks['S1'].copy();m[145,100]=True
    s.change('S1',m,'expand based on inspected boundary')
    assert s.version==1 and not s.relations['images']
    with pytest.raises(ValueError,match='stale'):s.resolve(e)
    assert (tmp_path/'masks/V0000.fits').is_file()
    assert (tmp_path/'masks/V0001.fits').is_file()


def test_exclude_preserves_history_and_can_restore(tmp_path):
    s=make_state(tmp_path);before=s.masks['S1'].copy()
    s.set_active('S1',False,'possible unrelated galaxy')
    assert 'S1' not in s.active and np.array_equal(s.masks['S1'],before)
    s.set_active('S1',True,'review restored')
    assert 'S1' in s.active and s.version==2


def test_undo_republishes_old_mask_as_new_version(tmp_path):
    s,t=make_tools(tmp_path);old=s.masks['S1'].copy()
    m=old.copy();m[145,100]=True;s.change('S1',m,'expand')
    t.execute('visual','restore_version',{'version':0,'reason':'new boundary is unsupported'})
    assert s.version==2 and np.array_equal(s.masks['S1'],old)


def test_invalid_or_empty_edit_keeps_state(tmp_path):
    s=make_state(tmp_path)
    with pytest.raises(ValueError):s.change('S1',np.zeros((300,300),bool),'remove')
    assert s.version==0
    with pytest.raises(ValueError):s.change('UNKNOWN',s.masks['S1'],'bad ID')
    assert s.version==0


def test_finish_requires_consumed_current_view(tmp_path):
    s=make_state(tmp_path);s.consume_view(0)
    m=s.masks['S1'].copy();m[145,100]=True;s.change('S1',m,'observed')
    with pytest.raises(ValueError,match='view'):s.finish('visual','done',[])
    s.consume_view(1);s.finish('visual','bounded review complete',['faint edge unresolved'])
    assert s.nodes['visual']['uncertainties']==['faint edge unresolved']


def test_assertion_is_not_independent_evidence(tmp_path):
    s=make_state(tmp_path)
    e=s.evidence('assertion',{'claim':'arc'})
    with pytest.raises(ValueError,match='assertion'):s.claim('visual','S1','arc',[e])


def make_tools(tmp_path):
    from experiments.hybrid_line_b.pipeline.tools import NodeTools
    s=make_state(tmp_path/'workspace')
    return s,NodeTools(s,None,tmp_path)


def test_program_candidates_require_initial_claim(tmp_path):
    s,t=make_tools(tmp_path)
    with pytest.raises(ValueError,match='initial'):t.execute('stitch','program_proposals',{})


def test_members_must_be_known_distinct_and_active(tmp_path):
    s,t=make_tools(tmp_path)
    with pytest.raises(ValueError):t.members(['S1','S1'])
    s.set_active('S1',False,'excluded')
    with pytest.raises(ValueError):t.members(['S1'])
    assert t.members(['S3','S2'])==['S2','S3']


def test_role_cannot_edit_other_node(tmp_path):
    s,t=make_tools(tmp_path)
    with pytest.raises(ValueError,match='not allowed'):t.execute('system','set_active',{'structure':'S1','active':False,'reason':'test'})


def test_claim_schema_offers_exact_subject_ids(tmp_path):
    s,t=make_tools(tmp_path)
    schema=next(d['function']['parameters'] for d in t.definitions('visual') if d['function']['name']=='record_claim')
    assert set(schema['properties']['subject']['enum'])=={'scene','S1','S2','S3'}


def test_revisit_is_bounded(tmp_path):
    s,t=make_tools(tmp_path)
    t.execute('review','revisit',{'target':'visual','reason':'foreground ambiguity'})
    with pytest.raises(ValueError,match='once'):t.execute('review','revisit',{'target':'visual','reason':'again'})


def test_image_packet_has_coordinate_context_not_old_history(tmp_path):
    s,t=make_tools(tmp_path)
    e=s.evidence('measurement',{'old':1});s.set_active('S1',False,'excluded')
    packet=t.packet('visual')
    text=json.dumps(packet['text'])
    assert e not in packet['evidence_ids'] and len(packet['images'])==2
    assert 'lower-left' in text and 'ranking_score' not in text


def test_rebuilt_bundle_roundtrips_exact_atoms(tmp_path):
    from expert_agent.autonomous_visual.evidence import load_context
    s,t=make_tools(tmp_path)
    path=tmp_path/'source.npz'
    full=np.logical_or.reduce(list(s.masks.values()))
    np.savez(path,**s.arrays,psf=np.ones((3,3)),center=s.center,psf_fwhm=2.,full=full,domain=np.ones((300,300),bool))
    t.bundle={'sample_id':'anonymous','private_context':{'path':str(path)}}
    context=load_context(t.prepare_bundle())
    assert all(np.array_equal(context['masks'][k],m) for k,m in s.masks.items())


def test_rebuilding_same_version_does_not_rewrite_engine_archives(tmp_path):
    s,t=make_tools(tmp_path);path=tmp_path/'source.npz'
    full=np.logical_or.reduce(list(s.masks.values()))
    np.savez(path,**s.arrays,psf=np.ones((3,3)),center=s.center,psf_fwhm=2.,full=full,domain=np.ones((300,300),bool))
    t.bundle={'sample_id':'anonymous','private_context':{'path':str(path)}}
    first=t.prepare_bundle();archive=__import__('pathlib').Path(first['private_context']['path'])
    modified=archive.stat().st_mtime_ns
    t.prepare_bundle()
    assert archive.stat().st_mtime_ns==modified


def test_pixel_revision_does_not_publish_stale_selection(tmp_path):
    s,t=make_tools(tmp_path);t.selections['stitch']=['I_OLD'];t.selection_versions['stitch']=0
    s.set_active('S1',False,'unrelated')
    packet=t.packet('visual')
    assert 'I_OLD' not in json.dumps(packet['text'])


def test_image_receipts_only_consumable_when_image_sent(tmp_path):
    s,t=make_tools(tmp_path);t.packet('visual')
    ids=[]
    for i in range(4):
        path=tmp_path/f'image{i}.png';s.scene.render(path)
        ids.append(s.evidence('region_proposal',{'view':{'path':str(path)},'candidates':[]}))
        t.pending_images.append(str(path))
    packet=t.packet('visual')
    assert sum(e in packet['evidence_ids'] for e in ids)==2
    assert set(packet['text']['recent_evidence'])<=set(packet['evidence_ids'])


def test_claim_evidence_choices_only_include_current_offered_values(tmp_path):
    s,t=make_tools(tmp_path);packet=t.packet('visual')
    schema=next(d['function']['parameters'] for d in t.definitions('visual') if d['function']['name']=='record_claim')
    assert set(schema['properties']['evidence']['items']['enum'])==set(packet['evidence_ids'])


def test_science_required_arguments_include_purpose():
    from experiments.hybrid_line_b.pipeline.tools import science_arguments
    from expert_agent.autonomous_visual.science import definitions
    for name,args in [('foreground_dependence',{'atom_ids':['S1']}),('knowledge_search',{'query':'foreground'})]:
        given=science_arguments(name,args,'investigate question')
        schema=next(x['function']['parameters'] for x in definitions() if x['function']['name']==name)
        assert set(given)==set(schema['required'])


def test_another_role_cannot_cite_evidence_it_has_not_seen(tmp_path):
    s=make_state(tmp_path);eid=s.evidence('measurement',{'pixels':20})
    s.receipts[eid]['consumed']=True;s.receipts[eid]['consumed_by']=['visual']
    with pytest.raises(ValueError,match='role'):s.claim('review','S1','arc',[eid])


def test_revision_clears_old_pending_images(tmp_path):
    s,t=make_tools(tmp_path);t.packet('visual')
    t.execute('visual','inspect',{'bounds':[90,130,110,150],'plane':'raw','reason':'boundary'})
    old=t.pending_images[0]
    t.execute('visual','set_active',{'structure':'S1','active':False,'reason':'unrelated'})
    assert old not in t.packet('visual')['images']


def test_new_revision_inspection_is_not_discarded(tmp_path):
    s,t=make_tools(tmp_path);t.packet('visual')
    t.execute('visual','set_active',{'structure':'S1','active':False,'reason':'unrelated'})
    t.execute('visual','inspect',{'bounds':[90,130,110,150],'plane':'raw','reason':'new scene'})
    path=t.pending_images[0]
    assert path in t.packet('visual')['images']


def test_sealed_batch_cannot_start_more_predictions(tmp_path):
    from experiments.hybrid_line_b.pipeline.run import require_open_batch
    (tmp_path/'predictions_sealed.json').write_text('{}')
    with pytest.raises(ValueError,match='sealed'):require_open_batch(tmp_path)


def test_compact_context_hides_scores_paths_and_private_labels(tmp_path):
    from experiments.hybrid_line_b.pipeline.context import compact
    row={'sample_id':'C250','ranking_score':.99,'mask_path':'secret','features':list(range(40)),
         'feature_names':['area','snr']+['extra']*38,'images':[{'image_id':'I1','atoms':['S1'],'pixels':20}]}
    text=json.dumps(compact(row))
    assert 'C250' not in text and 'ranking_score' not in text and 'secret' not in text
    assert len(text)<1200


def test_bounded_loop_keeps_valid_action_after_local_error(tmp_path):
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    s=make_state(tmp_path)
    class Tools:
        def packet(self,node):return {'text':'current scene','images':[], 'version':s.version}
        def definitions(self,node):return [{'function':{'name':name}} for name in ('bad','end_node')]
        def execute(self,node,name,args):
            if name=='bad':raise ValueError('invalid ID')
            s.consume_view(s.version);s.finish(node,'done',[]);return {'status':'completed'}
    class Client:
        calls=0
        def complete(self,*args,**kwargs):
            self.calls+=1
            name='bad' if self.calls==1 else 'end_node'
            return {'role':'assistant','content':None,'tool_calls':[{'id':'c'+str(self.calls),'type':'function','function':{'name':name,'arguments':'{}'}}]},{}
    c=Client();result=node_loop(s,Tools(),c,'visual',tmp_path/'run',3)
    assert result['status']=='completed' and c.calls==2
    assert result['errors']==1


def test_budget_stop_is_saved_not_success(tmp_path):
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    from expert_agent.core.llm_client import LLMServiceError
    s=make_state(tmp_path)
    class Tools:
        def packet(self,node):return {'text':'scene','images':[], 'version':0}
        def definitions(self,node):return []
    class Client:
        def complete(self,*args,**kwargs):raise LLMServiceError('budget_exceeded')
    result=node_loop(s,Tools(),Client(),'visual',tmp_path/'run',2)
    assert result['status']=='model_error' and 'visual' not in s.nodes


def test_last_round_only_allows_closeout_actions(tmp_path):
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    from experiments.hybrid_line_b.pipeline.tools import NodeTools
    s,t=make_tools(tmp_path);requests=[]
    class Client:
        def complete(self,messages,tools,**kwargs):
            requests.append((messages,tools))
            return {'role':'assistant','content':None,'tool_calls':[{'id':'end','type':'function','function':{'name':'end_node','arguments':json.dumps({'reason':'remaining uncertainty saved','uncertainties':['faint unresolved']})}}]},{}
    result=node_loop(s,t,Client(),'visual',tmp_path/'run',1)
    assert result['status']=='completed'
    assert set(x['function']['name'] for x in requests[0][1])<= {'record_claim','select','end_node','revisit'}
    assert 'remaining_calls' in json.dumps(requests[0][0])


def test_full_orchestration_runs_all_nodes_and_leaves_uncalibrated_grade(tmp_path):
    from experiments.hybrid_line_b.pipeline.run import orchestrate
    s,t=make_tools(tmp_path)
    class Client:
        def complete(self,*args,**kwargs):
            return {'role':'assistant','content':None,'tool_calls':[{'id':'end','type':'function','function':{'name':'end_node','arguments':json.dumps({'reason':'bounded unresolved review','uncertainties':['no physical confirmation']})}}]},{}
    # Synthetic backend has no learned candidates; only the orchestration, not science, is under test.
    t.packet=lambda node: {'text':'synthetic','images':[],'version':s.version}
    result=orchestrate(s,t,lambda role:Client(),tmp_path/'nodes',limits={'visual':1,'stitch':1,'system':1,'review':1})
    assert list(result['nodes'])==['visual','stitch','system','review']
    assert result['grade']['ABC'] is None and result['grade']['status']=='awaiting_calibration'


def test_revisit_reruns_downstream_without_repeating_forever(tmp_path):
    from experiments.hybrid_line_b.pipeline.run import orchestrate
    s,t=make_tools(tmp_path);seen=[]
    t.packet=lambda node: {'text':node,'images':[],'version':s.version}
    class Client:
        def __init__(self,node):self.node=node
        def complete(self,*args,**kwargs):
            seen.append(self.node)
            if self.node=='review' and not s.revisits:s.revisits.append({'target':'visual','reason':'check','status':'requested'})
            return {'role':'assistant','content':None,'tool_calls':[{'id':'end','type':'function','function':{'name':'end_node','arguments':json.dumps({'reason':'done','uncertainties':[]})}}]},{}
    result=orchestrate(s,t,Client,tmp_path/'nodes',limits={x:1 for x in ('visual','stitch','system','review')})
    assert seen==['visual','stitch','system','review']*2
    assert result['revisit_executed'] and s.revisits[0]['status']=='investigated'


def test_seal_detects_prediction_mutation(tmp_path):
    from experiments.hybrid_line_b.pipeline.report import seal,verify
    p=tmp_path/'runs/a';p.mkdir(parents=True);(p/'state.json').write_text('{}')
    record=seal(tmp_path);verify(tmp_path,record)
    (p/'state.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='changed'):verify(tmp_path,record)


def test_failed_run_calls_and_cost_are_reported(tmp_path):
    from experiments.hybrid_line_b.metrics import collect_runs
    run=tmp_path/'runs/C006_r1';node=run/'nodes/0_visual';node.mkdir(parents=True)
    (run/'failure.json').write_text('{"error":"crash after reply"}')
    event={'metadata':{'estimated_cost_rmb':.25,'usage':{'prompt_tokens':100,'completion_tokens':20}},'actions':[]}
    (node/'reply_01.json').write_text(json.dumps(event))
    rows,total=collect_runs(tmp_path)
    assert rows[0]['run']=='C006_r1' and rows[0]['failure']['error']=='crash after reply'
    assert total['calls']==1 and total['cost_rmb']==.25


def test_ledger_report_uses_in_lane_sqlite_path(tmp_path):
    import sqlite3
    from experiments.hybrid_line_b.metrics import ledger_usage
    p=tmp_path/'.lensagent_llm/batches/test';p.mkdir(parents=True)
    with sqlite3.connect(p/'budget.sqlite') as db:
        db.execute('CREATE TABLE calls (experiment TEXT, charged REAL, reserved REAL)')
        db.execute('INSERT INTO calls VALUES (?,?,?)',('B-test',.7,1.))
    assert ledger_usage(tmp_path,'test')['estimated_or_reserved_rmb']==.7


def test_model_error_accounting_prefers_actual_charge(tmp_path):
    import gzip
    from experiments.hybrid_line_b.metrics import collect_runs
    node=tmp_path/'runs/C006_r1/nodes/0_visual';node.mkdir(parents=True)
    result={'records':[{'error':'invalid_response','metadata':{'estimated_cost_rmb':.2,'reserved_cost_rmb':.5,
        'usage':{'prompt_tokens':101,'completion_tokens':27}}}]}
    (node/'result.json').write_text(json.dumps(result))
    (node/'request_01.json.gz').write_bytes(gzip.compress(json.dumps({'messages':[{'content':[]}]}).encode()))
    _,total=collect_runs(tmp_path)
    assert total['calls']==1 and total['cost_rmb']==.2
    assert total['prompt_tokens']==101 and total['completion_tokens']==27
