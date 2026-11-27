from copy import deepcopy
import pytest
from experiments.hybrid_line_b.catalog import catalog, project
from expert_agent.autonomous_visual.hypotheses import validate_assessments


def fixture():
    result={'status':'completed','atom_ids':['A'], 'candidate':{
        'image_id':'I1','feature_names':['centroid_radius_psf'], 'features':[2.5], 'ranking_score':0.9}}
    result['requested_candidate']=deepcopy(result['candidate'])
    receipt={'evidence_id':'T1_1','returned_to_model':True,
             'call':{'function':{'name':'candidate_detail','arguments':'{}'}},'result':result}
    return {'T1_1':receipt}


def row(handle, role='supports'):
    return dict(id='H1',statement='Unresolved morphology',atom_ids=['A'],image_ids=[],system_ids=[],
        uncertainty=['identity unknown'],assessment=dict(disposition='proposed',reason='observed',parents=[],
            links=[dict(handle=handle,role=role,claim='The measured field has this value')],
            knowledge_gap='No applicable knowledge yet'))


def choose(rs, label):
    return next(x['handle'] for x in catalog('T1_1',rs['T1_1']['result']) if x['label'].endswith(label))


def test_named_feature_and_equal_alias_project_without_model_paths():
    rs=fixture(); original=deepcopy(rs)
    handle=choose(rs,'features/centroid_radius_psf')
    answer=project([row(handle)],rs,{})
    result=validate_assessments(answer,rs,{},[])
    assert result[0]['links'][0]['actual_value']==2.5
    assert not result[0]['scientific_correctness_verified']
    assert rs==original
    assert len([x for x in catalog('T1_1',rs['T1_1']['result']) if x['label'].endswith('features/centroid_radius_psf')])==1


def test_priority_guard_remains_in_force():
    rs=fixture();handle=choose(rs,'ranking_score')
    with pytest.raises(ValueError,match='priority'):
        validate_assessments(project([row(handle)],rs,{}),rs,{},[])
    validate_assessments(project([row(handle,'context')],rs,{}),rs,{},[])


def test_unconsumed_changed_or_wrong_receipt_handle_is_rejected():
    rs=fixture();handle=choose(rs,'features/centroid_radius_psf')
    rs['T1_1']['returned_to_model']=False
    with pytest.raises(ValueError,match='handle'):project([row(handle)],rs,{})
    rs['T1_1']['returned_to_model']=True
    rs['T1_1']['result']['candidate']['features'][0]=9
    with pytest.raises(ValueError,match='handle'):project([row(handle)],rs,{})
    assert catalog('T2_1',fixture()['T1_1']['result'])[0]['handle'] != catalog('T1_1',fixture()['T1_1']['result'])[0]['handle']


def test_conflicting_identity_keeps_distinct_handles_and_private_paths_hidden():
    rs=fixture();r=rs['T1_1']['result'];r['requested_candidate']['features'][0]=8
    r['private_secret']='hidden';r['data_path']='hidden'
    entries=catalog('T1_1',r)
    assert len([x for x in entries if x['label'].endswith('features/centroid_radius_psf')])==2
    assert not any('hidden' in str(x) or 'private_' in str(x) or 'data_path' in str(x) for x in entries)


def test_input_observation_support_and_honest_unknown_can_finish():
    initial={'VIS':{'image_type':'VIS','sha256':'abc'}}
    handle=catalog('VIS',initial['VIS'])[0]['handle']
    rows=project([row(handle)],{},initial)
    assert validate_assessments(rows,{},initial,[],final=True)


def test_runtime_delivers_program_handles_and_projects_final(tmp_path):
    import json
    from PIL import Image
    from expert_agent.autonomous_visual.runtime import Agent, sha
    image=tmp_path/'raw.png';Image.new('RGB',(5,5)).save(image)
    bundle={'sample_id':'anonymous','images':[dict(image_type='VIS',status='available',png_path=str(image),sha256=sha(image))]}
    class Registry:
        def definitions(self):return []
        def initial_context(self, initial):return {'visible_handles':['E-initial']}
        def prepare_final(self, answer):answer['projected']=True;return answer
        def validate_final(self, answer):assert answer['projected']
    class Client:
        def complete(self,messages,**kwargs):
            assert 'E-initial' in str(messages)
            return {'role':'assistant','content':json.dumps({'summary':'Unresolved'})},{}
    result=Agent(tmp_path,bundle,tmp_path/'run',Client(),registry=Registry()).run()
    assert result['status']=='completed'


def test_catalog_exposes_actual_role_restrictions():
    from experiments.hybrid_line_b.registry import Registry
    reg=Registry.__new__(Registry)
    rs=fixture();result=reg.tool_context('T1_1',rs['T1_1']['result'])
    score=next(x for x in result['evidence_handles'] if x['label'].endswith('ranking_score'))
    assert score['allowed_roles']==['context']
    measurement=next(x for x in result['evidence_handles'] if x['label'].endswith('features/centroid_radius_psf'))
    assert 'basis' not in measurement['allowed_roles']


def test_saved_claims_are_never_advertised_as_evidence():
    from experiments.hybrid_line_b.registry import Registry
    reg=Registry.__new__(Registry)
    result=reg.tool_context('T1_1',{'status':'completed','hypotheses':[{'id':'H1','statement':'a claim'}]},tool_name='save_hypotheses')
    assert result['evidence_handles']==[]


@pytest.mark.parametrize('answer',[{}, {'interpretations':None}, {'interpretations':[{}]}, {'interpretations':[{'assessment':{}}]}])
def test_incomplete_model_output_is_a_repairable_validation_error(answer):
    from experiments.hybrid_line_b.registry import Registry
    reg=Registry.__new__(Registry);reg._evidence_context=({}, {}, [])
    with pytest.raises(ValueError):reg.prepare_final(answer)
