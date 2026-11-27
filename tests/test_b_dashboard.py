import base64
import gzip
import hashlib
import json
from pathlib import Path
import pytest
from PIL import Image


def fixture_run(tmp_path):
    root=tmp_path/'outputs/hybrid_line_b/node_workflow'
    run=root/'runs/C104_r2';node=run/'nodes/0_visual';node.mkdir(parents=True)
    state=dict(version=0,active=['S1'],relations={'images':{},'systems':{}},claims=[],
               nodes={'visual':{'reason':'<script>alert(1)</script>','uncertainties':['unknown'],'status':'completed','version':0}},events=[])
    (run/'state.json').write_text(json.dumps(state));(run/'input_binding.json').write_text('{}')
    png=tmp_path/'observation.png';Image.new('RGB',(12,12),'grey').save(png);raw=png.read_bytes()
    image={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}}
    request={'messages':[{'role':'user','content':[{'type':'text','text':'{}'},image]}]}
    (node/'request_01.json.gz').write_bytes(gzip.compress(json.dumps(request).encode()))
    (node/'reply_01.json').write_text(json.dumps({'reply':{'content':'review'},'actions':[{'name':'inspect','arguments':'{}','result':{'status':'rejected','error':'invalid ID'}}]}))
    (node/'result.json').write_text(json.dumps({'status':'completed','calls':1,'errors':1,'seconds':1}))
    return root,run,raw


def test_new_foreground_capture_is_not_labelled_as_reused(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    from experiments.hybrid_line_b.process_records import capture_program_foreground
    import numpy as np
    _,run,_=fixture_run(tmp_path)
    with capture_program_foreground(run/'program/foreground') as capture:
        capture.candidate('actual1','initial',np.ones((2,2)),np.zeros((2,2)),success=True)
    foreground=collect_data(tmp_path)['runs'][0]['stages'][1]
    assert foreground['status']=='fit_recorded'
    assert '本轮显式执行' in foreground['summary']
    assert foreground['process'][0]['operation']=='拟合候选记录 actual1'
    assert len(foreground['process'][0]['images'])==2


@pytest.mark.parametrize('dataset',['joint_arc_20261126','closure_batch_20261126'])
def test_replay_binding(tmp_path,dataset):
    from experiments.hybrid_line_b.dashboard import collect_data,sha
    from experiments.hybrid_line_b.process_records import capture_program_foreground
    import numpy as np
    _,old,_=fixture_run(tmp_path)
    run=tmp_path/'outputs/hybrid_line_b'/dataset/'runs/C104_r1'
    run.mkdir(parents=True)
    (run/'state.json').write_bytes((old/'state.json').read_bytes())
    raw=tmp_path/'raw.fits';raw.write_bytes(b'raw')
    binding={'original':{'raw_fits_sha256':sha(raw.read_bytes())}}
    (run/'input_binding.json').write_text(json.dumps(binding))
    before={p.name:p.read_bytes() for p in run.iterdir()}
    audit=tmp_path/'outputs/hybrid_line_b/foreground_repro_audit_20261126/C104'
    with capture_program_foreground(audit) as capture:
        capture.candidate('cold1','initial',np.ones((2,2)),np.zeros((2,2)),success=True)
    (audit/'protocol.json').write_text(json.dumps({'raw':str(raw),'raw_sha256':sha(raw.read_bytes())}))
    (audit/'result.json').write_text(json.dumps({'status':'completed','comparisons':{k:{'exact':True} for k in ('data','rms','model','residual')}}))
    row=next(r for r in collect_data(tmp_path)['runs'] if r['name']=='C104_r1')
    fg=next(s for s in row['stages'] if s['id']=='foreground')
    assert fg['status']=='frozen_replay_verified' and fg['foreground_story']['is_replay']
    if dataset=='closure_batch_20261126':
        assert fg['foreground_story']['is_reused_audit'] and '不是本批重新拟合' in fg['summary']
    else:assert '不是旧运行当时的历史' in fg['summary']
    assert {p.name:p.read_bytes() for p in run.iterdir()}==before
    (run/'input_binding.json').write_text(json.dumps({'original':{'raw_fits_sha256':'wrong'}}))
    if dataset=='closure_batch_20261126':
        row=next(r for r in collect_data(tmp_path)['runs'] if r['dataset']==dataset)
        assert not next(s for s in row['stages'] if s['id']=='foreground')['foreground_story'].get('is_replay')
    else:
        with pytest.raises(ValueError,match='Frozen replay input mismatch'):collect_data(tmp_path)


def test_changed_recognition_arrays_refuse_display(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data,sha
    from experiments.hybrid_line_b.process_records import capture_recognition
    import numpy as np
    _,run,_=fixture_run(tmp_path);directory=tmp_path/'program'
    capture_recognition(directory,np.ones((2,2)),np.eye(2,dtype=bool),np.ones((2,2),bool),'model')
    path=directory/'recognition_process.json'
    (run/'input_binding.json').write_text(json.dumps({'original':{
        'recognition_process_path':str(path),'recognition_process_sha256':sha(path.read_bytes())}}))
    data=collect_data(tmp_path)
    assert data['runs'][0]['stages'][2]['process'][0]['status']=='recorded'
    (directory/'recognition_arrays.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Recognition process arrays changed'):collect_data(tmp_path)


def test_build_reads_exact_model_images_and_keeps_source_records(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    root,run,raw=fixture_run(tmp_path);before=(run/'state.json').read_bytes()
    data=collect_data(tmp_path)
    visual=next(s for s in data['runs'][0]['stages'] if s['id']=='visual')
    image=visual['rounds'][0]['images'][0]
    assert image['seen_by_model'] is True
    assert image['image_id']==hashlib.sha256(raw).hexdigest()
    assert visual['rounds'][0]['actions'][0]['result']['error']=='invalid ID'
    assert (run/'state.json').read_bytes()==before


def test_no_image_node_does_not_fabricate_observation(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    fixture_run(tmp_path);data=collect_data(tmp_path)
    grade=next(s for s in data['runs'][0]['stages'] if s['id']=='grade')
    assert grade['status']=='not_run' and grade['images']==[]


def test_closure_decisions_and_upstream_handoff_are_read_without_editing_run(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,_=fixture_run(tmp_path)
    state=json.loads((run/'state.json').read_text())
    state['nodes']['stitch']={'status':'completed','decision':dict(version=0,outcome='deferred',
        reason_codes=['insufficient_evidence'],reason='No final choice',ids=[])}
    state['nodes']['system']={'status':'incomplete','decision':dict(version=0,outcome='incomplete',
        reason_codes=['model_error'],reason='Request failed',ids=[],actor='program')}
    (run/'state.json').write_text(json.dumps(state));before=(run/'state.json').read_bytes()
    system=next(s for s in collect_data(tmp_path)['runs'][0]['stages'] if s['id']=='system')
    assert system['status']=='incomplete'
    assert system['selection_summary']['status']=='incomplete'
    assert system['selection_summary']['actor']=='program'
    assert system['upstream_selection_summary']['outcome']=='deferred'
    assert (run/'state.json').read_bytes()==before


def test_request_without_response_is_unknown_not_confirmed_model_observation(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,_=fixture_run(tmp_path)
    (run/'nodes/0_visual/reply_01.json').unlink()
    visual=next(s for s in collect_data(tmp_path)['runs'][0]['stages'] if s['id']=='visual')
    image=visual['rounds'][0]['images'][0]
    assert not image['seen_by_model'] and image['exposure_status']=='unknown'


def test_attempt_directories_follow_numeric_execution_order(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,_=fixture_run(tmp_path)
    original=run/'nodes/0_visual/request_01.json.gz'
    for name in ('10_visual','2_visual'):
        target=run/'nodes'/name;target.mkdir()
        (target/'request_01.json.gz').write_bytes(original.read_bytes())
    visual=next(s for s in collect_data(tmp_path)['runs'][0]['stages'] if s['id']=='visual')
    assert [r['attempt'] for r in visual['rounds']]==['0_visual','2_visual','10_visual']


def test_script_data_is_safe_and_offline(tmp_path):
    from experiments.hybrid_line_b.dashboard import render_html
    html=render_html({'runs':[],'images':{},'text':'</script><script>alert(1)</script>'},{'fingerprint':'abc','approved_at':'today'})
    assert '</script><script>alert(1)' not in html
    assert 'cdn.' not in html and 'fetch(' not in html
    assert 'application/json' in html and 'lang="zh-CN"' in html


def test_approval_detects_scientific_code_change(tmp_path):
    from experiments.hybrid_line_b.dashboard import fingerprint,require_approved
    p=tmp_path/'src/a.py';p.parent.mkdir();p.write_text('a=1')
    approved={'fingerprint':fingerprint(tmp_path)['fingerprint']}
    require_approved(tmp_path,approved)
    p.write_text('a=2')
    with pytest.raises(ValueError,match='批准'):require_approved(tmp_path,approved)


def test_snapshot_approval_does_not_change_run_protocol(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    root,run,_=fixture_run(tmp_path)
    (run/'executed_protocol.json').write_text('{"revision":"old-runtime"}')
    data=collect_data(tmp_path)
    assert data['runs'][0]['protocol']=='old-runtime'


def test_empty_cohort_has_honest_empty_state(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    assert collect_data(tmp_path)['runs']==[]


def test_publish_needs_approval_and_preserves_approved_page_on_drift(tmp_path):
    from experiments.hybrid_line_b.dashboard import publish,OUTPUT
    fixture_run(tmp_path)
    with pytest.raises(ValueError,match='批准'):publish(tmp_path)
    result=publish(tmp_path,approve=True)
    assert result['api_calls']==0 and (tmp_path/OUTPUT).is_file()
    backend=(tmp_path/'B线详细后端.html').read_text(encoding='utf8')
    assert 'B线流程总览.html#backend' in backend
    before=(tmp_path/OUTPUT).read_bytes()
    source=tmp_path/'src/new.py';source.parent.mkdir();source.write_text('new=True')
    with pytest.raises(ValueError,match='批准'):publish(tmp_path)
    assert (tmp_path/OUTPUT).read_bytes()==before


def test_runtime_source_keys_are_normalized_for_display_comparison(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,_=fixture_run(tmp_path)
    (run/'executed_sources.json').write_text(json.dumps({'src\\example.py':'abc'}))
    assert collect_data(tmp_path)['runs'][0]['runtime_sources']=={'src/example.py':'abc'}


def test_changed_sealed_record_refuses_refresh(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    root,run,_=fixture_run(tmp_path)
    records={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'runs').rglob('*') if p.is_file()}
    (root/'predictions_sealed.json').write_text(json.dumps(records))
    (run/'state.json').write_text((run/'state.json').read_text().replace('unknown','changed'))
    with pytest.raises(ValueError,match='封存'):collect_data(tmp_path)


def test_input_bundle_must_match_run_binding(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,_=fixture_run(tmp_path)
    bundle=tmp_path/'bundle.json';bundle.write_text('{"images":[]}')
    (run/'input_binding.json').write_text(json.dumps({'original':{'bundle_path':str(bundle),'bundle_sha256':'0'*64}}))
    with pytest.raises(ValueError,match='输入'):collect_data(tmp_path)


def test_old_claims_and_generated_images_are_marked_historical(tmp_path):
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,raw=fixture_run(tmp_path)
    state=json.loads((run/'state.json').read_text());state['version']=1
    state['claims']=[{'node':'stitch','version':0,'subject':'S1','text':'old assertion','evidence':['E1']}]
    (run/'state.json').write_text(json.dumps(state))
    path=run/'tools/algorithms_V0000/stitch_a.png';path.parent.mkdir(parents=True);path.write_bytes(raw)
    stitch=next(s for s in collect_data(tmp_path)['runs'][0]['stages'] if s['id']=='stitch')
    assert stitch['claims'][0]['historical'] is True
    assert 'V0000' in stitch['images'][0]['caption'] and '历史' in stitch['images'][0]['caption']


def test_enhanced_masks_are_separate_from_model_request_images(tmp_path):
    import numpy as np
    from experiments.hybrid_line_b.dashboard import collect_data
    _,run,raw=fixture_run(tmp_path)
    m=np.zeros((300,300),bool);m[145:150,153:156]=True
    archive=run/'masks';archive.mkdir();np.savez(archive/'V0000.npz',S1=m)
    context=tmp_path/'context.npz';np.savez(context,data=np.ones((300,300)),center=[149,149])
    bundle=tmp_path/'bundle.json';bundle.write_text(json.dumps({'images':[],'private_context':{'path':str(context),'sha256':hashlib.sha256(context.read_bytes()).hexdigest()}}))
    (run/'input_binding.json').write_text(json.dumps({'original':{'bundle_path':str(bundle),'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest()}}))
    data=collect_data(tmp_path);visual=next(s for s in data['runs'][0]['stages'] if s['id']=='visual')
    assert visual['mask_inspector']['structures'][0]['id']=='S1'
    assert visual['poster']['seen_by_model'] is False
    assert visual['rounds'][0]['images'][0]['image_id']==hashlib.sha256(raw).hexdigest()
