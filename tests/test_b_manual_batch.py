from pathlib import Path
import pytest


def test_selection_requires_native_fits_and_deduplicates(tmp_path):
    from experiments.hybrid_line_b.manual_batch import selected_inputs
    path=tmp_path/'one.fits';path.write_bytes(b'SIMPLE  ='+b' '*3000)
    assert len(selected_inputs([path,path]))==1
    other=tmp_path/'other.fits';other.write_bytes(path.read_bytes())
    assert len(selected_inputs([path,other]))==1
    bad=tmp_path/'secret.json';bad.write_text('{}')
    with pytest.raises(ValueError):selected_inputs([bad])


@pytest.mark.parametrize('budget',[0,21,float('nan')])
def test_invalid_budget_cannot_start(tmp_path,budget):
    from experiments.hybrid_line_b.manual_batch import run_selected
    with pytest.raises(ValueError):run_selected(tmp_path,[],tmp_path/'outputs/u1',budget)
    assert not (tmp_path/'outputs/u1').exists()


def test_existing_output_and_outside_lane_rejected(tmp_path):
    from experiments.hybrid_line_b.manual_batch import run_selected
    outside=tmp_path.parent/'escape'
    with pytest.raises(ValueError):run_selected(tmp_path,[],outside,20)


def test_ui_upload_validation_is_filename_safe():
    from experiments.hybrid_line_b.manual_batch_ui import validate_upload
    assert validate_upload('one.fits',b'SIMPLE  ='+b' '*80)=='one.fits'
    for name in ['../x.fits','C:\\x.fits','key.json']:
        with pytest.raises(ValueError):validate_upload(name,b'SIMPLE  =')
    with pytest.raises(ValueError):validate_upload('one.fits',b'not fits')


def test_unknown_job_never_resolves_arbitrary_files(tmp_path):
    from experiments.hybrid_line_b.manual_batch_ui import Controller
    c=Controller(tmp_path)
    assert c.status()['status']=='idle'
    assert c.result_path('anything') is None
    assert not (tmp_path/'outputs').exists()


def test_upload_never_runs_until_start_and_keeps_names(tmp_path,monkeypatch):
    from experiments.hybrid_line_b import manual_batch_ui as ui
    calls=[]
    def run(lane,paths,output,budget,progress,stop,**kwargs):
        calls.append((paths,budget))
        progress(dict(status='completed',current='',runs=[dict(file=Path(paths[0]).name,status='completed')]))
    monkeypatch.setattr(ui,'run_selected',run)
    c=ui.Controller(tmp_path)
    c.upload('chosen.fits',b'SIMPLE  ='+b' '*80)
    assert not calls
    c.start(2);c.worker.join(timeout=2)
    assert calls[0][1]==2
    assert c.status()['runs'][0]['file']=='chosen.fits'


def test_cases_share_budget_and_stop_without_new_ledger(tmp_path,monkeypatch):
    import json
    import numpy as np
    from astropy.io import fits
    from types import SimpleNamespace
    from expert_agent.core.llm_client import BudgetLedger
    from experiments.hybrid_line_b import manual_batch as batch,dashboard
    (tmp_path/'ISOLATION.json').write_text(json.dumps({'source_root':str(tmp_path/'original')}))
    files=[]
    for i in range(3):
        path=tmp_path/f'{i}.fits';fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(np.ones((2,2))*i,name='VIS_FLUX')]).writeto(path);files.append(path)
    quality=SimpleNamespace(model_method='test')
    def prepare(raw,out):
        (out/'program').mkdir(parents=True);p=out/'bundle.json';p.write_text('{}')
        return SimpleNamespace(data_quality=quality),{'bundle_file':str(p)}
    monkeypatch.setattr(batch,'prepare_input',prepare)
    monkeypatch.setattr(batch,'scientific_sources',lambda lane:{})
    monkeypatch.setattr(batch,'load_context',lambda bundle:dict(arrays={},masks={'A1':np.ones((2,2),bool)},center=[1,1]))
    class State:
        def __init__(self,out,*args):self.directory=out;out.mkdir(parents=True)
    monkeypatch.setattr(batch,'Workspace',State)
    fake_tools=lambda *args:None
    fake_tools.review_enabled=False
    monkeypatch.setattr(batch,'ScienceTools',fake_tools)
    roots=[]
    def orchestrate(state,tools,factory,directory):
        client=factory('visual');roots.append(client.root)
        ledger=BudgetLedger(client.config,client.root);key=ledger.reserve(.35);ledger.finish(key,.3)
        return {'workflow_completed':True,'shadow_grade':{'shadow_grade':'B'}}
    monkeypatch.setattr(batch,'orchestrate',orchestrate)
    monkeypatch.setattr(dashboard,'collect_data',lambda *args,**kwargs:{})
    monkeypatch.setattr(dashboard,'render_html',lambda *args:'<html>test</html>')
    monkeypatch.setattr(dashboard,'fingerprint',lambda lane:{})
    published=[]
    monkeypatch.setattr(batch,'publish_global_dashboard',lambda lane:published.append(lane) or {'status':'updated'})
    out=tmp_path/'outputs/u1';result=batch.run_selected(tmp_path,files,out,.5)
    assert len(roots)==2 and roots[0]==roots[1]==out/'llm'
    assert result['estimated_RMB']==pytest.approx(.3)
    assert result['status']=='incomplete' and len(result['runs'])==2
    assert result['runs'][1]['status']=='failed'
    assert not (out/'prepared/C003').exists()
    assert '0.fits' in (out/'流程.html').read_text(encoding='utf8')
    assert published==[tmp_path]
    assert result['dashboard_sync']['status']=='updated'


def test_manual_import_does_not_reuse_historical_case_story():
    from experiments.hybrid_line_b.reading_guide import annotate
    run=dict(id='u::C104_r1',case='C104',name='C104_r1',dataset='u',target='manual_fits_batch',workflow_completed=True)
    annotate([run])
    assert '5' not in run['reading_guide']['result']
    assert '本次导入' in run['reading_guide']['result']


def test_saved_page_keeps_original_names_and_no_structure(tmp_path):
    from experiments.hybrid_line_b.manual_batch import write_summary_page
    write_summary_page(tmp_path,[{'original_name':'my chosen.fits'},{'original_name':'later.fits'}],
        [{'run':'C001_r1','status':'no_structure'}],'stopped',0.,20.)
    text=(tmp_path/'流程.html').read_text(encoding='utf8')
    assert 'my chosen.fits' in text and '未检出结构' in text
    assert 'later.fits' in text and '尚未运行' in text


def test_runtime_refresh_never_approves_source_drift(tmp_path, monkeypatch):
    from experiments.hybrid_line_b import manual_batch as batch,dashboard
    called=[]
    def publish(lane,approve=False):
        called.append((lane,approve));raise ValueError('source drift')
    monkeypatch.setattr(dashboard,'publish',publish)
    result=batch.publish_global_dashboard(tmp_path)
    assert called==[(tmp_path,False)]
    assert result['status']=='waiting_approval' and 'source drift' in result['reason']


def test_connection_failure_names_interrupted_node():
    from experiments.hybrid_line_b.manual_batch import interruption_reason
    reason=interruption_reason(dict(workflow_completed=False,nodes={'system':[{'records':[{'error':'connection_error'}]}]}))
    assert '系统组合' in reason and '连接失败' in reason and '未自动重试' in reason


def test_restart_exposes_saved_batches_without_starting_work(tmp_path):
    import json
    from experiments.hybrid_line_b.manual_batch_ui import Controller
    root=tmp_path/'outputs/hybrid_line_b/u1';root.mkdir(parents=True)
    (root/'summary.json').write_text(json.dumps(dict(target='manual_fits_batch',status='incomplete',total=18,runs=[{}],current='connection_error')))
    (root/'流程.html').write_text('saved')
    controller=Controller(tmp_path)
    assert controller.worker is None
    assert controller.result_path('u1')==root/'流程.html'
    row=controller.status()['history'][0]
    assert row['attempted']==1 and row['total']==18 and row['current']=='connection_error'


def test_dashboard_keeps_manual_outcomes_and_ignores_nested_tests(tmp_path):
    import json
    from experiments.hybrid_line_b.dashboard import collect_data
    base=tmp_path/'outputs/hybrid_line_b'
    def fixture(root):
        root.mkdir(parents=True)
        (root/'summary.json').write_text(json.dumps(dict(target='manual_fits_batch',total=2,
            runs=[dict(run='C001_r1',file='empty.fits',status='no_structure')])) )
        (root/'protocol.json').write_text(json.dumps(dict(inputs=[dict(original_name='empty.fits'),dict(original_name='later.fits')])))
    fixture(base/'u1');fixture(base/'audit/pytest_tmp/fake')
    other=base/'unrelated_analysis';other.mkdir()
    (other/'summary.json').write_text('[]')
    fake=base/'audit/pytest_tmp/fake/runs/C999_r1';fake.mkdir(parents=True)
    (fake/'state.json').write_text(json.dumps(dict(version=0,active=[],relations=[])))
    data=collect_data(tmp_path)
    assert [r['original_name'] for r in data['runs']]==['empty.fits','later.fits']
    assert [r['outcome'] for r in data['runs']]==['no_structure','not_started']
    assert all(s['status']=='not_run' for r in data['runs'] for s in r['stages'])
    assert len(collect_data(tmp_path,dataset=base/'u1')['runs'])==2
