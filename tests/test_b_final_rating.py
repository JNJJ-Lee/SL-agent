import json,hashlib
from pathlib import Path
import numpy as np
import pytest

def test_final_model_packaged_and_rejects_answers():
    from experiments.hybrid_line_b.final_rating import model,parameters
    m=parameters();assert m['version']=='scoped_monotone_gam_v1'
    with pytest.raises(ValueError):model.infer({'expert':'A'},m)

def saved_run(tmp_path):
    run=tmp_path/'runs'/'example';run.mkdir(parents=True)
    y,x=np.indices((300,300));r=np.hypot(x-149,y-149);angle=np.degrees(np.arctan2(y-149,x-149))
    masks={'S1':(r>22)&(r<27)&(angle>10)&(angle<150),'S2':(r>23)&(r<27)&(angle<-40)&(angle>-140)}
    fg=100*np.exp(-r/10);res=np.random.default_rng(42).normal(0,1,(300,300))+8*(masks['S1']|masks['S2']);ctx=tmp_path/'context.npz'
    np.savez(ctx,data=fg+res,model=fg,residual=res,rms=np.ones_like(res),center=np.array([149.,149.]),psf_fwhm=3.)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    bundle=tmp_path/'bundle.json';bundle.write_text(json.dumps({'private_context':{'path':str(ctx),'sha256':digest(ctx)}}))
    (run/'input_binding.json').write_text(json.dumps({'original':{'bundle_path':str(bundle),'bundle_sha256':digest(bundle),'raw_fits_sha256':'0'*64,'foreground_method':'synthetic_traditional'}}))
    state={'version':0,'active':['S1','S2'],'relations':{'images':{'I1':['S1'],'I2':['S2']},'systems':{'H1':['I1','I2']}},'nodes':{'system':{'decision':{'ids':['H1'],'outcome':'selected'}}}}
    (run/'state.json').write_text(json.dumps(state));(run/'workflow.json').write_text(json.dumps({'workflow_completed':True,'grade':{'unresolved':{'system':[]}}}));(run/'masks').mkdir();np.savez(run/'masks/V0000.npz',**masks)
    return run

def test_fresh_saved_measurement_needs_no_author_data(tmp_path):
    from experiments.hybrid_line_b.final_rating.adapter import grade_saved
    run=saved_run(tmp_path);result=grade_saved(run)
    assert result['shadow_grade'] in ('A','B','C')
    assert result['rules_engine']=='b_final_monotone_20261201'
    assert result['expert_reference_used'] is False
    assert result['selection']['primary_members']
    assert (run/'grading/final_facts.json').is_file()
    assert result['calibrated'] is True

def test_incomplete_or_no_selected_system_is_not_guessed(tmp_path):
    from experiments.hybrid_line_b.final_rating.adapter import grade_saved
    run=saved_run(tmp_path);(run/'workflow.json').write_text(json.dumps({'workflow_completed':False}))
    result=grade_saved(run);assert result['shadow_grade']=='insufficient'

def test_missing_colour_is_not_fabricated(tmp_path):
    from experiments.hybrid_line_b.final_rating.adapter import grade_saved
    result=grade_saved(saved_run(tmp_path));assert result['facts']['base']['color_contrast'] is None and result['facts']['base']['color_consistency'] is None

def test_live_entry_reports_new_engine_and_no_old_grade_fallback(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from experiments.hybrid_line_b import live_closure
    from experiments.hybrid_line_b.final_rating import adapter
    tools=SimpleNamespace(s=SimpleNamespace(directory=tmp_path))
    monkeypatch.setattr(live_closure,'finalize_legacy',lambda *a:{'shadow_grade':'A','official_grade':{'status':'not_loaded'}},raising=False)
    monkeypatch.setattr(adapter,'grade_saved',lambda *a,**k:dict(shadow_grade='B',rules_engine=adapter.ENGINE,calibrated=True))
    assert live_closure.finalize(tools,{'preferred_systems':['H1']},True)['shadow_grade']=='B'
    def fail(*a,**k):raise ValueError('Unavailable real measurement')
    monkeypatch.setattr(adapter,'grade_saved',fail)
    result=live_closure.finalize(tools,{'preferred_systems':['H1']},True)
    assert result['shadow_grade']=='insufficient' and result['errors']

def test_live_colour_uses_selected_structure_masks(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from experiments.hybrid_line_b import live_closure
    from experiments.hybrid_line_b.final_rating import adapter
    calls=[];m=np.ones((3,3),bool)
    colour=SimpleNamespace(audit={'status':'available'},measure=lambda arrays,masks,*args:calls.append(set(masks)))
    state=SimpleNamespace(directory=tmp_path,masks={'S1':m,'S2':m,'S3':m},relations={'images':{'I1':['S1','S2'],'I2':['S3']},'systems':{'H1':['I1']}},arrays={},center=[1,1])
    tools=SimpleNamespace(s=state,colour=colour,_psf=lambda:3.,foreground_method='synthetic')
    monkeypatch.setattr(adapter,'grade_saved',lambda *a,**k:dict(shadow_grade='B'))
    live_closure.finalize(tools,{'preferred_systems':['H1']},True)
    assert calls==[{'S1','S2'}]

def test_colour_requires_current_S_pixel_and_raw_bindings(tmp_path):
    from experiments.hybrid_line_b.final_rating.adapter import load_colors
    masks={'S1':np.ones((3,3),bool)};digest=hashlib.sha256(masks['S1'].astype('uint8').tobytes()).hexdigest();(tmp_path/'colour').mkdir()
    for name,keys,raw in [('good',{'S1':digest},'raw'),('image',{'I1':digest},'raw'),('stale',{'S1':'0'*64},'raw'),('wrongraw',{'S1':digest},'other')]:
        (tmp_path/'colour'/f'{name}.json').write_text(json.dumps({'binding':{'raw_sha256':raw,'masks':keys},'test_name':name}))
    assert [r['test_name'] for r in load_colors(tmp_path,{'raw_fits_sha256':'raw'},masks)]==['good']
