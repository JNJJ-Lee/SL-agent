import json,os
def test_recorded_operations_take_precedence_over_file_times(tmp_path):
    from experiments.hybrid_line_b.run_timeline import run_timeline
    d=tmp_path/'nodes/0_visual';d.mkdir(parents=True)
    (d/'process.jsonl').write_text('\n'.join(json.dumps({'timestamp':t}) for t in ['2026-11-26T20:00:00+08:00','2026-11-26T12:05:00Z']))
    t=run_timeline(tmp_path)
    assert t['source']=='recorded_operations'
    assert t['first_at']=='2026-11-26T12:00:00+00:00' and t['last_at']=='2026-11-26T12:05:00+00:00'
def test_legacy_file_time_is_explicitly_not_a_recorded_start(tmp_path):
    from experiments.hybrid_line_b.run_timeline import run_timeline
    p=tmp_path/'nodes/0_visual/reply_01.json';p.parent.mkdir(parents=True);p.write_text('{}');os.utime(p,(1000000000,1000000000))
    t=run_timeline(tmp_path)
    assert t['source']=='artifact_mtime' and t['sort_epoch']==1000000000
    assert '非运行起止' in t['note']
def test_missing_and_naive_time_are_not_invented(tmp_path):
    from experiments.hybrid_line_b.run_timeline import run_timeline
    assert run_timeline(tmp_path)['source']=='unknown'
    d=tmp_path/'nodes/0_visual';d.mkdir(parents=True)
    (d/'process.jsonl').write_text(json.dumps({'timestamp':'2026-11-26T20:00:00'}))
    assert run_timeline(tmp_path)['source']=='unknown'

def test_diagnostic_caption_identifies_extrapolation_and_original_version():
    from experiments.hybrid_line_b.dashboard import _image_info
    state={'version':1,'receipts':{'E1':{'kind':'deblend_diagnostic','version':0,'value':{'references':['S2','S3'],'geometry':{'selected_track':'circle','status':'unstable_or_extrapolated','point_outside_observed_track':True},'view':{'sha256':'abc','bounds':[1,2,3,4]}}}}}
    state['receipts']['E2']={'kind':'version_comparison','version':1,'value':{'view':{'sha256':'abc','bounds':[1,2,3,4]}}}
    label,caption=_image_info(state)['abc']
    assert '诊断' in label and 'V0' in caption and 'True' in caption and '不能直接' in caption
