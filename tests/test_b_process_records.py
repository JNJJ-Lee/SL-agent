import json
import numpy as np


def test_projection_preserves_rejected_actions_and_missing_history():
    from experiments.hybrid_line_b.process_records import project_stage
    stage={'id':'visual','rounds':[{'number':1,'attempt':'0_visual','call':1,
        'actions':[{'name':'inspect','arguments':'{}','result':{'status':'rejected','error':'bad'}}]}]}
    rows=project_stage(stage)
    assert rows[0]['status']=='not_recorded'
    assert len(rows)==2 and rows[1]['status']=='rejected'
    assert rows[1]['source']=='nodes/0_visual/reply_01.json'
    assert project_stage({'id':'foreground','rounds':[]})[0]['status']=='not_recorded'


def test_append_journal_preserves_existing_events(tmp_path):
    from experiments.hybrid_line_b.process_records import record_event
    record_event(tmp_path,'visual','inspect',{'bounds':[1,2,3,4]}, {'status':'rejected'},0,0,.02)
    before=(tmp_path/'process.jsonl').read_bytes()
    record_event(tmp_path,'visual','restore_version',{}, {'status':'ok'},0,1,.03)
    assert (tmp_path/'process.jsonl').read_bytes().startswith(before)
    rows=[json.loads(line) for line in (tmp_path/'process.jsonl').read_text().splitlines()]
    assert rows[1]['version_after']==1 and rows[0]['seconds']==.02


def test_foreground_capture_exports_actual_copies_and_failure(tmp_path):
    from experiments.hybrid_line_b.process_records import capture_program_foreground
    from expert_agent.vision.foreground_capture import _active
    model=np.ones((4,4))
    with capture_program_foreground(tmp_path) as capture:
        assert _active.get() is capture
        capture.candidate('trial1','bank',model,model*2,success=True)
        model[:]=9
    assert _active.get() is None
    with np.load(tmp_path/'foreground_arrays.npz') as saved:
        assert np.all(saved['trial1_model']==1)
    metadata=json.loads((tmp_path/'foreground_process.json').read_text())
    assert metadata['candidates'][0]['candidate_id']=='trial1'
    assert metadata['optimizer_updates']=='not_recorded'
    try:
        with capture_program_foreground(tmp_path/'failed'):
            raise RuntimeError('test fit failure')
    except RuntimeError:
        pass
    assert json.loads((tmp_path/'failed/foreground_process.json').read_text())['status']=='failed'


def test_old_recognition_capture_is_replay_not_original_history(tmp_path):
    from experiments.hybrid_line_b.process_records import capture_recognition
    capture_recognition(tmp_path/'new',np.ones((3,3)),np.eye(3,dtype=bool),np.ones((3,3),bool),'model')
    record=json.loads((tmp_path/'new/recognition_process.json').read_text())
    assert record['origin']=='actual_replay_not_original_history'
    assert record['selected_pixels']==3 and record['internal_layers']=='not_recorded'


def test_red_blue_view_preserves_sign_grid_and_missing_rms(tmp_path):
    from experiments.hybrid_line_b.dashboard import foreground_views,Images,sha
    import base64,io
    from PIL import Image
    path=tmp_path/'native.npz'
    np.savez(path,residual=np.array([[5.,-5.],[0.,0.]]),rms=np.array([[1.,1.],[0.,1.]]))
    store=Images(tmp_path)
    views=foreground_views({'private_context':{'path':str(path),'sha256':sha(path.read_bytes())}},store)
    assert views[0]['seen_by_model'] is False
    pixels=np.asarray(Image.open(io.BytesIO(base64.b64decode(store.values[views[0]['image_id']]['src'].split(',')[1]))))
    assert pixels[1,0,0]>pixels[1,0,2]  # positive residual is red, bottom left
    assert pixels[1,1,2]>pixels[1,1,0]  # negative residual is blue
    assert list(pixels[0,0])==[140,140,140]
