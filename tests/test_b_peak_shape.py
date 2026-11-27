import numpy as np
import pytest
def scene():
    yy,xx=np.indices((64,64));r=np.hypot(xx-32,yy-28)
    arc=np.exp(-.5*((r-15)/1.1)**2)*10*(yy>28)
    peak=35*np.exp(-.5*(((xx-34)/1.4)**2+((yy-46)/1.8)**2))
    target=(arc+peak)>3
    return dict(data=arc+peak,rms=np.ones((64,64)),residual=arc+peak),target,abs(r-15)
def test_shape_partition_survives_extrapolation_without_changing_input():
    from experiments.hybrid_line_b.peak_shape.tools import analyse
    arrays,m,track=scene();old=m.copy();a=analyse(arrays,m,[34,46],3.5,distance_map=track,extrapolated=True)
    assert a['candidates'] and a['extrapolated']
    assert np.array_equal(m,old)
    for p in a['candidates']:
        assert not (p['arc']&p['compact']).any()
        assert np.array_equal(p['arc']|p['compact'],m)
        assert not (p['recovery']&m).any()
        assert p['contamination_confirmed'] is False
        assert set(p['recovery_amplitude_sensitivity'])=={'0.8','1.0','1.2'}
def test_no_positive_peak_and_invalid_inputs_do_not_invent_detection():
    from experiments.hybrid_line_b.peak_shape.tools import analyse
    arrays,m,_=scene()
    with pytest.raises(ValueError):analyse(arrays,m,[100,100],3.)
    arrays={k:(v*0 if k!='rms' else v) for k,v in arrays.items()}
    assert analyse(arrays,m,[34,46],3.)['status']=='no_local_positive_peak'

def test_residual_only_signal_cannot_be_claimed_as_recovery():
    from experiments.hybrid_line_b.peak_shape.tools import analyse
    arrays,m,track=scene();m=arrays['residual']>7;arrays['data']=np.zeros(m.shape)
    a=analyse(arrays,m,[34,46],3.5,distance_map=track,extrapolated=True)
    assert all(not p['recovery'].any() for p in a['candidates'])

def test_failed_fit_is_saved_but_cannot_generate_subtraction_candidates(monkeypatch):
    from experiments.hybrid_line_b.peak_shape import tools
    arrays,m,track=scene()
    bad=dict(component=np.ones(m.shape),elliptical_radius_squared=np.ones(m.shape),measurement={'success':False})
    monkeypatch.setattr(tools,'_fit',lambda *args:bad)
    result=tools.analyse(arrays,m,[34,46],3.5,distance_map=track,extrapolated=True)
    assert result['status']=='local_fit_failed' and result['candidates']==[]

def test_shape_tool_next_packet_has_measurements(tmp_path):
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.scoped_handoff.tools import ScopedTools
    from astropy.io import fits
    y,x=np.indices((300,300));r=np.hypot(x-150,y-150);angle=np.arctan2(y-150,x-150)
    ring=(abs(r-25)<1.5)&(angle>.2)&(angle<2.8)
    target=ring&(angle>1)&(angle<1.6);refs=ring&~target
    target|=(x-152)**2+(y-181)**2<9
    data=ring*4.+25*np.exp(-((x-152)**2+(y-181)**2)/2)
    arrays=dict(data=data,residual=data,rms=np.ones(data.shape),model=np.zeros(data.shape))
    s=Workspace(tmp_path/'run',arrays,{'S1':target,'S2':refs},[150,150],fits.Header())
    np.savez(tmp_path/'psf.npz',psf_fwhm=2.4)
    t=ScopedTools(s,{'private_context':{'path':str(tmp_path/'psf.npz')}},tmp_path)
    t.execute('visual','investigate_arc',dict(target='S1',references=['S2'],point=[152,181],reason='offline program integration test'))
    packet=t.packet('visual')
    rows=[row for row in packet['text']['candidate_review'] if row['method'].startswith('local_compact_shape')]
    assert rows and all(row['kept']['pixels']+row['separated']['pixels']==int(target.sum()) for row in rows)
    s.consume_view(s.version)
    for eid in packet['evidence_ids']:
        s.receipts[eid]['consumed']=True;s.receipts[eid]['consumed_by']=['visual']
    t.after_consumed('visual',packet)
    old_union=np.logical_or.reduce(list(s.masks.values()))
    result=t.execute('visual','choose_partition',dict(proposal=rows[0]['id'],decision='separate_uncertain',reason='program test keeps both parts unknown'))
    assert result['status']=='changed' and s.version==1
    assert np.array_equal(old_union,np.logical_or.reduce([s.masks[sid] for sid in s.active]))
