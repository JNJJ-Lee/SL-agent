import numpy as np
import pytest

def scene(strong=False):
    y,x=np.indices((64,64));ring=(abs(np.hypot(x-32,y-30)-15)<1.2)&(y>=30)
    compact=(x-32)**2+(y-51)**2<5
    bridge=(abs(x-32)<2)&(y>=45)&(y<=51)
    target=(ring&(x>=23)&(x<=41))|compact|bridge
    refs=ring&~target
    residual=ring*8.+compact*15.+bridge*(10. if strong else .1)
    return dict(data=residual.copy(),residual=residual,rms=np.ones(ring.shape)),target,compact,refs

def test_attachment_partitions_conserve_and_never_label_bright_branch_noise():
    from experiments.hybrid_line_b.arc_attachments.tools import analyse
    arrays,target,compact,refs=scene(True);before=target.copy()
    out=analyse(arrays,target,compact,refs,[32,51],3.)
    assert out['candidates'] and np.array_equal(target,before)
    assert out['geometry_external']['target_used_for_fit'] is False
    assert out['geometry_joint']['original_target_used_for_fit'] is True
    assert out['geometry_joint']['original_target_training_pixels']==out['unaffected_target_pixels']
    for q in out['candidates']:
        pieces=[q[k] for k in ('kept','compact','attachment')]
        assert sum(int(m.sum()) for m in pieces)==int(target.sum())
        assert np.array_equal(np.logical_or.reduce(pieces),target)
        assert not q['contamination_confirmed']
        if q['method']=='weak_and_offtrack':
            assert not (q['attachment']&(arrays['residual']>=5)).any()

def test_empty_reference_abstains_and_invalid_shape_rejected():
    from experiments.hybrid_line_b.arc_attachments.tools import analyse
    arrays,target,compact,refs=scene()
    out=analyse(arrays,target,compact,np.zeros(target.shape,bool),[32,51],3.)
    assert out['status']=='insufficient_reference' and not out['candidates']
    with pytest.raises(ValueError):analyse(arrays,target,compact[:-1],refs,[32,51],3.)

def test_psf_scale_statistic_protects_coherent_low_pixel_signal():
    from experiments.hybrid_line_b.arc_attachments.tools import _coherent
    plane=np.ones((40,40))*1.5;rms=np.ones(plane.shape)
    assert _coherent(plane,rms,np.ones(plane.shape,bool),3.)[20,20]>3

def test_invalid_background_outside_target_cannot_pollute_coherent_test():
    from experiments.hybrid_line_b.arc_attachments.tools import analyse
    arrays,target,compact,refs=scene();bg=np.zeros(target.shape);bg[30,32]=np.nan
    with pytest.raises(ValueError):analyse(arrays,target,compact,refs,[32,51],3.,background=bg)
