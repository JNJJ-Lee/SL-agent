import numpy as np
from astropy.io import fits
import pytest
from experiments.llm_first_arc_discovery.core import RawScene
from experiments.hybrid_line_b.regions import Regions


def make(tmp_path):
    raw=np.ones((300,300));raw[147:151,165:169]=5
    baseline=np.zeros_like(raw,bool);baseline[145:148,145:148]=True
    probability=np.zeros_like(raw);probability[baseline]=.9;probability[147:151,165:169]=.65
    arrays=dict(data=raw,rms=np.ones_like(raw),model=np.ones_like(raw),residual=raw-1,
                structure_pixel_probability=probability,structure_pixel_domain=np.ones_like(raw,bool),structure_pixel_mask=baseline)
    scene=RawScene(raw,np.ones_like(raw),fits.Header(),{'raw_sha256':'test'})
    return Regions(scene,arrays,[150,150],.777,tmp_path/'regions'),baseline


def test_new_pixels_are_measured_and_old_revision_preserved(tmp_path):
    r,old=make(tmp_path)
    result=r.inspect('T21')
    assert result['candidates']
    cid=result['candidates'][0]['id']
    before=r.current.copy();v=r.apply(cid,'observed extension','foreground remains possible')
    assert np.array_equal(before,old)
    assert np.all(r.current[old]) and r.current.sum()>old.sum()
    assert not r.can_finish()
    r.mark_delivered(v['version'])
    assert r.can_finish()
    assert np.array_equal(np.load(r.directory/'V0000.npy'),old)
    assert v['dependent_measurements_invalidated']
    assert fits.getdata(r.directory/(v['version']+'.fits')).shape==(300,300)


def test_unknown_or_uninspected_candidates_cannot_be_applied(tmp_path):
    r,_=make(tmp_path)
    with pytest.raises(ValueError):r.apply('invented','reason','uncertain')
    with pytest.raises(ValueError):r.inspect('T99')


def test_empty_roi_stays_empty_without_snap_or_fake_mask(tmp_path):
    r,_=make(tmp_path)
    assert r.inspect('T00')['candidates']==[]
    assert r.version==0
