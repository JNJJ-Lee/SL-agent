import json
import numpy as np
import pytest
from astropy.io import fits
from experiments.llm_first_arc_discovery.core import RawScene, View, rasterize, MaskStore


def scene(tmp_path):
    a=np.zeros((300,300)); a[20:30,40:50]=10; a[0,299]=99
    rms=np.ones_like(a); rms[25,45]=0; a[26,46]=np.nan
    p=tmp_path/'raw.fits'
    fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(a,name='VIS_FLUX'),fits.ImageHDU(rms,name='VIS_RMS')]).writeto(p)
    return RawScene.load(p)


def test_view_pixel_centres_roundtrip():
    v=View((10,20,70,80),3)
    for x,y in [(10,20),(69,79),(40,50)]:
        assert np.allclose(v.to_native(*v.to_display(x,y)),[x,y])
    assert v.to_display(10,79)==(1.,1.)
    assert v.to_display(69,20)==(178.,178.)


def test_fixed_tiles_are_coordinate_regions_not_candidates():
    m=rasterize({'kind':'tiles','tiles':['T14','T24']},(300,300))
    assert m.sum()==5000 and m[219,68] and not m[199,68]
    with pytest.raises(ValueError): rasterize({'kind':'tiles','tiles':['T66']},(300,300))


def test_raw_and_invalid_mask_persist_without_flip(tmp_path):
    s=scene(tmp_path); store=MaskStore(s,tmp_path/'masks')
    r=store.propose({'kind':'polygon','points':[[40,20],[49,20],[49,29],[40,29]]},'test','foreground','uncertain')
    m=store.mask(r['candidate_id']); assert m.sum()==98 and m[20,40] and not m[25,45] and not m[26,46]
    assert np.array_equal(fits.getdata(tmp_path/'masks'/r['mask_fits']).astype(bool),m)
    assert np.array_equal(np.load(tmp_path/'masks'/r['mask_npy']),m)
    assert s.flux[0,299]==99


@pytest.mark.parametrize('region',[
 {'kind':'box','bounds':[-1,1,4,5]},
 {'kind':'polygon','points':[[1,1],[1,1],[1,1]]},
 {'kind':'point','point':[float('nan'),10],'radius':2},
 {'kind':'box','bounds':[2,2,1,1]}])
def test_bad_coordinates_rejected(region):
    with pytest.raises(ValueError): rasterize(region,(300,300))


def test_threshold_no_foreground_claim_and_version_history(tmp_path):
    s=scene(tmp_path); store=MaskStore(s,tmp_path/'masks')
    a=store.propose({'kind':'box','bounds':[35,15,55,35]},'test','foreground','uncertain')
    old=store.mask(a['candidate_id']).copy()
    b=store.refine(a['candidate_id'],'threshold',{'k':3.,'seed':[42,22]})
    assert b['parent_version']==a['version'] and b['version']!=a['version']
    assert store.mask(a['candidate_id']).sum()==98
    assert np.array_equal(np.load(tmp_path/'masks'/a['mask_npy']),old)
    assert b['measurements']['foreground_subtracted'] is False


def test_roi_growth_cannot_escape_original_box(tmp_path):
    s=scene(tmp_path); store=MaskStore(s,tmp_path/'masks')
    a=store.propose({'kind':'box','bounds':[40,20,50,30]},'test','foreground','uncertain')
    b=store.refine(a['candidate_id'],'dilate',{'iterations':2})
    assert store.mask(a['candidate_id']).sum()>98
    assert b['measurements']['foreground_subtracted'] is False
    assert b['operation']=='dilate'


def test_unknown_id_and_invalid_rms_fail(tmp_path):
    s=scene(tmp_path); store=MaskStore(s,tmp_path/'masks')
    with pytest.raises(ValueError): store.mask('../../old')
    with pytest.raises(ValueError): store.propose({'kind':'point','point':[45,25],'radius':0.1},'test','x','x')


def test_withdrawn_cannot_split_and_union_enforces_limit(tmp_path):
    s=scene(tmp_path); store=MaskStore(s,tmp_path/'masks')
    a=store.propose({'kind':'tiles','tiles':['T00','T55']},'two','x','x')
    store.withdraw(a['candidate_id'],'withdrawn')
    with pytest.raises(ValueError,match='active'): store.split(a['candidate_id'],'split')
    for i in range(19): store.propose({'kind':'point','point':[40,20],'radius':1},'x','x','x')
    with pytest.raises(ValueError,match='limit'): store.union(['R02','R03'],'union')
