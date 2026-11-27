import numpy as np
import pytest


def masks():
    out={}
    for i,x in enumerate((10,15,20,25),1):
        m=np.zeros((40,40),bool);m[17:21,x:x+3]=True;out['S'+str(i)]=m
    return out


def test_four_structures_have_distinct_ids_colors_and_exact_native_support():
    from experiments.hybrid_line_b.mask_views import render_views
    image=np.ones((40,40));result=render_views(image,masks(),list(masks()),[19.,19.])
    assert len(result['structures'])==4
    assert len({tuple(s['color']) for s in result['structures']})==4
    assert [s['pixels'] for s in result['structures']]==[12]*4
    assert result['structures'][0]['bounds']==[10,17,13,21]
    assert result['coordinate']=='array[y,x], native lower-left; display y reversed'


def test_single_structure_bitmap_is_exact_nearest_scaled_support():
    from experiments.hybrid_line_b.mask_views import support_bitmap
    m=masks()['S1'];im=support_bitmap(m,(0,0,40,40),3)
    visible=np.asarray(im)[:,:,0]>0
    assert visible.sum()==int(m.sum())*9
    assert visible[(39-20)*3,10*3]
    assert not visible[17*3,10*3]


def test_common_roi_and_stretch_do_not_change_with_selected_structure():
    from experiments.hybrid_line_b.mask_views import render_views
    flux=np.arange(1600,dtype=float).reshape(40,40)
    result=render_views(flux,masks(),list(masks()),[19,19])
    bounds=result['local_bounds']
    assert bounds[0]<=10 and bounds[2]>=28
    for s in result['structures']:
        assert s['views']['local']['bounds']==bounds
        assert s['views']['full']['bounds']==[0,0,40,40]
    assert result['stretch']['scope']=='same full-image valid pixels for all panels'


def test_invalid_mask_or_overlap_is_not_silently_repaired():
    from experiments.hybrid_line_b.mask_views import render_views
    with pytest.raises(ValueError):render_views(np.ones((40,40)),{'S1':np.ones((30,30))},['S1'],[19,19])
    m=masks()
    m['S2']=m['S1'].copy()
    with pytest.raises(ValueError,match='overlap'):render_views(np.ones((40,40)),m,list(m),[19,19])
