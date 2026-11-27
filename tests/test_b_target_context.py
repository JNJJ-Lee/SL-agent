import numpy as np
def test_unequal_radius_opposite_images_not_rejected_by_circle():
    from experiments.hybrid_line_b.target_context import describe
    m={}
    for name,x,y in [('S1',40,30),('S2',10,30),('S3',30,30)]:
        a=np.zeros((64,64),bool);a[y,x]=True;m[name]=a
    out=describe(m,[30,30],3.)
    assert any(q['members']==['S1','S2'] and q['family']=='opposite_pair' for q in out['configuration_hints'])
    assert out['structures']['S3']['overlap_psf_core_fraction']==1
    assert out['auto_excluded']==[]
def test_invalid_center_abstains():
    from experiments.hybrid_line_b.target_context import describe
    assert describe({},[float('nan'),0],3.)['status']=='invalid_center'
