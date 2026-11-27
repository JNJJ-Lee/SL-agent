import numpy as np


def synthetic_ring():
    y,x=np.indices((96,96));r=np.hypot(x-48,y-48);a=np.arctan2(y-48,x-48)
    masks={f'S{i+1}':(abs(r-22)<.8)&(abs(np.angle(np.exp(1j*(a-t))))<.23)
           for i,t in enumerate([0,1.5,3.1,4.7])}
    masks['core']=r<9  # Larger than all arcs; must not set the preferred radius.
    masks['neighbor']=(x-77)**2+(y-75)**2<5
    return masks


def test_ring_consensus_not_dominated_by_large_foreground_or_neighbor():
    from experiments.hybrid_line_b.global_consensus import discover
    masks=synthetic_ring();before={k:v.copy() for k,v in masks.items()}
    out=discover(masks,[48,48],2.)
    ring=next(q for q in out['candidates'] if q['family']=='arc_band' and set(q['members'])=={'S1','S2','S3','S4'})
    assert 'core' in ring['outside_members'] and ring['angular_coverage_deg']>240
    assert ring['stability']['center_tests']>=5
    assert out['auto_excluded']==[] and not out['physical_confirmation']
    assert all(np.array_equal(masks[k],v) for k,v in before.items())


def test_quad_channel_accepts_unequal_radii_without_merging_images():
    from experiments.hybrid_line_b.global_consensus import discover
    masks={}
    for sid,(x,y) in zip(['a','b','c','d'],[(56,48),(48,65),(32,48),(48,39)]):
        m=np.zeros((96,96),bool);m[y,x]=True;masks[sid]=m
    out=discover(masks,[48,48],2.)
    assert any(c['family']=='distributed_quad' and len(c['members'])==4 for c in out['candidates'])
    assert out['merge_groups']==[]


def test_opposite_arc_members_do_not_justify_a_single_image():
    from experiments.hybrid_line_b.global_consensus import stitch_scope
    out=stitch_scope(synthetic_ring(),[48,48],2.,['S1','S3'])
    assert out['requires_local_continuation'] and not out['automatic_rejection']


def test_arbitrary_llm_members_get_same_measurements_not_automatic_acceptance():
    from experiments.hybrid_line_b.global_consensus import assess,compare
    masks=synthetic_ring()
    full=assess(masks,[48,48],2.,['S1','S2','S3','S4'],'arc_band')
    mixed=assess(masks,[48,48],2.,['S1','S2','S3','S4','core'],'arc_band')
    assert mixed['memberships']['core']['distance_psf']>3
    result=compare(full,mixed)
    assert result['added']==['core'] and result['not_a_probability']
    import pytest
    with pytest.raises(ValueError):assess(masks,[48,48],2.,['missing'],'arc_band')


def test_invalid_and_sparse_input_abstains():
    from experiments.hybrid_line_b.global_consensus import discover
    import pytest
    with pytest.raises(ValueError):discover(synthetic_ring(),[float('nan'),48],2.)
    assert discover({'one':synthetic_ring()['S1']},[48,48],2.)['candidates']==[]


def test_over_capacity_ring_does_not_crash_automatic_h_registration():
    from experiments.hybrid_line_b.global_consensus import discover
    masks={}
    for i,t in enumerate(np.linspace(0,2*np.pi,17,endpoint=False)):
        m=np.zeros((96,96),bool);m[round(48+22*np.sin(t)),round(48+22*np.cos(t))]=True;masks[str(i)]=m
    result=discover(masks,[48,48],2.)
    assert all(len(c['members'])<=16 for c in result['candidates'])
    assert result['search']['over_capacity_groups']>0


def test_comparison_review_retains_selection_and_marks_missing_or_weak_rejection():
    from experiments.hybrid_line_b.global_tools import review_closeout
    candidates=[dict(system_id='H4',members=['a','b','c','d'])]
    out=review_closeout(candidates,['H2'],[],{'H2':['a','d']})
    assert out['status']=='comparison_pending' and out['selected_ids']==['H2']
    review=[dict(system_id='H4',disposition='rejected',basis='uncertain_only',reason='compact and weak',evidence=[])]
    out=review_closeout(candidates,['H2'],review,{'H2':['a','d']})
    assert out['status']=='uncertainty_used_as_rejection' and out['selected_ids']==['H2']
    review[0].update(disposition='deferred')
    assert review_closeout(candidates,['H2'],review,{'H2':['a','d']})['status']=='explicitly_compared'


def test_multiple_subsets_never_count_as_one_complete_system():
    from experiments.hybrid_line_b.global_tools import review_closeout
    out=review_closeout([dict(system_id='H4',members=list('abcd'))],['H1','H2'],[],{'H1':list('ab'),'H2':list('cd')})
    assert out['omitted_members']['H4']=={'H1':['c','d'],'H2':['a','b']}


def tool_workspace(tmp_path):
    from astropy.io import fits
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.attachment_active.tools import ActiveTools
    masks={}
    for k,(x,y) in zip('abcd',[(170,150),(150,170),(130,150),(150,130)]):
        m=np.zeros((300,300),bool);m[y:y+2,x:x+2]=True;masks[k]=m
    arrays=dict(data=np.ones((300,300)),residual=np.ones((300,300)),model=np.zeros((300,300)),rms=np.ones((300,300)))
    s=Workspace(tmp_path/'run',arrays,masks,[150,150],fits.Header());s.consume_view(0)
    s.relations=dict(images={k:[v] for k,v in zip(['Ia','Ib','Ic','Id'],'abcd')},systems={'H4':['Ia','Ib','Ic','Id'],'H2':['Ia','Id']})
    t=ActiveTools(s,None,tmp_path);t.global_version=0;t.global_rows=[dict(system_id='H4',family='distributed_quad',members=list('abcd'))];t.global_comparisons={}
    return s,t


def test_real_active_closeout_keeps_valid_system_and_pending_comparison(tmp_path):
    s,t=tool_workspace(tmp_path)
    args=dict(outcome='selected',ids=['H2'],reason_codes=['investigation_complete'],reason='two useful images',
              uncertainties=['four-image explanation pending'],upstream_policy='exploratory',hypothesis_reviews=[])
    out=t.execute('system','end_node',args)
    assert out['decision']['ids']==['H2']
    assert out['decision']['global_comparison']['status']=='comparison_pending'


def test_compare_receipt_must_be_consumed_before_rejection(tmp_path):
    s,t=tool_workspace(tmp_path)
    result=t.execute('system','compare_systems',dict(systems=['H4','H2'],reason='full versus subset'))
    args=dict(outcome='selected',ids=['H2'],reason_codes=['investigation_complete'],reason='working alternative',
              uncertainties=[],upstream_policy='exploratory',hypothesis_reviews=[dict(system_id='H4',disposition='rejected',basis='observation_conflict',reason='inspect the changed members',evidence=[result['evidence']])])
    out=t.execute('system','end_node',args)
    assert out['decision']['global_comparison']['status']=='comparison_pending'
    s.receipts[result['evidence']].update(consumed=True,consumed_by=['system'])
    out=t.execute('system','end_node',args)
    assert out['decision']['global_comparison']['status']=='explicitly_compared'
    s.version=1;s.consume_view(1);t.global_version=1
    out=t.execute('system','end_node',args)
    assert out['decision']['global_comparison']['status']=='comparison_pending'


def test_star_comparison_does_not_invent_non_anchor_pair(tmp_path):
    s,t=tool_workspace(tmp_path);s.relations['systems']['H0']=['Ia','Ib','Id']
    result=t.execute('system','compare_systems',dict(systems=['H0','H4','H2'],reason='anchor comparisons'))
    s.receipts[result['evidence']].update(consumed=True,consumed_by=['system'])
    args=dict(outcome='selected',ids=['H2'],reason_codes=['investigation_complete'],reason='retain subset',
              uncertainties=[],upstream_policy='exploratory',hypothesis_reviews=[dict(system_id='H4',disposition='rejected',basis='other_configuration',reason='not compared directly yet',evidence=[result['evidence']])])
    out=t.execute('system','end_node',args)
    assert out['decision']['global_comparison']['missing_pairwise_comparison']==['H4']


def test_malformed_review_does_not_erase_valid_selection(tmp_path):
    s,t=tool_workspace(tmp_path)
    args=dict(outcome='selected',ids=['H2'],reason_codes=['investigation_complete'],reason='keep useful alternative',
              uncertainties=[],upstream_policy='exploratory',hypothesis_reviews=[None])
    result=t.execute('system','end_node',args)
    assert result['decision']['ids']==['H2']
    assert result['decision']['global_comparison']['status']=='comparison_pending'
