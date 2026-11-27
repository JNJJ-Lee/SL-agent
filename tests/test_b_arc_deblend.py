import numpy as np
import pytest


def scene(kind='off'):
    yy,xx=np.indices((100,100));r=np.hypot(xx-50,yy-50);a=np.arctan2(yy-50,xx-50)
    arc=(abs(r-25)<1.8)&(a>.15)&(a<2.7)
    point=(66.,78.) if kind=='off' else (62.,72.)
    peak=(xx-point[0])**2+(yy-point[1])**2<2.8**2
    mask=arc|peak
    flux=arc.astype(float)*4+25*np.exp(-((xx-point[0])**2+(yy-point[1])**2)/2)
    return dict(data=flux,rms=np.ones_like(flux),residual=flux,model=np.zeros_like(flux)),mask,point,arc


def test_leave_out_geometry_does_not_use_bright_peak():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    arrays,mask,p,arc=scene();a=analyse(mask,p,arrays,2.4)
    arrays2={**arrays,'data':arrays['data']*100,'residual':arrays['residual']*100}
    b=analyse(mask,p,arrays2,2.4)
    assert a['geometry']['circle']['center']==pytest.approx(b['geometry']['circle']['center'])
    assert a['geometry']['excluded_pixels']>0
    assert a['geometry']['peak_distance_psf']>1
    assert a['geometry']['circle']['radius']==pytest.approx(25,abs=1)


def test_on_arc_knot_is_not_a_geometric_outlier():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    arrays,mask,p,_=scene('on');result=analyse(mask,p,arrays,2.4)
    assert result['geometry']['peak_distance_psf']<.6
    assert result['geometry']['physical_identity_confirmed'] is False


def test_candidate_partitions_conserve_native_support():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    arrays,mask,p,_=scene();r=analyse(mask,p,arrays,2.4)
    assert r['proposals']
    for candidate in r['proposals']:
        kept,removed=candidate['kept'],candidate['separated']
        assert np.array_equal(kept|removed,mask)
        assert not (kept&removed).any() and kept.any() and removed.any()


def test_unobserved_opposite_side_is_circle_extrapolation():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    yy,xx=np.indices((100,100));angle=np.arctan2(yy-50,xx-50)
    arc=(abs(np.hypot(xx-50,yy-50)-25)<1.8)&(angle>.1)&(angle<3.)
    point=np.array([47.8071467483,19.0776554153])
    mask=arc|((xx-point[0])**2+(yy-point[1])**2<2.5**2)
    arrays=dict(data=mask.astype(float),residual=mask.astype(float),rms=np.ones(mask.shape))
    result=analyse(mask,point,arrays,2.4)
    assert result['geometry']['selected_track']=='circle'
    assert result['geometry']['point_outside_observed_track']
    assert not any(p['method'].startswith('leave_peak_out') for p in result['proposals'])


def test_too_small_and_unconstrained_geometry_remains_unknown():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    arrays,mask,p,_=scene();mask[:]=False;mask[77:80,65:68]=True
    r=analyse(mask,p,arrays,2.4)
    assert r['geometry']['status']=='unconstrained' and not r['proposals']


def test_invalid_hint_does_not_silently_clip():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    arrays,mask,_,_=scene()
    with pytest.raises(ValueError):analyse(mask,[-1,50],arrays,2.4)
    with pytest.raises(ValueError):analyse(mask,[float('nan'),50],arrays,2.4)


def test_curved_ellipse_is_not_forced_to_be_foreground_centered_circle():
    from experiments.hybrid_line_b.arc_deblend.geometry import analyse
    yy,xx=np.indices((100,100));angle=np.arctan2((yy-45)/16,(xx-50)/35)
    ellipse=(abs(np.sqrt(((xx-50)/35)**2+((yy-45)/16)**2)-1)<.07)&(angle>.3)&(angle<2.4)
    p=[50.,70.];peak=(xx-50)**2+(yy-70)**2<4
    mask=ellipse|peak;arrays=dict(data=mask.astype(float),residual=mask.astype(float),rms=np.ones(mask.shape))
    result=analyse(mask,p,arrays,2.4)
    assert 'selected_track' in result['geometry']
    assert result['geometry']['lens_center_used_for_fit'] is False


def make_tools(tmp_path):
    from astropy.io import fits
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.arc_deblend.tools import DeblendTools
    arrays,mask,p,arc=scene()
    # Workspace deliberately uses the real native300 contract.
    arrays={k:np.pad(v,((0,200),(0,200)),constant_values=1 if k=='rms' else 0) for k,v in arrays.items()}
    m=np.pad(mask,((0,200),(0,200)))
    state=Workspace(tmp_path/'workspace',arrays,{'S1':m},[50,50],fits.Header())
    return state,DeblendTools(state,None,tmp_path),p


def test_apply_requires_model_has_seen_specific_proposal(tmp_path):
    s,t,p=make_tools(tmp_path)
    result=t.execute('visual','investigate_peak',{'structure':'S1','point':list(p),'reason':'test competing compact region'})
    pid=result['proposals'][0]['id']
    with pytest.raises(ValueError,match='seen'):t.execute('visual','choose_partition',{'proposal':pid,'decision':'exclude','reason':'test'})
    assert s.version==0


def test_pending_partition_requires_explicit_keep_or_revision(tmp_path):
    s,t,p=make_tools(tmp_path)
    result=t.execute('visual','investigate_peak',{'structure':'S1','point':list(p),'reason':'test'})
    with pytest.raises(ValueError,match='Explicit disposition'):t.execute('visual','end_node',{'reason':'done','uncertainties':['unknown']})
    distances=result['geometry']['distance_definitions']
    assert distances['point_to_foreground_reference']['pixels']==pytest.approx(np.linalg.norm(np.array(p)-s.center))
    assert distances['point_to_foreground_reference']['PSF_units']!=pytest.approx(distances['point_to_selected_fitted_track']['PSF_units'])


def test_apply_keeps_separated_structure_and_invalidates_relations(tmp_path):
    s,t,p=make_tools(tmp_path);original=s.masks['S1'].copy()
    result=t.execute('visual','investigate_peak',{'structure':'S1','point':list(p),'reason':'test'})
    pid=result['proposals'][0]['id'];eid=result['evidence']
    s.receipts[eid]['consumed']=True;s.receipts[eid]['consumed_by']=['visual']
    t.presented_proposals.add(pid)
    t.execute('visual','choose_partition',{'proposal':pid,'decision':'exclude','reason':'off-track candidate; check next image'})
    assert s.version==1 and len(s.masks)==2 and len(s.active)==1
    assert np.array_equal(s.masks['S1']|s.masks['S2'],original)
    assert not s.relations['images']
    with pytest.raises(ValueError):s.finish('visual','done',[])
    with pytest.raises(ValueError,match='stale'):t.execute('visual','choose_partition',{'proposal':pid,'decision':'exclude','reason':'repeat'})


def test_retain_partition_does_not_remove_pixels(tmp_path):
    s,t,p=make_tools(tmp_path);original=s.masks['S1'].copy()
    result=t.execute('visual','investigate_peak',{'structure':'S1','point':list(p),'reason':'test'})
    pid=result['proposals'][0]['id'];t.presented_proposals.add(pid)
    s.receipts[result['evidence']]['consumed']=True;s.receipts[result['evidence']]['consumed_by']=['visual']
    t.execute('visual','choose_partition',{'proposal':pid,'decision':'separate_uncertain','reason':'not enough physical evidence'})
    assert len(s.active)==2 and np.array_equal(np.logical_or.reduce([s.masks[k] for k in s.active]),original)


@pytest.mark.parametrize('node,limit',[('visual',5),('review',4)])
def test_runner_consumes_actual_partition_figure_before_apply(tmp_path,node,limit):
    import json
    from experiments.hybrid_line_b.pipeline.runner import node_loop
    s,t,p=make_tools(tmp_path)
    class Client:
        calls=0
        def complete(self,messages,tools,**kwargs):
            self.calls+=1
            if self.calls==1:name,args='investigate_peak',{'structure':'S1','point':list(p),'reason':'test'}
            elif self.calls==2:name,args='choose_partition',{'proposal':'Q1','decision':'keep','reason':'consider competing hypotheses'}
            elif self.calls==3:name,args='choose_partition',{'proposal':'Q1','decision':'exclude','reason':'off-arc component; verify new view'}
            else:name,args='end_node',{'reason':'updated view checked','uncertainties':['no physical identity confirmed']}
            return {'role':'assistant','tool_calls':[{'id':str(self.calls),'type':'function','function':{'name':name,'arguments':json.dumps(args)}}],'content':None},{}
    # Review can apply on its penultimate call, then inspect the changed view before closing.
    result=node_loop(s,t,Client(),node,tmp_path/'run',limit)
    assert result['status']=='completed' and s.version==1
    assert 'Q1' in t.presented_proposals


def test_reference_evaluation_is_blocked_until_whole_cohort_finishes(tmp_path,monkeypatch):
    import json
    from experiments.hybrid_line_b.arc_deblend import report
    root=tmp_path/'outputs/hybrid_line_b/arc_deblend_20261126';root.mkdir(parents=True)
    (root/'inputs_manifest.json').write_text(json.dumps({'cases':[{'case':'C104'}],'source_files':{}}))
    monkeypatch.setattr(report,'evaluate',lambda *a:pytest.fail('reference read before completion'))
    with pytest.raises(ValueError,match='Finish cohort'):report.report(tmp_path)
    assert not (root/'predictions_sealed.json').exists()


def test_protocol_binds_budget_scientific_code_and_downstream_models():
    from pathlib import Path
    from experiments.hybrid_line_b.arc_deblend.run import sources
    bound={p.replace('\\','/') for p in sources(Path(__file__).resolve().parents[1])}
    assert 'src/expert_agent/core/llm_client.py' in bound
    assert 'experiments/llm_first_arc_discovery/core.py' in bound
    assert 'src/expert_agent/autonomous_visual/algorithms.py' in bound
    assert 'outputs/grouping_learning_20261102/run01/models.json' in bound
    assert 'outputs/system_proposal_learning_20261102/run01/runtime_numeric_binding.json' in bound
