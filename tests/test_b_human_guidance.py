import numpy as np
import pytest


def test_exact_native_pixels_and_partial_edit_preserve_others():
    from experiments.hybrid_line_b.human_guidance import apply_masks
    base={'S1':np.zeros((300,300),bool),'S2':np.zeros((300,300),bool)}
    base['S1'][7,9]=True;base['S2'][14,16]=True
    result=apply_masks(base,{'scope':'partial','masks':{'S1':[8*300+10]}},np.ones((300,300),bool))
    assert result['S1'][8,10] and not result['S1'][7,9]
    assert np.array_equal(result['S2'],base['S2'])
    assert base['S1'][7,9]


def test_overlap_and_invalid_pixels_are_rejected_without_clipping():
    from experiments.hybrid_line_b.human_guidance import apply_masks
    base={'S1':np.zeros((300,300),bool),'S2':np.zeros((300,300),bool)}
    base['S2'][14,16]=True
    with pytest.raises(ValueError,match='overlap'):
        apply_masks(base,{'scope':'partial','masks':{'S1':[14*300+16]}},np.ones((300,300),bool))
    valid=np.ones((300,300),bool);valid[8,10]=False
    with pytest.raises(ValueError,match='invalid'):
        apply_masks(base,{'scope':'partial','masks':{'S1':[8*300+10]}},valid)


def test_membership_and_partition_are_distinct_and_unknown_is_rejected():
    from experiments.hybrid_line_b.human_guidance import validate_groups
    assert validate_groups([['S1','S2'],['S3']],{'S1','S2','S3'})==[['S1','S2'],['S3']]
    with pytest.raises(ValueError):validate_groups([['S1'],['S1']],{'S1'})
    with pytest.raises(ValueError):validate_groups([['S9']],{'S1'})


def test_pure_manual_node_never_instantiates_model(tmp_path):
    from experiments.hybrid_line_b.joint_arc.run import orchestrate
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from astropy.io import fits
    arrays={'data':np.ones((300,300)),'rms':np.ones((300,300))}
    m=np.zeros((300,300),bool);m[150,155]=True
    state=Workspace(tmp_path/'run',arrays,{'S1':m},[150,150],fits.Header())
    class Tools:
        review_enabled=False;phase_plan=[('visual',1),('stitch',1),('system',1)];final_phase_index=0
        selections={'stitch':[],'system':[]};selection_versions={}
        def human_node(self,node):
            state.nodes[node]={'version':0,'status':'completed','uncertainties':[],'decision':{'actor':'human'}}
            return {'node':node,'status':'completed','calls':0,'errors':0,'actor':'human'}
    def forbidden(node):raise AssertionError('manual path must not call LLM')
    result=orchestrate(state,Tools(),forbidden,tmp_path/'run/nodes',grade_enabled=False)
    assert result['workflow_completed']
    assert all(r[0]['calls']==0 for r in result['nodes'].values())


def test_explicit_masks_build_bundle_even_when_detector_has_no_parts(tmp_path):
    from types import SimpleNamespace
    from experiments.hybrid_line_b.portable import observation_bundle
    data=np.ones((300,300));labels=np.zeros((300,300),int);m=np.zeros((300,300),bool);m[125,155]=True
    np.savez(tmp_path/'vision_artifacts.npz',data=data,rms=data,model=data*.5,residual=data*.5,
             structure_signal_labels=labels,structure_pixel_mask=labels>0,structure_pixel_domain=labels>0,structure_pixel_probability=data*.4)
    obs=SimpleNamespace(object_id='human',nucleus_xy=[150,150],supplementary_diagnostics={'structure_expression':{'parts':[]}})
    bundle=observation_bundle(obs,tmp_path,tmp_path/'bundle',manual_masks={'S1':m},manual_psf=2.)
    from expert_agent.autonomous_visual.evidence import load_context
    context=load_context(bundle)
    assert context['masks']['S1'][125,155] and context['masks']['S1'].sum()==1


def test_inherited_node_preserves_incomplete_status_and_uncertainties():
    from types import SimpleNamespace
    from experiments.hybrid_line_b.human_rerun import GuidedTools
    tools=object.__new__(GuidedTools)
    tools.guidance={'modes':{'structures':'inherit'}}
    tools.parent={'state':{'nodes':{'visual':{'status':'incomplete','uncertainties':['weak feature is unresolved'],'decision':{'outcome':'incomplete','reason_codes':['budget_exhausted']}}}}}
    tools.s=SimpleNamespace(version=1,nodes={},events=[],save=lambda:None)
    result=tools.human_node('visual')
    assert result['status']=='incomplete'
    assert tools.s.nodes['visual']['uncertainties']==['weak feature is unresolved']
    assert tools.s.nodes['visual']['decision']['reason_codes']==['budget_exhausted']


def test_manual_partition_can_feed_automatic_system_packet(tmp_path):
    from astropy.io import fits
    from types import SimpleNamespace
    from experiments.hybrid_line_b.pipeline.state import Workspace
    from experiments.hybrid_line_b.human_rerun import GuidedTools
    from experiments.hybrid_line_b.portable import observation_bundle
    data=np.ones((300,300));labels=np.zeros((300,300),int)
    labels[130:134,145:149]=1;labels[165:169,145:149]=2;labels[148:152,172:176]=3
    np.savez(tmp_path/'vision_artifacts.npz',data=data,rms=data,model=data*.5,residual=data*.5,
             structure_signal_labels=labels,structure_pixel_mask=labels>0,structure_pixel_domain=labels>0,structure_pixel_probability=data*.4)
    obs=SimpleNamespace(object_id='human',nucleus_xy=[150,150],supplementary_diagnostics={'structure_expression':{'parts':[{'id':'S'+str(i),'label':i,'psf_fwhm_px':2.} for i in (1,2,3)]}})
    bundle=observation_bundle(obs,tmp_path,tmp_path/'bundle')
    state=Workspace(tmp_path/'run',{'data':data,'rms':data,'model':data*.5,'residual':data*.5},{'S'+str(i):labels==i for i in (1,2,3)},[150,150],fits.Header())
    lane=__import__('pathlib').Path(__file__).resolve().parents[1]
    tools=GuidedTools(state,bundle,lane,guidance={'modes':{'structures':'manual','stitch':'manual','system':'auto'},'stitch':[['S1','S2'],['S3']]},parent={})
    tools.human_node('stitch')
    packet=tools.packet('system')
    assert tools.allowed_images
    assert all(set(r['images'])<=tools.allowed_images for r in packet['text']['systems'])
    assert all(set(r['image_partition'])<=tools.allowed_images for r in packet['text'].get('global_system_candidates',[]))
