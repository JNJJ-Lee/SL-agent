def test_new_observation_builds_bundle_without_inventory(tmp_path):
    import numpy as np
    from experiments.hybrid_line_b.portable import observation_bundle
    from expert_agent.autonomous_visual.evidence import load_context
    from types import SimpleNamespace
    data=np.ones((300,300));labels=np.zeros((300,300),int);labels[140:145,145:149]=1
    np.savez(tmp_path/'vision_artifacts.npz',data=data,rms=data,model=data*.5,residual=data*.5,psf=np.ones((3,3)),structure_signal_labels=labels,structure_pixel_mask=labels>0,structure_pixel_domain=np.ones_like(labels,bool),structure_pixel_probability=data*.4)
    obs=SimpleNamespace(object_id='new_user_sample',nucleus_xy=[150,150],supplementary_diagnostics={'structure_expression':{'parts':[{'id':'A1','label':1,'psf_fwhm_px':3.}]}})
    bundle=observation_bundle(obs,tmp_path,tmp_path/'bundle')
    ctx=load_context(bundle)
    assert ctx['masks']['A1'].sum()==20 and ctx['arrays']['data'].shape==(300,300)
    assert bundle['decomposition_policy']=='disabled_before_lookup_or_inference'
