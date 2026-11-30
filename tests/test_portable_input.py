def test_fresh_input_uses_accepted_automatic_foreground(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from pathlib import Path
    from experiments.hybrid_line_b.portable import prepare_input
    from expert_agent.vision.pipeline import VisionPipeline

    class ConfigurationChecked(Exception):
        pass

    def check_pipeline(self, path, output_dir):
        config = self.config
        assert config.enable_foreground_candidate_pool
        assert Path(config.foreground_support_model_path).name == 'foreground_display.json'
        preference = Path(config.foreground_preference_model_path)
        assert hashlib.sha256(preference.read_bytes()).hexdigest() == 'bcd10fd8d053e5a2decef835341ccd1e065ae612628be8330f8284e7738b35df'
        assert config.target_center_xy is None
        assert not config.enable_primary_state_repair
        assert config.structure_boundary_policy_path is not None
        raise ConfigurationChecked

    monkeypatch.setattr(VisionPipeline, 'run', check_pipeline)
    with pytest.raises(ConfigurationChecked):
        prepare_input(tmp_path/'user.fits', tmp_path/'fresh')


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


def test_new_observation_without_psf_uses_neutral_kernel(tmp_path):
    import numpy as np
    from experiments.hybrid_line_b.portable import observation_bundle
    from types import SimpleNamespace
    data=np.ones((300,300));labels=np.zeros((300,300),int);labels[140:145,145:149]=1
    np.savez(tmp_path/'vision_artifacts.npz',data=data,rms=data,model=data*.5,residual=data*.5,
             structure_signal_labels=labels,structure_pixel_mask=labels>0,
             structure_pixel_domain=np.ones_like(labels,bool),structure_pixel_probability=data*.4)
    obs=SimpleNamespace(object_id='without_psf',nucleus_xy=[150,150],
        supplementary_diagnostics={'structure_expression':{'parts':[{'id':'A1','label':1,'psf_fwhm_px':3.}]}})
    bundle=observation_bundle(obs,tmp_path,tmp_path/'bundle')
    with np.load(bundle['private_context']['path'],allow_pickle=False) as context:
        assert context['psf'].shape==(1,1)
