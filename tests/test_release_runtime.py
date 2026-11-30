"""Portable transport/UI checks; do not invoke a real external model."""
from pathlib import Path
import json,os
import pytest


def test_credentials_and_runtime_do_not_require_original_checkout(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.portable_runtime import credentials_root,validate_release_sources
    assert credentials_root(tmp_path)==tmp_path/'.lensagent_llm'
    (tmp_path/'src').mkdir()
    source=tmp_path/'src/x.py';source.write_text('x=1\n')
    import hashlib
    (tmp_path/'RELEASE_SOURCE.json').write_text(json.dumps(dict(files={'src/x.py':hashlib.sha256(source.read_bytes()).hexdigest()})))
    assert validate_release_sources(tmp_path)
    source.write_text('x=2\n')
    with pytest.raises(ValueError,match='changed'):validate_release_sources(tmp_path)


def test_portable_client_accepts_own_environment_key_without_network(tmp_path,monkeypatch):
    from experiments.hybrid_line_b.environment import LaneClient,open_batch
    from expert_agent.visual_workflow.client import VisionClient
    monkeypatch.setenv('DEEPSEEK_API_KEY','dummy-test-key-not-sent')
    monkeypatch.setattr(VisionClient,'complete',lambda *a,**k:('offline',{}))
    client=open_batch(tmp_path,'portable-test',dict(input='synthetic'))
    assert isinstance(client,LaneClient)
    assert client.complete([])==('offline',{})
    assert not (tmp_path/'ISOLATION.json').exists()


def test_import_and_human_rerun_no_longer_read_isolation_json():
    root=Path(__file__).resolve().parents[1]
    for name in ('manual_batch.py','human_rerun.py'):
        text=(root/'experiments/hybrid_line_b'/name).read_text(encoding='utf-8')
        assert 'ISOLATION.json' not in text
        assert 'credentials_root' in text


def test_review_off_accepted_foreground_and_boundary_assets():
    from expert_agent.core.current_visual import current_vision_config
    from experiments.hybrid_line_b.science_tools import ScienceTools
    config=current_vision_config(experimental_foreground_pool=True)
    assert config.enable_foreground_candidate_pool
    assert Path(config.foreground_support_model_path).name=='foreground_display.json'
    assert Path(config.structure_pixel_model_path).name=='structure_pixel_selection.json'
    policy=json.loads(Path(config.structure_boundary_policy_path).read_text())
    assert '0.5' in json.dumps(policy)
    assert ScienceTools.review_enabled is False


def test_private_expert_catalogue_is_optional(tmp_path):
    from experiments.hybrid_line_b.expert_references import attach
    root=tmp_path/'outputs/job';root.mkdir(parents=True)
    (root/'predictions_sealed.json').write_text('{}')
    assert attach(tmp_path,root)=={}
    assert json.loads((root/'reference_grades.json').read_text())=={}


def test_scientific_source_record_requires_only_shipped_files():
    from experiments.hybrid_line_b.live_batch import scientific_sources
    root=Path(__file__).resolve().parents[1]
    files=scientific_sources(root)
    assert files and all(not p.startswith('outputs/') for p in files)


def test_model_assets_and_human_templates_packaged():
    root=Path(__file__).resolve().parents[1]
    for name in ('human.html','human.js','human.css','manual.html'):
        assert (root/'experiments/hybrid_line_b/dashboard_ui'/name).is_file()
    assert (root/'run_b_ui.py').is_file()
    assert not (root/'outputs/hybrid_line_b/local_grade_rules_20261130').exists()
    assert not (root/'outputs/hybrid_line_b/final_error_effort_20261130').exists()
