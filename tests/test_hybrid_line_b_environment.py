import json
from pathlib import Path
import pytest

from experiments.hybrid_line_b import environment as env
from expert_agent.core.llm_client import BudgetLedger, LLMServiceError


def setup_lane(tmp_path):
    source = tmp_path / 'source'
    lane = tmp_path / 'lane'
    source.mkdir(); lane.mkdir()
    (lane / 'ISOLATION.json').write_text(json.dumps({'lane':'B','source_root':str(source)}))
    return lane, source


def test_batch_reuses_one_budget_and_refuses_changed_identity(tmp_path):
    lane, source = setup_lane(tmp_path)
    a = env.open_batch(lane, 'pilot01', {'inputs':'abc'}, max_calls=4)
    BudgetLedger(a.config, a.root).reserve(19.5)
    b = env.open_batch(lane, 'pilot01', {'inputs':'abc'}, max_calls=4)
    with pytest.raises(LLMServiceError, match='budget_exhausted'):
        BudgetLedger(b.config, b.root).reserve(1)
    assert b.credentials_root == source / '.lensagent_llm'
    assert b.config.budget_rmb == 20
    with pytest.raises(ValueError, match='binding'):
        env.open_batch(lane, 'pilot01', {'inputs':'changed'}, max_calls=4)


@pytest.mark.parametrize('name', ['../escape','a/b','', 'a\\b'])
def test_batch_cannot_escape_lane(tmp_path, name):
    lane, _ = setup_lane(tmp_path)
    with pytest.raises(ValueError): env.open_batch(lane, name, {})


def test_original_credentials_only_no_environment_override(tmp_path, monkeypatch):
    lane, _ = setup_lane(tmp_path)
    c = env.open_batch(lane, 'pilot', {})
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-not-a-real-key')
    with pytest.raises(ValueError, match='environment'):
        c.complete([{'role':'user','content':'hello'}])
    assert not (c.root / 'budget.sqlite3').exists()


@pytest.mark.parametrize('kind', ['M1_Lens','M1_Source','unknown'])
def test_model_images_forbidden_even_if_unavailable(kind):
    with pytest.raises(ValueError, match='image'):
        env.validate_bundle({'images':[{'image_type':kind,'status':'unavailable'}]})


def test_decomposition_disabled_before_prediction_lookup(tmp_path, monkeypatch):
    import numpy as np
    from expert_agent.visual_workflow import evidence
    inventory=tmp_path/'outputs/grouping_annotation_20261101/cohort_v1/inventory.json'
    inventory.parent.mkdir(parents=True)
    cache=tmp_path/'raw.npz'
    np.savez(cache,data=np.ones((300,300)),rms=np.ones((300,300)))
    inventory.write_text(json.dumps({'records':[{'case_id':'one','arrays_path':str(cache),'arrays_sha256':evidence._hash(cache)}]}))
    def forbidden(*a,**k): raise AssertionError('decomposition lookup called')
    monkeypatch.setattr(evidence, '_prediction', forbidden)
    bundle=evidence.prepare_evidence(tmp_path,'one',tmp_path/'views',include_decomposition=False)
    env.validate_bundle(bundle)
    assert not any(x['image_type'].startswith('M1') for x in bundle['images'])
