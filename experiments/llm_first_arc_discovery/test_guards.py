import pytest
from experiments.llm_first_arc_discovery.core import write_json,sha
from experiments.llm_first_arc_discovery.run import check_inference_freeze
from experiments.llm_first_arc_discovery.evaluate import sealed_runs


def test_changed_inference_manifest_and_post_seal_live_rejected(tmp_path):
    p=tmp_path/'inference_manifest.json'; write_json(p,{'cases':[]})
    protocol={'input_manifest_sha256':sha(p)}
    check_inference_freeze(tmp_path,protocol)
    write_json(p,{'cases':['changed']})
    with pytest.raises(ValueError): check_inference_freeze(tmp_path,protocol)
    write_json(p,{'cases':[]}); write_json(tmp_path/'predictions_sealed.json',{})
    with pytest.raises(ValueError): check_inference_freeze(tmp_path,protocol)


def test_evaluator_rejects_unsealed_run(tmp_path):
    write_json(tmp_path/'runs'/'C006_r1'/'result.json',{})
    seal={'files':{'runs/C006_r1/result.json':sha(tmp_path/'runs/C006_r1/result.json')}}
    assert sealed_runs(tmp_path,seal)=={'C006_r1'}
    write_json(tmp_path/'runs'/'C048_r1'/'result.json',{})
    with pytest.raises(ValueError): sealed_runs(tmp_path,seal)
