"""Portable B environment: own-user key and local shared budget ledgers."""
import json,re
from pathlib import Path
from expert_agent.core.llm_client import atomic_json,has_key
from expert_agent.visual_workflow.client import VisionClient,VisionConfig
from .portable_runtime import credentials_root

class LaneClient(VisionClient):
    """Compatibility name; accepts this user's environment or local key."""

def open_batch(lane,batch_id,binding,*,max_calls=8):
    if not isinstance(batch_id,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}',batch_id):
        raise ValueError('Invalid batch identity')
    lane=Path(lane).resolve();directory=lane/'.lensagent_llm'/'batches'/batch_id
    directory.mkdir(parents=True,exist_ok=True)
    config=VisionConfig(enabled=True,budget_rmb=20,max_calls=max_calls,max_output_tokens=6144,
                        timeout=120,experiment_id='B-'+batch_id)
    record=dict(binding=binding,config=vars(config),credentials='user_environment_or_local_config',decomposition_network=False)
    path=directory/'batch.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=record:raise ValueError('Batch binding changed; do not reset budget')
    else:
        with path.open('x',encoding='utf-8') as stream:json.dump(record,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return LaneClient(config,directory,credentials_root=credentials_root(lane))

def validate_bundle(bundle):
    allowed={'VIS','RMS','old_structure','foreground','residual','multiband_rgb'}
    for entry in bundle['images']:
        kind=entry['image_type']
        if kind not in allowed and not re.fullmatch(r'atoms_(overlay|standalone|zoom)_\d+',kind):raise ValueError('Forbidden B image: '+kind)
    return True

def check(lane):
    lane=Path(lane).resolve();root=credentials_root(lane)
    result=dict(lane='B',workspace=str(lane),credentials_source='user environment or local config',
        credentials_readable=has_key(root),credentials_copied=False,budget_rmb_per_batch=20,
        ledger_root=str(lane/'.lensagent_llm'/'batches'),default_paid=False,decomposition_network=False,api_calls=0)
    target=lane/'outputs/hybrid_line_b/environment_check.json';target.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(target,result);return result

if __name__=='__main__':print(json.dumps(check(Path(__file__).resolve().parents[2]),ensure_ascii=False))
