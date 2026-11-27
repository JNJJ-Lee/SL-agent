"""B-lane experiment environment and fail-closed input policy."""
import json
import os
from pathlib import Path
import re

from expert_agent.core.llm_client import atomic_json, has_key
from expert_agent.visual_workflow.client import VisionClient, VisionConfig


class LaneClient(VisionClient):
    def complete(self, messages, tools=None, tool_choice='auto'):
        if os.environ.get('DEEPSEEK_API_KEY', '').strip():
            raise ValueError('B lane forbids environment credential override')
        return super().complete(messages, tools=tools, tool_choice=tool_choice)


def open_batch(lane, batch_id, binding, *, max_calls=8):
    if not isinstance(batch_id, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', batch_id):
        raise ValueError('Invalid batch identity')
    lane = Path(lane).resolve()
    isolation = json.loads((lane / 'ISOLATION.json').read_text(encoding='utf8'))
    if isolation['lane'] != 'B':
        raise ValueError('B lane required')
    directory = lane / '.lensagent_llm' / 'batches' / batch_id
    directory.mkdir(parents=True, exist_ok=True)
    config = VisionConfig(enabled=True, budget_rmb=20, max_calls=max_calls,
                          max_output_tokens=6144, timeout=120,
                          experiment_id='B-' + batch_id)
    record = dict(binding=binding, config=vars(config),
                  credentials='original_project_readonly', decomposition_network=False)
    path = directory / 'batch.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != record:
            raise ValueError('Batch binding changed; do not reset or reuse budget')
    else:
        # Exclusive creation prevents accidental replacement of a batch protocol.
        with path.open('x', encoding='utf8') as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return LaneClient(config, directory,
                      credentials_root=Path(isolation['source_root']) / '.lensagent_llm')


def validate_bundle(bundle):
    allowed = {'VIS', 'RMS', 'old_structure', 'foreground', 'residual'}
    for entry in bundle['images']:
        kind = entry['image_type']
        if kind not in allowed and not re.fullmatch(r'atoms_(overlay|standalone|zoom)_\d+', kind):
            raise ValueError('Forbidden or unknown B-lane image: ' + kind)
    return True


def check(lane):
    """Read only the credential availability; never return the key or settings."""
    lane = Path(lane).resolve()
    isolation = json.loads((lane / 'ISOLATION.json').read_text(encoding='utf8'))
    if os.environ.get('DEEPSEEK_API_KEY', '').strip():
        raise ValueError('B lane forbids environment credential override')
    root = Path(isolation['source_root']) / '.lensagent_llm'
    result = dict(lane='B', workspace=str(lane), credentials_source=str(root),
                  credentials_readable=has_key(root), credentials_copied=False,
                  budget_rmb_per_batch=20, ledger_root=str(lane / '.lensagent_llm' / 'batches'),
                  default_network=False, default_paid=False, decomposition_network=False,
                  api_calls=0)
    atomic_json(lane / 'outputs/hybrid_line_b/environment_check.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(check(Path(__file__).resolve().parents[2]), ensure_ascii=False, indent=2))
