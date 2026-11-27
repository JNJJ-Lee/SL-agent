import base64
import io
import json

import pytest
from PIL import Image

from expert_agent.visual_workflow import client as c


def png(tmp_path):
    path = tmp_path / 'image.png'
    Image.new('L', (12, 10), 32).save(path)
    return path


def enabled(**kwargs):
    return c.VisionConfig(enabled=True, budget_rmb=1, **kwargs)


def response(message=None, reason='stop'):
    return io.BytesIO(json.dumps({'model': 'deepseek-flash', 'usage': {'prompt_tokens': 100, 'completion_tokens': 50},
        'choices': [{'finish_reason': reason, 'message': message or {'role': 'assistant', 'content': 'observed'}}]}).encode())


def test_separate_config_fallback_never_changes_text_settings(tmp_path):
    c.LLMConfig(enabled=True, budget_rmb=2, model='deepseek-v4-pro').save(tmp_path)
    before = (tmp_path / 'settings.json').read_bytes()
    cfg = c.VisionConfig.load(tmp_path)
    assert cfg.vision_model == 'deepseek-flash' and cfg.enabled and cfg.budget_rmb == 0
    assert cfg.experiment_id != c.LLMConfig.load(tmp_path).experiment_id
    cfg.save(tmp_path)
    assert (tmp_path / 'settings.json').read_bytes() == before
    assert c.VisionConfig.load(tmp_path) == cfg


def test_image_wire_and_receipts_and_cost_exclude_base64(tmp_path, monkeypatch):
    block = c.image_block(png(tmp_path), {'evidence_id': 'VIS'})
    sent = []
    monkeypatch.setattr(c, 'read_key', lambda root: 'local-secret-key')
    monkeypatch.setattr(c, 'urlopen', lambda req, **kw: (sent.append(json.loads(req.data)), response())[1])
    client = c.VisionClient(enabled(), tmp_path)
    message, meta = client.complete([{'role': 'user', 'content': [{'type': 'text', 'text': 'inspect'}, block]}])
    assert message['content'] == 'observed'
    assert sent[0]['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert meta['image_count'] == 1 and len(meta['images'][0]['sha256']) == 64
    assert len(meta['request_sha256']) == 64 and meta['reservation_id']
    assert meta['model'] == 'deepseek-flash' and meta['usage']['prompt_tokens'] == 100
    assert 'base64' not in json.dumps(meta) and 'local-secret-key' not in json.dumps(meta)


def test_native_tool_calls_and_tool_images(tmp_path, monkeypatch):
    tool_call = {'id': 't1', 'type': 'function', 'function': {'name': 'crop', 'arguments': '{"x": 1}'}}
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response({'role': 'assistant', 'content': None, 'tool_calls': [tool_call]}, 'tool_calls'))
    msg, meta = c.VisionClient(enabled(), tmp_path).complete([
        {'role': 'user', 'content': 'inspect'},
        {'role': 'assistant', 'content': None, 'tool_calls': [tool_call]},
        {'role': 'tool', 'tool_call_id': 't1', 'content': [c.image_block(png(tmp_path))]},
    ], tools=[{'type': 'function', 'function': {'name': 'crop', 'parameters': {'type': 'object'}}}])
    assert msg['tool_calls'] == [tool_call] and meta['finish_reason'] == 'tool_calls'


@pytest.mark.parametrize('model', ['deepseek-v4-pro', 'unknown'])
def test_reject_nonvision_model(model):
    with pytest.raises(ValueError):
        c.VisionConfig(vision_model=model)


def test_reject_bad_png_and_assistant_images_before_key_or_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: pytest.fail('must validate first'))
    bad = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b'not png').decode()}}
    for block in (bad, c.image_block(png(tmp_path))):
        with pytest.raises(c.LLMServiceError, match='invalid_messages'):
            c.VisionClient(enabled(), tmp_path).complete([{'role': 'assistant', 'content': [block]}])
    with pytest.raises(c.LLMServiceError, match='invalid_messages'):
        c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': [bad]}])


def test_timeout_keeps_reservation_without_retry_and_reports_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    def fail(*a, **kw):
        raise TimeoutError('secret provider details')
    monkeypatch.setattr(c, 'urlopen', fail)
    client = c.VisionClient(enabled(), tmp_path)
    with pytest.raises(c.LLMServiceError, match='connection_error') as error:
        client.complete([{'role': 'user', 'content': 'inspect'}])
    assert client.calls == 1
    assert c.BudgetLedger(client.config, tmp_path).used() > 0
    assert error.value.metadata['reservation_id'] and error.value.metadata['request_sha256']
    assert 'secret' not in str(error.value)


def test_disabled_and_call_limit(tmp_path, monkeypatch):
    with pytest.raises(c.LLMServiceError, match='disabled'):
        c.VisionClient(c.VisionConfig(), tmp_path).complete([])
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response())
    client = c.VisionClient(enabled(max_calls=1), tmp_path)
    client.complete([{'role': 'user', 'content': 'inspect'}])
    with pytest.raises(c.LLMServiceError, match='call_limit'):
        client.complete([{'role': 'user', 'content': 'inspect'}])


def test_length_response_is_not_silently_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response(reason='length'))
    with pytest.raises(c.LLMServiceError, match='invalid_response') as error:
        c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': 'inspect'}])
    assert error.value.metadata['finish_reason'] == 'length'


def test_credentials_directory_separate_from_shared_budget(tmp_path, monkeypatch):
    credential_root = tmp_path / 'credentials'
    ledger_root = tmp_path / 'run'
    seen = []
    monkeypatch.setattr(c, 'read_key', lambda root: (seen.append(root), 'secret')[1])
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response())
    cfg = enabled(max_calls=1)
    first = c.VisionClient(cfg, ledger_root, credentials_root=credential_root)
    first.complete([{'role': 'user', 'content': 'one'}])
    used = c.BudgetLedger(cfg, ledger_root).used()
    second = c.VisionClient(cfg, ledger_root, credentials_root=credential_root)
    second.complete([{'role': 'user', 'content': 'two'}])
    assert second.calls == 1 and c.BudgetLedger(cfg, ledger_root).used() == pytest.approx(2 * used)
    assert seen == [credential_root, credential_root]


def test_budget_exhaustion_cannot_send_request(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: pytest.fail('must not send'))
    with pytest.raises(c.LLMServiceError, match='budget_exhausted'):
        c.VisionClient(c.VisionConfig(enabled=True, budget_rmb=.000001), tmp_path).complete([{'role': 'user', 'content': 'inspect'}])


def test_request_size_limit_precedes_key_and_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'MAX_BODY', 100)
    monkeypatch.setattr(c, 'read_key', lambda root: pytest.fail('must not read key'))
    with pytest.raises(c.LLMServiceError, match='input_too_large'):
        c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': 'x' * 150}])
    assert not (tmp_path / 'budget.sqlite').exists()


def test_http_error_never_exposes_body_and_keeps_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    def fail(*a, **kw):
        raise c.HTTPError(c.ENDPOINT, 401, 'secret provider error', {}, io.BytesIO(b'secret provider body'))
    monkeypatch.setattr(c, 'urlopen', fail)
    client = c.VisionClient(enabled(), tmp_path)
    with pytest.raises(c.LLMServiceError, match='http_401') as error:
        client.complete([{'role': 'user', 'content': 'inspect'}])
    assert str(error.value) == 'http_401' and c.BudgetLedger(client.config, tmp_path).used() > 0


def test_image_token_reservation_counts_image_without_base64(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response())
    import numpy as np
    image_path = tmp_path / 'large.png'
    Image.fromarray(np.random.default_rng(7).integers(0, 256, (300, 300), dtype=np.uint8)).save(image_path)
    _, meta = c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': [c.image_block(image_path)]}])
    assert image_path.stat().st_size > 50_000
    assert meta['reserved_cost_rmb'] < .12


@pytest.mark.parametrize('message,reason', [
    ({'role': 'assistant', 'content': [{'type': 'image_url'}]}, 'stop'),
    ({'role': 'assistant', 'content': None, 'tool_calls': []}, 'tool_calls'),
    ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': 't', 'type': 'function', 'function': {'name': 'crop', 'arguments': '[]'}}]}, 'tool_calls'),
])
def test_malformed_responses_are_rejected(tmp_path, monkeypatch, message, reason):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response(message, reason))
    with pytest.raises(c.LLMServiceError, match='invalid_response'):
        c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': 'inspect'}])


def test_provider_echoed_credential_is_redacted(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'read_key', lambda root: 'secret')
    monkeypatch.setattr(c, 'urlopen', lambda *a, **kw: response({'role': 'assistant', 'content': 'echo secret'}))
    msg, meta = c.VisionClient(enabled(), tmp_path).complete([{'role': 'user', 'content': 'inspect'}])
    assert 'secret' not in json.dumps(msg) + json.dumps(meta)
