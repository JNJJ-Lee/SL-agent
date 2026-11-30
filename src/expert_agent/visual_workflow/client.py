"""Independent, opt-in PNG vision transport; no automatic retries or secret logging."""
from __future__ import annotations

import base64
import binascii
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from ..core.llm_client import (
    ENDPOINT, LLMConfig, LLMServiceError, BudgetLedger, atomic_json, config_root, read_key,
)

MAX_BODY = 48 * 1024 * 1024
PNG_PREFIX = 'data:image/png;base64,'


@dataclass(frozen=True)
class VisionConfig:
    enabled: bool = False
    vision_model: str = 'deepseek-flash'
    budget_rmb: float = 0.0
    max_output_tokens: int = 8192
    max_calls: int = 8
    timeout: float = 180.0
    price_exchange_estimate: float = 7.5
    experiment_id: str = 'visual-workflow-v1'
    enforce_budget_limit: bool = True

    def __post_init__(self):
        if type(self.enforce_budget_limit) is not bool:
            raise ValueError('Invalid budget enforcement flag')
        if self.vision_model != 'deepseek-flash':
            raise ValueError('Unsupported vision model')
        if type(self.enabled) is not bool:
            raise ValueError('Invalid enable flag')
        if type(self.max_output_tokens) is not int or not 512 <= self.max_output_tokens <= 8192:
            raise ValueError('Invalid output limit')
        call_ceiling=12 if isinstance(self.experiment_id,str) and self.experiment_id.startswith('B-b-scoped-handoff-') else 8
        if type(self.max_calls) is not int or not 1 <= self.max_calls <= call_ceiling:
            raise ValueError('Invalid call limit')
        if not math.isfinite(self.timeout) or not 5 <= self.timeout <= 180:
            raise ValueError('Invalid timeout')
        if not math.isfinite(self.budget_rmb) or self.budget_rmb < 0:
            raise ValueError('Invalid budget')
        if not math.isfinite(self.price_exchange_estimate) or self.price_exchange_estimate <= 0:
            raise ValueError('Invalid conversion')
        if not isinstance(self.experiment_id, str) or not self.experiment_id or len(self.experiment_id) > 80:
            raise ValueError('Invalid experiment identity')

    @classmethod
    def load(cls, root: Path | None = None):
        directory = Path(root) if root is not None else config_root()
        path = directory / 'vision_settings.json'
        if path.is_file():
            return cls(**json.loads(path.read_text(encoding='utf-8')))
        old = LLMConfig.load(directory)
        # A fresh experiment has a fresh ledger: copying the old ceiling would
        # silently allocate it twice. An explicit vision allocation is required.
        return cls(enabled=old.enabled, price_exchange_estimate=old.price_exchange_estimate)

    def save(self, root: Path | None = None):
        atomic_json((Path(root) if root is not None else config_root()) / 'vision_settings.json', asdict(self))


def _png_receipt(raw: bytes) -> dict:
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Invalid PNG')
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != 'PNG' or im.width <= 0 or im.height <= 0 or im.width * im.height > 40_000_000:
            raise ValueError('Invalid PNG dimensions')
        width, height = im.size
        im.verify()
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw), 'width': width, 'height': height}


def image_block(path: str | Path, metadata: dict | None = None) -> dict:
    """Build a provider-compatible PNG block. Metadata stays in the local evidence registry."""
    path = Path(path)
    if path.stat().st_size >= MAX_BODY * 3 // 4:
        raise ValueError('PNG too large')
    raw = path.read_bytes()
    _png_receipt(raw)
    return {'type': 'image_url', 'image_url': {'url': PNG_PREFIX + base64.b64encode(raw).decode('ascii')}}


def _validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError('Missing messages')
    receipts = []
    safe_messages = []
    for message in messages:
        if not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant', 'tool'}:
            raise ValueError('Invalid message role')
        content = message.get('content')
        safe = dict(message)
        if isinstance(content, list):
            safe_content = []
            for block in content:
                if not isinstance(block, dict):
                    raise ValueError('Invalid content block')
                if block.get('type') == 'text' and isinstance(block.get('text'), str):
                    safe_content.append(block)
                elif block.get('type') == 'image_url' and message['role'] in {'user', 'tool'}:
                    url = block.get('image_url', {}).get('url')
                    if not isinstance(url, str) or not url.startswith(PNG_PREFIX) or len(url) >= MAX_BODY:
                        raise ValueError('Invalid image URL')
                    raw = base64.b64decode(url[len(PNG_PREFIX):], validate=True)
                    receipts.append(_png_receipt(raw))
                    safe_content.append({'type': 'image_url', 'image_url': {'url': '[PNG]'}})
                else:
                    raise ValueError('Invalid content block')
            safe['content'] = safe_content
        elif not isinstance(content, str) and not (content is None and message['role'] == 'assistant' and message.get('tool_calls')):
            raise ValueError('Invalid message content')
        if message['role'] == 'tool' and not isinstance(message.get('tool_call_id'), str):
            raise ValueError('Missing tool call ID')
        safe_messages.append(safe)
    return receipts, safe_messages


class VisionClient:
    def __init__(self, config: VisionConfig, root: Path | None = None, *, credentials_root: Path | None = None):
        self.config, self.root, self.calls = config, root, 0
        self.credentials_root = credentials_root if credentials_root is not None else root

    def complete(self, messages, tools=None, tool_choice='auto'):
        if not self.config.enabled:
            raise LLMServiceError('disabled')
        if self.config.enforce_budget_limit and self.config.budget_rmb <= 0:
            raise LLMServiceError('budget_required')
        if self.calls >= self.config.max_calls:
            raise LLMServiceError('call_limit')
        try:
            images, safe_messages = _validate_messages(messages)
            body = {'model': self.config.vision_model, 'messages': messages, 'max_tokens': self.config.max_output_tokens,
                    'temperature': 0, 'stream': False, 'thinking': {'type': 'disabled'}}
            if tools is not None:
                if not isinstance(tools, list):
                    raise ValueError('Invalid tools')
                body.update(tools=tools, tool_choice=tool_choice)
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            safe_body = {**body, 'messages': safe_messages}
            text_bytes = len(json.dumps(safe_body, ensure_ascii=False, allow_nan=False).encode('utf-8'))
        except (ValueError, TypeError, KeyError, AttributeError, OSError, binascii.Error, Image.DecompressionBombError):
            raise LLMServiceError('invalid_messages') from None
        if len(data) >= MAX_BODY:
            raise LLMServiceError('input_too_large')
        key = read_key(self.credentials_root)
        if not key:
            raise LLMServiceError('missing_api_key')
        conversion = self.config.price_exchange_estimate * 1.2
        reserve = ((text_bytes + 4096 + 1024 * len(images)) * .30 + self.config.max_output_tokens * 1.20) / 1e6 * conversion
        ledger = BudgetLedger(self.config, self.root)
        reservation = ledger.reserve(reserve)
        self.calls += 1
        metadata = {'requested_model': self.config.vision_model, 'request_sha256': hashlib.sha256(data).hexdigest(),
                    'image_count': len(images), 'images': images, 'reservation_id': reservation,
                    'reserved_cost_rmb': reserve, 'cost_is_estimate': True}
        request = Request(ENDPOINT, data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError('Response too large')
            result = json.loads(raw)
            usage = {k: v for k, v in (result.get('usage') or {}).items()
                     if k in {'prompt_tokens', 'completion_tokens', 'total_tokens'} and type(v) is int and v >= 0}
            charge = ((usage['prompt_tokens'] * .30 + usage['completion_tokens'] * 1.20) / 1e6 * conversion
                      if {'prompt_tokens', 'completion_tokens'}.issubset(usage) else reserve)
            ledger.finish(reservation, charge)
            choice = result['choices'][0]
            reason = choice.get('finish_reason')
            metadata.update(model=str(result.get('model', self.config.vision_model)).replace(key, '[REDACTED]'), usage=usage,
                            finish_reason=reason if reason in {'stop', 'tool_calls', 'length', 'content_filter'} else 'unknown',
                            estimated_cost_rmb=charge)
            message = choice['message']
            if not isinstance(message, dict) or message.get('role') != 'assistant':
                raise ValueError('Invalid assistant message')
            if reason == 'stop':
                if not isinstance(message.get('content'), str) or message.get('tool_calls'):
                    raise ValueError('Invalid stop')
            elif reason == 'tool_calls':
                calls = message.get('tool_calls')
                if not isinstance(calls, list) or not calls:
                    raise ValueError('Missing calls')
                for call in calls:
                    if not isinstance(call, dict) or not isinstance(call.get('id'), str) or call.get('type') != 'function':
                        raise ValueError('Invalid call')
                    fn = call.get('function', {})
                    if not isinstance(fn.get('name'), str) or not isinstance(fn.get('arguments'), str):
                        raise ValueError('Invalid function')
                    if not isinstance(json.loads(fn['arguments']), dict):
                        raise ValueError('Invalid arguments')
                if message.get('content') is not None and not isinstance(message['content'], str):
                    raise ValueError('Invalid content')
            else:
                raise ValueError('Incomplete response')
            # Strip arbitrary provider fields and redact even an echoed credential.
            clean = {k: message[k] for k in ('role', 'content', 'tool_calls', 'reasoning_content') if k in message}
            clean = json.loads(json.dumps(clean, ensure_ascii=False).replace(key, '[REDACTED]'))
            return clean, metadata
        except HTTPError as exc:
            raise LLMServiceError(f'http_{exc.code}', metadata=metadata) from None
        except (URLError, TimeoutError, OSError):
            raise LLMServiceError('connection_error', metadata=metadata) from None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LLMServiceError('invalid_response', metadata=metadata) from None
