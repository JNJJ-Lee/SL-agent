"""Opt-in DeepSeek transport. Credentials never enter scientific artifacts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import json
import math
import os
from pathlib import Path
import sqlite3
import uuid
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODELS = ("deepseek-v4-pro", "deepseek-flash")
# Conservative peak-price estimates, not a guarantee of future provider prices.
PRICES_USD = {"deepseek-v4-pro": (1.32, 3.96), "deepseek-flash": (.30, 1.20)}


def config_root() -> Path:
    return Path(os.environ.get("LENSAGENT_LLM_CONFIG_DIR", Path.cwd() / ".lensagent_llm")).resolve()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt==7:raise
            time.sleep(min(.02*2**attempt,.4))


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool = False
    model: str = "deepseek-v4-pro"
    budget_rmb: float = 0.0
    max_output_tokens: int = 4096
    max_calls: int = 4
    allow_supplement: bool = True
    timeout: float = 90.0
    price_exchange_estimate: float = 7.5
    experiment_id: str = "initial-numeric-review"

    def __post_init__(self):
        if self.model not in MODELS or not 512 <= self.max_output_tokens <= 8192:
            raise ValueError("Unsupported model or output limit")
        if not 2 <= self.max_calls <= 6 or not 5 <= self.timeout <= 180:
            raise ValueError("Invalid call/timeout limit")
        if not math.isfinite(self.budget_rmb) or self.budget_rmb < 0:
            raise ValueError("Budget must be finite and nonnegative")
        if not math.isfinite(self.price_exchange_estimate) or self.price_exchange_estimate <= 0:
            raise ValueError("Invalid cost-estimation conversion")
        if not self.experiment_id or len(self.experiment_id) > 80:
            raise ValueError("Invalid experiment identity")

    @classmethod
    def load(cls, root: Path | None = None):
        path = (root or config_root()) / "settings.json"
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else cls()

    def save(self, root: Path | None = None):
        atomic_json((root or config_root()) / "settings.json", asdict(self))


def _protect(value: bytes, *, decrypt=False) -> bytes:
    if os.name != "nt":
        raise ValueError("Persistent keys require Windows DPAPI; use DEEPSEEK_API_KEY on other systems")

    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    buffer = ctypes.create_string_buffer(value)
    source = Blob(len(value), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    function = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    ok = function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target))
    if not ok:
        raise ValueError("Windows credential protection failed")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        ctypes.windll.kernel32.LocalFree(target.data)


def store_key(key: str, root: Path | None = None) -> None:
    if len(key.strip()) < 12 or any(c.isspace() for c in key.strip()):
        raise ValueError("Invalid API key")
    directory = root or config_root()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "credential.bin"
    temporary = path.with_name("credential." + uuid.uuid4().hex + ".tmp")
    temporary.write_bytes(_protect(key.strip().encode()))
    os.replace(temporary, path)


def read_key(root: Path | None = None) -> str:
    environment = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if environment:
        return environment
    path = (root or config_root()) / "credential.bin"
    return _protect(path.read_bytes(), decrypt=True).decode() if path.is_file() else ""


def has_key(root: Path | None = None) -> bool:
    try:
        return bool(read_key(root))
    except (OSError, ValueError):
        return False


class LLMServiceError(RuntimeError):
    """Only fixed error codes, never a provider body or a credential."""
    def __init__(self, code, *, metadata=None):
        super().__init__(code)
        self.metadata = metadata or {}


ERROR_CN = {"disabled": "付费调用尚未启用", "missing_api_key": "请在本地设置密钥",
            "budget_required": "请先设置测试预算", "budget_exhausted": "本轮预算不足，调用已停止",
            "call_limit": "已到达单次评审调用上限", "http_401": "密钥验证失败",
            "http_402": "DeepSeek账户余额不足", "http_429": "请求限流",
            "connection_error": "连接失败或超时，未自动重试以避免重复费用",
            "invalid_response": "服务返回内容不完整", "verification_failed": "模型证据未通过核查"}
ERROR_CN["unusable_data_no_model_call"] = "当前观测不可用，程序保留无法判级；未花费API费用"
ERROR_CN["invalid_response"] = "模型返回不完整；请查看调用记录。若finish_reason为length，可在设置中提高单次输出token上限（仍受预算约束，不自动重试）"


class BudgetLedger:
    """Process-safe reservation. Timeouts retain the reservation conservatively."""
    def __init__(self, config: LLMConfig, root: Path | None = None):
        self.config = config
        self.directory = root or config_root()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "budget.sqlite"
        with sqlite3.connect(self.path) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, experiment TEXT, reserved REAL, charged REAL, status TEXT)")

    def reserve(self, amount):
        identity = uuid.uuid4().hex
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            used = connection.execute("SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls WHERE experiment=?", (self.config.experiment_id,)).fetchone()[0]
            if getattr(self.config, 'enforce_budget_limit', True) and used + amount > self.config.budget_rmb:
                raise LLMServiceError("budget_exhausted")
            connection.execute("INSERT INTO calls VALUES (?,?,?,NULL,'reserved')", (identity, self.config.experiment_id, amount))
        return identity

    def finish(self, identity, amount):
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE calls SET charged=?,status='completed' WHERE id=?", (amount, identity))

    def used(self):
        with sqlite3.connect(self.path) as connection:
            return connection.execute("SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls WHERE experiment=?", (self.config.experiment_id,)).fetchone()[0]


class DeepSeekClient:
    def __init__(self, config: LLMConfig, root: Path | None = None):
        self.config, self.root, self.calls = config, root, 0

    def complete(self, prompt: str, payload: dict):
        if not self.config.enabled:
            raise LLMServiceError("disabled")
        if self.config.budget_rmb <= 0:
            raise LLMServiceError("budget_required")
        key = read_key(self.root)
        if not key:
            raise LLMServiceError("missing_api_key")
        if self.calls >= self.config.max_calls:
            raise LLMServiceError("call_limit")
        user = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        body = {"model": self.config.model, "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
                "temperature": 0, "max_tokens": self.config.max_output_tokens, "stream": False}
        data = json.dumps(body, ensure_ascii=False).encode()
        if len(data) > 1_500_000:
            raise LLMServiceError("input_too_large")
        input_price, output_price = PRICES_USD[self.config.model]
        conversion = self.config.price_exchange_estimate * 1.2
        # A deliberately loose token upper estimate based on UTF-8 bytes.
        reserve = ((len(data) + 4096) * input_price + self.config.max_output_tokens * output_price) / 1e6 * conversion
        ledger = BudgetLedger(self.config, self.root)
        reservation = ledger.reserve(reserve)
        self.calls += 1
        request = Request(ENDPOINT, data=data, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError("oversize")
            result = json.loads(raw)
            usage = {k: v for k, v in (result.get("usage") or {}).items() if k in ("prompt_tokens", "completion_tokens", "total_tokens") and type(v) is int and v >= 0}
            estimate = (usage["prompt_tokens"] * input_price + usage["completion_tokens"] * output_price) / 1e6 * conversion if {"prompt_tokens", "completion_tokens"}.issubset(usage) else reserve
            ledger.finish(reservation, estimate)
            choice = result["choices"][0]
            metadata = {"model": str(result.get("model", self.config.model)).replace(key, "[REDACTED]"), "usage": usage,
                        "estimated_cost_rmb": estimate, "cost_is_estimate": True}
            if choice.get("finish_reason") != "stop" or not isinstance(choice["message"]["content"], str):
                reason = choice.get("finish_reason")
                raise LLMServiceError("invalid_response", metadata={**metadata, "finish_reason": reason if reason in {"length", "stop", "content_filter", "tool_calls"} else "unknown"})
            content = choice["message"]["content"].replace(key, "[REDACTED]")
            return content, metadata
        except HTTPError as exc:
            raise LLMServiceError(f"http_{exc.code}") from None
        except (URLError, TimeoutError, OSError):
            raise LLMServiceError("connection_error") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMServiceError("invalid_response") from None
