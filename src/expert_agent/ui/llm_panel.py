"""Local numeric-review/chat panel. No image upload or automatic paid batches."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import html
import json
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote
import uuid

from qtpy import QtCore, QtWidgets

from ..agents.llm_assessment import NumericReview
from ..core.llm_client import BudgetLedger, DeepSeekClient, ERROR_CN, LLMConfig, LLMServiceError, atomic_json, config_root, has_key, store_key
from ..core.llm_evidence import prepare_llm_evidence
from ..schemas.observation import ObservationDocument
from ..tools.evidence_verification import resolve_pointer
from ..tools.llm_measurement_tools import MeasurementTools, load_bound_arrays


def source_identity(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_conversation(path, expected, value):
    """Do not silently overwrite a conversation updated by another window."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name("conversation.lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if current != expected:
            raise ValueError("conversation_changed_in_another_window")
        atomic_json(path, value)
    finally:
        lock.unlink(missing_ok=True)


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, root=None):
        super().__init__(parent)
        self.root = root or config_root()
        config = LLMConfig.load(self.root)
        self.setWindowTitle("DeepSeek本地设置 · 仅数值输入")
        self.resize(520, 390)
        layout = QtWidgets.QVBoxLayout(self)
        notice = QtWidgets.QLabel("密钥只在本机输入，用Windows DPAPI加密保存；不进入报告或Git。\n不发送图像、对象身份或目录等级。启用后仍须点击评审/发送才调用。")
        notice.setWordWrap(True)
        layout.addWidget(notice)
        form = QtWidgets.QFormLayout()
        self.key_edit = QtWidgets.QLineEdit()
        self.key_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("已有密钥，无需重复填写" if has_key(self.root) else "在此本地填写API密钥，勿发到聊天")
        self.model = QtWidgets.QComboBox()
        self.model.addItem("deepseek-v4-pro（数值评审对照）", "deepseek-v4-pro")
        self.model.addItem("deepseek-flash（同样仅数值，不启用看图）", "deepseek-flash")
        self.model.setCurrentIndex(0 if config.model == "deepseek-v4-pro" else 1)
        self.budget = QtWidgets.QDoubleSpinBox()
        self.budget.setRange(0, 100000)
        self.budget.setDecimals(2)
        self.budget.setSuffix(" 元（估算上限）")
        self.budget.setValue(config.budget_rmb)
        self.experiment = QtWidgets.QLineEdit(config.experiment_id)
        self.tokens = QtWidgets.QSpinBox()
        self.tokens.setRange(512, 8192)
        self.tokens.setValue(config.max_output_tokens)
        self.supplement = QtWidgets.QCheckBox("允许一轮白名单数值补测（不修改原图/掩膜/前景）")
        self.supplement.setChecked(config.allow_supplement)
        self.enabled = QtWidgets.QCheckBox("允许付费API调用")
        self.enabled.setChecked(config.enabled)
        for label, widget in (("API密钥", self.key_edit), ("模型", self.model), ("实验名称", self.experiment), ("累计预算", self.budget), ("单次输出token上限", self.tokens)):
            form.addRow(label, widget)
        layout.addLayout(form)
        layout.addWidget(self.supplement)
        layout.addWidget(self.enabled)
        cost = QtWidgets.QLabel("预算为按官方峰值价格、估算汇率和安全余量计算的本地限额，\n并非平台账单保证。超时保留预留费用；更改实验名称会开启新的预算账本。")
        cost.setWordWrap(True)
        layout.addWidget(cost)
        self.error = QtWidgets.QLabel("")
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def save(self):
        try:
            old = LLMConfig.load(self.root)
            config = LLMConfig(**{**asdict(old), "enabled": self.enabled.isChecked(), "model": self.model.currentData(),
                                 "budget_rmb": self.budget.value(), "max_output_tokens": self.tokens.value(),
                                 "allow_supplement": self.supplement.isChecked(), "experiment_id": self.experiment.text().strip()})
            key = self.key_edit.text().strip()
            if config.enabled and (config.budget_rmb <= 0 or not (key or has_key(self.root))):
                raise ValueError("启用前请设置有效密钥及大于0的预算")
            if key:
                store_key(key, self.root)
            config.save(self.root)
            self.key_edit.clear()
            self.accept()
        except (ValueError, OSError):
            self.error.setText("无法保存：请检查密钥、预算、实验名称，以及Windows本地凭据权限。")


class ReviewWorker(QtCore.QThread):
    resultReady = QtCore.Signal(object)

    def __init__(self, path, mode, question, history, settings_root, parent=None):
        super().__init__(parent)
        self.path, self.mode, self.question = Path(path), mode, question
        self.history, self.settings_root = history, settings_root

    def run(self):
        try:
            config = LLMConfig.load(self.settings_root)
            if not config.enabled:
                raise LLMServiceError("disabled")
            if config.budget_rmb <= 0:
                raise LLMServiceError("budget_required")
            if not has_key(self.settings_root):
                raise LLMServiceError("missing_api_key")
            source_hash = source_identity(self.path)
            source = ObservationDocument.model_validate_json(self.path.read_text(encoding="utf-8"))
            try:
                arrays = load_bound_arrays(source, self.path) if config.allow_supplement else None
            except (ValueError, OSError, KeyError):
                arrays = None
            engine = NumericReview(source, config, client=DeepSeekClient(config, self.settings_root), arrays=arrays)
            initial = json.loads(json.dumps(engine.evidence))
            try:
                result = engine.review() if self.mode == "review" else engine.dialogue(self.question, self.history)
            except LLMServiceError as exc:
                # Preserve paid failed dialogue calls as well as review calls.
                # A failed transport/format response is never a scientific vote.
                result = {"status": "failed", "error": str(exc), "stages": engine.stages,
                          "input_sha256": engine.input_hash, "replaces_rule_grade": False}
            if source_identity(self.path) != source_hash:
                raise LLMServiceError("source_changed")
            directory = self.path.parent / "llm_reviews" / uuid.uuid4().hex
            atomic_json(directory / "llm_input.json", initial)
            atomic_json(directory / "result.json", result)
            atomic_json(directory / "evidence_after_checks.json", engine.evidence)
            record = {"source_path": str(self.path), "source_sha256": source_hash, "mode": self.mode,
                      "question": self.question, "result": result, "output_dir": str(directory)}
            atomic_json(directory / "interaction.json", record)
            self.resultReady.emit(record)
        except LLMServiceError as exc:
            self.resultReady.emit({"source_path": str(self.path), "mode": self.mode, "question": self.question,
                                   "result": {"status": "failed", "error": str(exc)}})
        except Exception:
            self.resultReady.emit({"source_path": str(self.path), "mode": self.mode, "question": self.question,
                                   "result": {"status": "failed", "error": "local_processing_failed"}})


class LLMPanel(QtWidgets.QWidget):
    highlightRequested = QtCore.Signal(str)

    def __init__(self, parent=None, settings_root=None):
        super().__init__(parent)
        self.settings_root = settings_root or config_root()
        self.source_path = None
        self.loaded_source_sha256 = None
        self.document = None
        self.evidence = {}
        self.history = []
        self.conversation_hash = None
        self.worker = None
        self.threads = []
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        row = QtWidgets.QHBoxLayout()
        self.settings_button = QtWidgets.QPushButton("密钥 / 预算设置")
        self.review_button = QtWidgets.QPushButton("独立LLM评审")
        row.addWidget(self.settings_button)
        row.addWidget(self.review_button)
        layout.addLayout(row)
        self.status = QtWidgets.QLabel("数值输入 · 不看图 · 原规则等级不变")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.structures = QtWidgets.QComboBox()
        self.structures.setToolTip("选择结构在本地图像高亮；不会发送图片")
        self.structures.currentIndexChanged.connect(self._select_structure)
        layout.addWidget(self.structures)
        self.browser = QtWidgets.QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.anchorClicked.connect(self._link)
        layout.addWidget(self.browser, 1)
        self.question = QtWidgets.QPlainTextEdit()
        self.question.setMaximumHeight(82)
        self.question.setPlaceholderText("例如：这几块是否可能是一条弧？请检查颜色关系。\n提问不会授权修改等级或人工答案。")
        layout.addWidget(self.question)
        self.send_button = QtWidgets.QPushButton("发送（使用本地设置的API预算）")
        self.send_button.clicked.connect(self.send)
        self.review_button.clicked.connect(lambda: self.start("review", ""))
        self.settings_button.clicked.connect(self.settings)
        layout.addWidget(self.send_button)
        self.update_status()

    def update_status(self):
        try:
            config = LLMConfig.load(self.settings_root)
            used = BudgetLedger(config, self.settings_root).used() if (self.settings_root / "budget.sqlite").exists() else 0
            self.status.setText(f"{config.model} · {'已启用' if config.enabled else '未启用'}\n仅数值 · 本实验估算累计 {used:.3f}/{config.budget_rmb:.2f}元 · 原等级不变")
        except (ValueError, OSError):
            self.status.setText("本地设置不可用，请重新设置；尚未调用API")
        available = self.source_path is not None and self.worker is None
        self.review_button.setEnabled(available)
        self.send_button.setEnabled(available)

    def settings(self):
        SettingsDialog(self, self.settings_root).exec()
        self.update_status()

    def set_source(self, path):
        target = Path(path).resolve() if path and Path(path).is_file() else None
        current_hash = source_identity(target) if target else None
        if target == self.source_path and current_hash == self.loaded_source_sha256:
            return
        self.source_path = target
        self.loaded_source_sha256 = current_hash
        self.history, self.evidence, self.document = [], {}, None
        self.conversation_hash = None
        self.structures.blockSignals(True)
        self.structures.clear()
        self.structures.addItem("选择结构高亮（不显示遮挡编号）", None)
        try:
            if target:
                source = ObservationDocument.model_validate_json(target.read_text(encoding="utf-8"))
                self.document, self.evidence = prepare_llm_evidence(source)
                for structure in self.document.structures:
                    self.structures.addItem(f"{structure.id} · {structure.pixel_count}像素 · SNR {structure.integrated_snr:.1f}", structure.id)
                history_path = self.history_path()
                if history_path.is_file():
                    stored = json.loads(history_path.read_text(encoding="utf-8"))
                    if stored.get("source_sha256") == source_identity(target):
                        self.history = stored.get("turns", [])
                        self.conversation_hash = hashlib.sha256(history_path.read_bytes()).hexdigest()
        except (ValueError, OSError, KeyError):
            self.source_path = None
        self.structures.blockSignals(False)
        self.render()
        self.update_status()

    def history_path(self):
        return self.source_path.parent / "llm_reviews" / ("conversation_" + source_identity(self.source_path)[:16] + ".json")

    def send(self):
        question = self.question.toPlainText().strip()
        if question:
            self.start("dialogue", re.sub(r"\bsk-[A-Za-z0-9_-]{10,}\b", "[密钥已隐藏]", question))

    def start(self, mode, question):
        if not self.source_path or self.worker:
            return
        config = LLMConfig.load(self.settings_root)
        if not config.enabled or config.budget_rmb <= 0 or not has_key(self.settings_root):
            self.browser.append("<p>请先在“密钥 / 预算设置”中配置并启用。此次未调用API。</p>")
            return
        self.worker = ReviewWorker(self.source_path, mode, question,
                                   [{"question": t.get("question", ""),
                                     "answer": t.get("result", {}).get("answer", {}).get("answer", t.get("result", {}).get("assessment", {}).get("rationale", "")),
                                     "previous_experimental_grade": (t.get("result", {}).get("assessment") or {}).get("vote_category")}
                                    for t in self.history[-8:] if t.get("result", {}).get("status") == "completed"],
                                   self.settings_root, self)
        self.threads.append(self.worker)
        self.worker.resultReady.connect(self.completed)
        self.worker.finished.connect(self._finished)
        self.review_button.setEnabled(False)
        self.send_button.setEnabled(False)
        self.settings_button.setEnabled(False)
        self.status.setText("正在读取匿名数值、调用DeepSeek并核查；不发送图像，不修改原等级…")
        self.question.clear()
        self.worker.start()

    def _finished(self):
        finished = self.sender()
        if finished in self.threads:
            self.threads.remove(finished)
        self.worker = None
        self.settings_button.setEnabled(True)
        self.update_status()

    def completed(self, record):
        if self.source_path is None or str(self.source_path) != record["source_path"]:
            # Preserve the original object's dialogue even when selection changed.
            source = Path(record["source_path"])
            if record.get("source_sha256") and source.is_file() and source_identity(source) == record["source_sha256"]:
                path = source.parent / "llm_reviews" / ("conversation_" + record["source_sha256"][:16] + ".json")
                try:
                    prior = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"source_sha256": record["source_sha256"], "turns": []}
                    expected = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                    prior["turns"].append(record)
                    save_conversation(path, expected, prior)
                except (ValueError, OSError):
                    pass  # interaction.json remains the complete recoverable record.
            return
        if record.get("source_sha256") and record["source_sha256"] != source_identity(self.source_path):
            self.browser.append("<p>源观测已变化，结果未附加到当前样本。请重新选择。</p>")
            return
        self.history.append(record)
        try:
            path = self.history_path()
            save_conversation(path, self.conversation_hash, {"source_sha256": source_identity(self.source_path), "turns": self.history})
            self.conversation_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError):
            self.browser.append("<p>对话保存冲突。科学结果已单独保存，请重新选择样本加载记录。</p>")
            return
        self.render()

    def render(self):
        pieces = ["<p>只读数值证据。原规则与模型判断分开；模型不会自行改级。</p>"]
        for turn in self.history:
            result = turn["result"]
            if turn.get("question"):
                pieces.append("<p><b>你：</b>" + html.escape(turn["question"]).replace("\n", "<br>") + "</p>")
            if result["status"] != "completed":
                pieces.append("<p><b>未完成：</b>" + html.escape(ERROR_CN.get(result.get("error"), "本地处理或核查失败")) + "</p>")
                continue
            if turn["mode"] == "review":
                answer = result["assessment"]
                pieces.append("<p><b>实验等级：" + html.escape(answer["vote_category"]) + "</b>（不覆盖原等级）</p>")
                pieces.append("<p>" + html.escape(answer["rationale"]).replace("\n", "<br>") + "</p>")
                evidence = answer["supporting_evidence"]
                pieces.append("<p>限制：" + html.escape("；".join(answer["limitations"])) + "</p>")
            else:
                answer = result["answer"]
                pieces.append("<p><b>助手：</b>" + html.escape(answer["answer"]).replace("\n", "<br>") + "</p>")
                evidence = answer["evidence"]
                for identity in answer["highlight_structure_ids"]:
                    pieces.append('<a href="structure:' + quote(identity, safe="") + '">高亮 ' + html.escape(identity) + "</a> ")
            for item in evidence:
                pieces.append("<p>依据：" + html.escape(item["statement"]) + "<br>" + "<br>".join(html.escape(c["observation_ref"]) + " = " + html.escape(str(c.get("observed_value"))) for c in item["measurements"]) + "</p>")
            tools = [s for s in result.get("stages", []) if s.get("stage") == "program_measurement_tools"]
            for stage in tools:
                for check in stage["results"]:
                    pieces.append("<p>工具：" + html.escape(check["tool"]) + " → " + html.escape(check["status"]) + "</p>")
        self.browser.setHtml("\n".join(pieces))
        self.browser.verticalScrollBar().setValue(self.browser.verticalScrollBar().maximum())

    def _select_structure(self):
        identity = self.structures.currentData()
        if identity:
            self.highlightRequested.emit(str(identity))

    def _link(self, url):
        value = url.toString()
        if value.startswith("structure:"):
            identity = unquote(value[len("structure:"):])
            if identity in self.evidence.get("structures", {}):
                self.highlightRequested.emit(identity)

    def highlight_image(self, identity):
        """Exact-mask display only; no labels painted over the structure."""
        from PIL import Image
        import numpy as np
        from scipy.ndimage import binary_erosion
        if not self.source_path or self.document is None:
            raise ValueError("no_selected_source")
        source = ObservationDocument.model_validate_json(self.source_path.read_text(encoding="utf-8"))
        arrays = load_bound_arrays(source, self.source_path)
        tools = MeasurementTools(self.document, self.evidence, arrays)
        mask = tools.masks([identity])[0]
        values = np.asarray(arrays.get("data", arrays.get("residual")), float)
        finite = values[np.isfinite(values)]
        low, high = np.percentile(finite, [1, 99.7])
        gray = np.clip((np.nan_to_num(values, nan=low)-low)/max(high-low, 1e-12), 0, 1)
        rgb = np.repeat((255*gray).astype(np.uint8)[..., None], 3, axis=2)
        edge = mask & ~binary_erosion(mask)
        rgb[edge] = [255, 210, 30]
        target = self.source_path.parent / "llm_reviews" / "local_highlight.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.flipud(rgb).copy()).save(target)
        return target
