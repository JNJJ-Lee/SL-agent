"""Minimal candidate-identity review dialog for completed LensAgent runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from ..schemas.observation import ObservationDocument
from ..vision.global_configuration import measure_global_configuration
from ..vision.human_identity import (
    build_identity_review,
    load_identity_review,
    save_identity_review,
)


ROLE_OPTIONS = (
    ("uncertain", "不确定", "Uncertain"),
    ("same_arc_fragment", "同一条弧的碎片", "Fragment of the same arc"),
    ("independent_image", "独立像", "Independent image"),
    ("unrelated_or_contaminant", "无关结构／污染", "Unrelated / contaminant"),
)


def _qt():
    from qtpy import QtCore, QtGui, QtWidgets

    return QtCore, QtGui, QtWidgets


QtCore, QtGui, QtWidgets = _qt()


def _l(language: str, zh: str, en: str) -> str:
    return en if language == "en" else zh


def _load_run(source: Path):
    document = ObservationDocument.model_validate_json(
        (source / "observation.json").read_text(encoding="utf-8")
    )
    with np.load(source / "vision_artifacts.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return document, arrays


def _display_base(arrays: dict, mode: str, shape: tuple[int, int]) -> np.ndarray:
    if mode == "vis" and "data" in arrays:
        values = np.asarray(arrays["data"], dtype=float)
        finite = values[np.isfinite(values)]
        if values.shape != shape or not finite.size:
            values = np.zeros(shape, dtype=float)
        else:
            low, high = np.percentile(finite, [1, 99.7])
            values = np.clip((values - low) / max(high - low, 1e-12), 0, 1)
            values = np.arcsinh(12 * values) / np.arcsinh(12)
    else:
        residual = np.asarray(arrays["residual"], dtype=float)
        rms = np.asarray(arrays["rms"], dtype=float)
        values = np.zeros(shape, dtype=float)
        valid = (
            residual.shape == shape and rms.shape == shape
            and np.isfinite(residual) & np.isfinite(rms) & (rms > 0)
        )
        values[valid] = residual[valid] / rms[valid]
        values = np.clip((values + 2) / 12, 0, 1)
        values = np.arcsinh(8 * values) / np.arcsinh(8)
    gray = np.asarray(np.clip(values * 255, 0, 255), dtype=np.uint8)
    return np.repeat(np.flipud(gray)[..., None], 3, axis=2)


def _candidate_overlay_pixmap(
    arrays: dict,
    records: list[dict],
    selected_id: str | None,
    mode: str,
    shape: tuple[int, int],
) -> QtGui.QPixmap:
    """Display exact saved masks in the same lower-origin orientation as diagnostics."""
    rgb = _display_base(arrays, mode, shape)
    masks = []
    for record in records:
        mask = np.asarray(arrays[record["mask_key"]], dtype=bool)
        if mask.shape == shape and mask.any():
            masks.append((record["candidate_id"], np.flipud(mask)))
    for candidate_id, mask in masks:
        if candidate_id == selected_id:
            continue
        edge = mask & ~binary_erosion(mask)
        rgb[edge] = (70, 175, 200)
    for candidate_id, mask in masks:
        if candidate_id != selected_id:
            continue
        rgb[mask] = np.asarray(
            0.45 * rgb[mask] + 0.55 * np.array([255, 180, 25]),
            dtype=np.uint8,
        )
        edge = mask & ~binary_erosion(mask)
        rgb[edge] = (255, 245, 50)
    rgb = np.ascontiguousarray(rgb)
    height, width = shape
    image = QtGui.QImage(
        rgb.data, width, height, width * 3, QtGui.QImage.Format.Format_RGB888
    ).copy()
    # Keep the preview compact so the editable identity table remains visible.
    pixmap = QtGui.QPixmap.fromImage(image)
    painter = QtGui.QPainter(pixmap)
    for candidate_id, mask in masks:
        if candidate_id != selected_id:
            continue
        yy, xx = np.where(mask)
        left, right = int(xx.min()), int(xx.max() + 1)
        top, bottom = int(yy.min()), int(yy.max() + 1)
        center_x, center_y = (left + right) // 2, (top + bottom) // 2
        half_width = max(10, (right - left) // 2 + 5)
        half_height = max(10, (bottom - top) // 2 + 5)
        pen = QtGui.QPen(QtGui.QColor("#fff050"), 2)
        pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(
            center_x - half_width,
            center_y - half_height,
            half_width * 2,
            half_height * 2,
        )
    painter.end()
    return pixmap


def _write_summary(path: Path, review: dict, audit: dict) -> None:
    groups = audit.get("validated_physical_groups", [])
    comparison = audit.get("human_reviewed_hypothesis_comparison", {})
    hypotheses = audit.get("human_reviewed_lens_hypotheses", [])
    lines = [
        "# 人工物理身份确认与全局构型影子审计",
        "",
        "本文件只记录人工确认的候选身份及其构型影响，不参与 A/B/C 评级。",
        "",
        f"- 对象：{review['object_id']}",
        f"- 状态：{review['status']}",
        f"- 候选数：{len(review['candidate_records'])}",
        f"- 已形成物理像组：{len(groups)}",
        f"- 影子透镜构型数：{len(hypotheses)}",
        f"- 最高覆盖构型：{comparison.get('highest_coverage_hypothesis_id') or '无'}",
        f"- 人工判为无关：{', '.join(comparison.get('unrelated_candidate_ids', [])) or '无'}",
        f"- 仍不确定：{', '.join(comparison.get('uncertain_candidate_ids', [])) or '无'}",
        "",
        "## 人工身份记录",
        "",
        "| 候选 | 身份 | 物理组 | 同源组 | 正式结构 | 备注 |",
        "|---|---|---|---|---|---|",
    ]
    role_names = {
        "same_arc_fragment": "同弧碎片",
        "independent_image": "独立像",
        "unrelated_or_contaminant": "无关／污染",
        "uncertain": "不确定",
    }
    for item in review["candidate_records"]:
        lines.append(
            f"| {item['candidate_id']} | {role_names[item['identity']]} | "
            f"{item['physical_group_id'] or '—'} | "
            f"{item.get('source_family_id') or '—'} | "
            f"{item.get('structure_id') or '—'} | "
            f"{str(item.get('note', '')).replace('|', '／')} |"
        )
    lines.extend([
        "",
        "## 边界",
        "",
        "- 物理组验证哪些碎片属于同一个观测像；同源组只记录人工认为可能同源的不同观测像。",
        "- 它不确认强引力透镜，不拟合透镜方程，也不直接改变等级。",
        "- 不确定候选继续保留为未解决信号，不能被当作反证或自动删除。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


class CandidateIdentityDialog(QtWidgets.QDialog):
    def __init__(
        self,
        source: str | Path,
        *,
        parent=None,
        language: str = "zh",
    ):
        super().__init__(parent)
        self.source = Path(source).expanduser().resolve()
        self.language = language
        self.document, self.arrays = _load_run(self.source)
        self.review_path = self.source / "human_candidate_identity_review.json"
        self.audit_path = self.source / "human_reviewed_global_configuration.json"
        self.summary_path = self.source / "human_identity_summary.md"
        self.result_paths: tuple[Path, Path, Path] | None = None
        seed = build_identity_review(
            self.document, self.arrays, {}, status="draft"
        )
        if self.review_path.exists():
            seed = load_identity_review(
                self.review_path, self.document, self.arrays
            )
        self.seed = seed
        self.rows: dict[str, tuple] = {}
        self.selected_candidate_id: str | None = None
        self._allow_close = False
        self.setWindowTitle(_l(
            language,
            f"人工物理身份确认 · {self.document.object_id}",
            f"Human identity review · {self.document.object_id}",
        ))
        self.resize(1120, 820)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        explanation = QtWidgets.QLabel(_l(
            self.language,
            "只确认候选之间的物理身份关系，不确认‘是不是透镜’，也不会修改当前等级。"
            "物理组表示同一个观测结构；同源组表示不同观测结构可能来自同一背景源。"
            "不确定同源时留空，不会修改当前等级。",
            "Confirm only candidate identity relationships. This does not decide lensing or "
            "change the current grade. Select a candidate to highlight its exact pixels.",
        ))
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        save_hint = QtWidgets.QLabel(_l(
            self.language,
            "选好后点右侧【保存并完成】；只想暂存就点【保存草稿】。",
            "Choose identities, then click Save and finish; use Save draft to continue later.",
        ))
        save_hint.setWordWrap(True)
        layout.addWidget(save_hint)

        buttons = QtWidgets.QDialogButtonBox()
        self.draft_button = buttons.addButton(
            _l(self.language, "保存草稿", "Save draft"),
            QtWidgets.QDialogButtonBox.ButtonRole.ActionRole,
        )
        self.accept_button = buttons.addButton(
            _l(self.language, "保存并完成（生成影子构型）", "Save and finish"),
            QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.accept_button.setDefault(True)
        cancel = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        cancel.setText(_l(self.language, "取消", "Cancel"))
        self.draft_button.clicked.connect(lambda: self._save("draft"))
        self.accept_button.clicked.connect(lambda: self._save("accepted"))
        buttons.rejected.connect(self._request_close)
        layout.addWidget(buttons)

        controls = QtWidgets.QHBoxLayout()
        self.selected_label = QtWidgets.QLabel()
        self.selected_label.setObjectName("sectionTitle")
        controls.addWidget(self.selected_label)
        controls.addStretch(1)
        self.image_mode = QtWidgets.QComboBox()
        self.image_mode.addItem(_l(self.language, "残差 S/N", "Residual S/N"), "residual")
        if "data" in self.arrays:
            self.image_mode.addItem(_l(self.language, "原始 VIS", "Original VIS"), "vis")
        controls.addWidget(self.image_mode)
        layout.addLayout(controls)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(180)
        scroll.setMaximumHeight(250)
        self.overlay_image = QtWidgets.QLabel()
        self.overlay_image.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        scroll.setWidget(self.overlay_image)
        layout.addWidget(scroll)
        self.image_mode.currentIndexChanged.connect(self._update_overlay)

        self.table = QtWidgets.QTableWidget(len(self.seed["candidate_records"]), 8)
        self.table.setHorizontalHeaderLabels([
            _l(self.language, "候选", "Candidate"),
            _l(self.language, "人工身份", "Human identity"),
            _l(self.language, "物理像组", "Physical group"),
            _l(self.language, "同源组（可选）", "Source family (optional)"),
            _l(self.language, "正式结构", "Formal structure"),
            _l(self.language, "像素", "Pixels"),
            _l(self.language, "分割提示", "Segmentation note"),
            _l(self.language, "备注", "Note"),
        ])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        self.table.horizontalHeader().setSectionResizeMode(
            3, QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        self.table.horizontalHeader().setSectionResizeMode(
            7, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.table.setColumnWidth(2, 170)
        self.table.setColumnWidth(3, 170)
        self.table.setMinimumHeight(300)
        for row_index, record in enumerate(self.seed["candidate_records"]):
            candidate_id = record["candidate_id"]
            self.table.setItem(row_index, 0, QtWidgets.QTableWidgetItem(candidate_id))
            combo = QtWidgets.QComboBox()
            for key, zh, en in ROLE_OPTIONS:
                combo.addItem(_l(self.language, zh, en), key)
            selected = combo.findData(record.get("identity", "uncertain"))
            combo.setCurrentIndex(max(selected, 0))
            group = QtWidgets.QLineEdit(record.get("physical_group_id", ""))
            group.setPlaceholderText(_l(
                self.language, "点击输入组名，如 IMG1", "Enter a group name, e.g. IMG1"
            ))
            group.setClearButtonEnabled(True)
            source_family = QtWidgets.QLineEdit(
                record.get("source_family_id", "")
            )
            source_family.setPlaceholderText(_l(
                self.language,
                "可能同源的不同像填相同名，如 SRC1",
                "Same possible source: e.g. SRC1",
            ))
            source_family.setClearButtonEnabled(True)
            note = QtWidgets.QLineEdit(record.get("note", ""))
            self.table.setCellWidget(row_index, 1, combo)
            self.table.setCellWidget(row_index, 2, group)
            self.table.setCellWidget(row_index, 3, source_family)
            self.table.setItem(
                row_index, 4,
                QtWidgets.QTableWidgetItem(record.get("structure_id") or "—"),
            )
            self.table.setItem(
                row_index, 5,
                QtWidgets.QTableWidgetItem(str(record.get("pixel_count", 0))),
            )
            split = record.get("photutils_overlap_count")
            merged = record.get("photutils_shared_best_count")
            hints = []
            if split is not None and split > 1:
                hints.append(_l(self.language, f"可能拆成 {split} 块", f"possible split: {split}"))
            if merged is not None and merged > 1:
                hints.append(_l(self.language, f"可能与 {merged} 个候选合并", f"possible merge: {merged}"))
            self.table.setItem(
                row_index, 6,
                QtWidgets.QTableWidgetItem("；".join(hints) or "—"),
            )
            self.table.setCellWidget(row_index, 7, note)
            self.rows[candidate_id] = (combo, group, source_family, note)
            combo.currentIndexChanged.connect(
                lambda _index, c=combo, g=group, cid=candidate_id: self._role_changed(c, g, cid)
            )
            combo.activated.connect(
                lambda _index, row=row_index: self.table.selectRow(row)
            )
            self._role_changed(combo, group, candidate_id)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        if self.table.rowCount():
            self.table.selectRow(0)
        else:
            self._update_overlay()
        layout.addWidget(self.table, 1)

        help_text = QtWidgets.QLabel(_l(
            self.language,
            "同一条弧的多个碎片必须填写相同组名（例如 IMG1）；独立像会自动使用唯一组名；"
            "你可随时手动改名。如果不同观测像可能同源，再给它们填相同的同源组（如 SRC1）；"
            "不能判断就留空。",
            "Fragments of one arc must share a group ID (for example IMG1). Independent "
            "images receive unique IDs, and every name remains editable. Group names on "
            "unrelated and uncertain candidates are ignored.",
        ))
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.sample_note = QtWidgets.QLineEdit(self.seed.get("sample_note", ""))
        self.sample_note.setPlaceholderText(_l(
            self.language, "本目标整体备注（可选）", "Sample note (optional)"
        ))
        layout.addWidget(self.sample_note)

    def _selection_changed(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            self.selected_candidate_id = None
        else:
            item = self.table.item(row, 0)
            self.selected_candidate_id = item.text() if item is not None else None
        self._update_overlay()

    def _update_overlay(self, *_args) -> None:
        selected = self.selected_candidate_id
        self.selected_label.setText(_l(
            self.language,
            f"当前高亮：{selected or '无候选'}（黄色）；其他候选：蓝色轮廓",
            f"Highlighted: {selected or 'no candidate'} (yellow); others: blue outlines",
        ))
        self.overlay_image.setPixmap(_candidate_overlay_pixmap(
            self.arrays,
            self.seed["candidate_records"],
            selected,
            self.image_mode.currentData(),
            tuple(self.document.image_shape),
        ))

    def _role_changed(self, combo, group, candidate_id: str) -> None:
        identity = combo.currentData()
        group.setEnabled(True)
        if identity == "independent_image" and not group.text().strip():
            group.setText(f"IMG_{candidate_id}")

    def _assignments(self) -> dict[str, dict]:
        return {
            candidate_id: {
                "identity": combo.currentData(),
                "physical_group_id": group.text().strip(),
                "source_family_id": source_family.text().strip(),
                "note": note.text().strip(),
            }
            for candidate_id, (combo, group, source_family, note) in self.rows.items()
        }

    def _save(self, status: str) -> bool:
        try:
            review = build_identity_review(
                self.document,
                self.arrays,
                self._assignments(),
                status=status,
                sample_note=self.sample_note.text(),
            )
            save_identity_review(self.review_path, review)
            if status == "accepted":
                audit = measure_global_configuration(
                    self.document, self.arrays, identity_review=review
                )
                save_identity_review(self.audit_path, audit)
                _write_summary(self.summary_path, review, audit)
                self.result_paths = (
                    self.review_path, self.audit_path, self.summary_path
                )
                self._allow_close = True
                self.accept()
            else:
                QtWidgets.QMessageBox.information(
                    self,
                    _l(self.language, "草稿已保存", "Draft saved"),
                    str(self.review_path),
                )
            return True
        except (KeyError, OSError, TypeError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(
                self,
                _l(self.language, "无法保存身份确认", "Could not save identity review"),
                str(exc),
            )
            return False

    def _request_close(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self,
            _l(self.language, "是否保存？", "Save before closing?"),
            _l(
                self.language,
                "关闭前要保存当前选择吗？选择‘保存’会存为草稿。",
                "Save the current selections as a draft before closing?",
            ),
            (
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel
            ),
            QtWidgets.QMessageBox.StandardButton.Save,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Save:
            if not self._save("draft"):
                return
            self._allow_close = True
            self.reject()
        elif answer == QtWidgets.QMessageBox.StandardButton.Discard:
            self._allow_close = True
            self.reject()

    def closeEvent(self, event) -> None:
        if self._allow_close:
            event.accept()
            return
        event.ignore()
        self._request_close()


def review_candidate_identities(
    source: str | Path,
    *,
    parent=None,
    language: str = "zh",
) -> tuple[Path, Path, Path] | None:
    dialog = CandidateIdentityDialog(source, parent=parent, language=language)
    if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return dialog.result_paths


def review_candidate_identity_batch(
    sources: list[str | Path],
    *,
    language: str = "zh",
    start_object: str | None = None,
) -> list[tuple[Path, Path, Path]]:
    """Review saved outputs sequentially without exposing cohort labels."""
    resolved = [Path(source).expanduser().resolve() for source in sources]
    if start_object is not None:
        index = next(
            (
                position for position, source in enumerate(resolved)
                if source.name == start_object
            ),
            None,
        )
        if index is None:
            raise ValueError(f"Start object is not present in the batch: {start_object}")
        resolved = resolved[index:]
    completed = []
    for position, source in enumerate(resolved, 1):
        dialog = CandidateIdentityDialog(source, language=language)
        dialog.setWindowTitle(
            f"{dialog.windowTitle()}  [{position}/{len(resolved)}]"
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            break
        if dialog.result_paths is not None:
            completed.append(dialog.result_paths)
    return completed
