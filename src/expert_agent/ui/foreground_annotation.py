"""Unified foreground review, opened from the existing Qt production window.

Native pixels and immutable runs are authoritative. Matplotlib supplies linked
comparison views; the existing Napari editor supplies brushes, undo and points.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import sys
import uuid

import numpy as np
from qtpy import QtCore, QtWidgets, QtGui
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
from matplotlib import rcParams
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

from ..vision.foreground_annotation import (ReviewStore, FIELDS, UNKNOWN, PROBLEMS, CAUSES,
    LAYER_STATUS, anonymous_order, load, sha, verify_run, atomic_json, now, UI_VERSION)
from ..vision.foreground_capture import array_hash
from .foreground_overlay import LAYERS, native_layers, boundary
from .foreground_confirmation import confirmation,confirm_extent,compare_extent,audit_text

ROOT = Path(__file__).resolve().parents[3]
FREEZE = ROOT / 'outputs/foreground_annotation_freeze_20261015'
DEFAULT_ROOT = ROOT / 'outputs/foreground_annotation_20261015'
EXTENSION = ROOT / 'outputs/foreground_annotation_failure_extension_20261015'
ALL_COHORT = ROOT / 'outputs/foreground_annotation_all335_20261015'

LABELS = {
    'NOT_REVIEWED':'尚未检查', 'UNCERTAIN':'不确定', 'NOT_ASSESSABLE':'资料不可评价', 'NOT_APPLICABLE':'不适用',
    'correct':'正确', 'acceptable':'可接受', 'wrong':'错误', 'candidate_pool_missing':'候选池缺失',
    'good':'好', 'bad':'差', 'too_small':'过小', 'appropriate':'合适', 'too_large':'过大',
    'visually_no_obvious_harm':'未见明显扣伤', 'slight_apparent_harm':'疑似轻微扣伤',
    'significant_apparent_harm':'疑似明显扣伤', 'NO_ASSESSABLE_STRUCTURE':'无可评价结构',
    'usable':'可用', 'locally_usable':'局部可用', 'unusable':'不可用',
    'single_best':'单个最佳', 'multiple_equivalent':'多个相当', 'all_unusable':'全部不可用', 'cannot_distinguish':'无法区分',
    'improved':'改善', 'unchanged':'无变化', 'worse':'变差', 'mixed':'混合变化',
    'background_residual':'背景残留', 'core_residual':'核心残留', 'outer_residual':'外层前景残留',
    'oversubtraction':'过扣', 'pseudo_arc_ring_structure':'疑似伪弧／假环／假结构', 'contamination':'污染', 'other':'其他',
    'target':'前景目标', 'center':'中心', 'core_extent':'可信核心范围', 'protection_boundary':'自动保护边界',
    'residual':'残差质量', 'source_harm':'可见源结构扣伤', 'candidate_quality':'当前候选质量', 'usability':'最终可用性',
    'preference':'模型偏好', 'improvement_residual':'修改后：残留', 'improvement_protection':'修改后：源保护',
    'improvement_artifact':'修改后：假结构', 'fit_exclusion':'拟合排除', 'model_expression':'模型表达',
    'low_signal':'低信号', 'PSF_or_RMS':'PSF或RMS', 'CHECKED_NO_CHANGE':'已检查，无需修改',
    'DRAWN':'已检查并绘制', 'NO_VISIBLE_OBJECT':'无可见对象', 'CONFIRMED_NONE_NEEDED':'已确认无需此区域',
}


def combo(values):
    box = QtWidgets.QComboBox()
    for value in values:
        box.addItem(LABELS.get(value, value), value)
    return box


class ForegroundAnnotationDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, root=DEFAULT_ROOT):
        super().__init__(parent)
        # Windows' offscreen and pythonw Qt launches may lack automatic CJK
        # fallback. Register the actual installed font before creating controls.
        font_path = Path('C:/Windows/Fonts/msyh.ttc')
        if font_path.exists():
            font_id = QtGui.QFontDatabase.addApplicationFont(str(font_path))
            families = QtGui.QFontDatabase.applicationFontFamilies(font_id)
            if families:
                self.setFont(QtGui.QFont(families[0], 9))
                self.setStyleSheet('QWidget { font-family: "' + families[0] + '"; font-size:12px; } '
                    'QPushButton,QComboBox { padding:3px 5px; min-height:22px; } '
                    'QLineEdit { padding:3px; min-height:20px; } QListWidget::item { padding:3px; } '
                    'QListWidget::item:selected {background:#d5e8f1;color:#122231;}')
        self.root = Path(root).resolve()
        self.store = ReviewStore(self.root)
        self.original_queue = load(FREEZE / 'review_queue.json')['records']
        self.original_ids = {r['object_id'] for r in self.original_queue}
        self.queue = self.original_queue
        self.manual_every_object = (ALL_COHORT / 'checksums.json').exists()
        active_cohort = ALL_COHORT if self.manual_every_object else EXTENSION
        if (active_cohort / 'checksums.json').exists():
            for relative,expected in load(active_cohort / 'checksums.json')['artifacts'].items():
                if sha(active_cohort / relative) != expected:
                    raise ValueError('标注队列hash不符')
            self.queue = load(active_cohort / 'review_queue.json')['records']
        reference_cohort=active_cohort if (active_cohort/'cohort_manifest.json').exists() else FREEZE
        self.catalog_references={r['object_id']:r for r in load(reference_cohort/'cohort_manifest.json')['records']}
        self.catalog_reference_source=reference_cohort/'cohort_manifest.json'
        self.oid = None
        self.run_dir = None
        self.run = None
        self.arrays = {}
        self.revision = None
        self.masks = {}
        self.dirty = False
        self.loading = False
        self.editor = None
        self.annotation_session = None
        self.extent_session = None
        self.extent_viewers = []
        self.editor_open = False
        self.revealed = False
        self.process = None
        self.pending = []
        self.bound_run_dir = None
        self.mask_view_identity = None
        self.mask_unmarked = False
        self.setWindowTitle(f'SL-agent · 前景逐例确认 · 即时画笔版 · {len(self.queue)}例 · VIS')
        self.resize(1640, 970)
        outer = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel('每例确认前景范围：可以改机器范围、从空白重画，也可以直接确认不改。点“编辑标注”开始。')
        note.setWordWrap(True)
        outer.addWidget(note)
        self.catalog_grade=QtWidgets.QLabel('目录参考等级：待选择样本')
        self.catalog_grade.setStyleSheet('font-size:16px; font-weight:bold; color:#245580;')
        self.catalog_grade.setToolTip('显示冻结样本清单中的人工目录等级，不是程序预测。')
        outer.addWidget(self.catalog_grade)
        self.progress_label = QtWidgets.QLabel()
        outer.addWidget(self.progress_label)
        split = QtWidgets.QSplitter()
        outer.addWidget(split, 1)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText('搜索对象编号')
        self.filter = combo(('全部', '待确认前景', '前景已确认', '待检查', '已有提交', '待复审', '技术失败') if self.manual_every_object
                            else ('全部', '待人工绘制', '历史失败必画', '待检查', '已有提交', '待复审', '技术失败'))
        self.objects = QtWidgets.QListWidget()
        ll.addWidget(self.search)
        ll.addWidget(self.filter)
        ll.addWidget(self.objects, 1)
        refresh = QtWidgets.QPushButton('刷新结果／恢复上次')
        ll.addWidget(refresh)
        export = QtWidgets.QPushButton('导出带来源的已提交记录')
        ll.addWidget(export)
        retry = QtWidgets.QPushButton('恢复／重试后台修订任务')
        retry.clicked.connect(self.restore_jobs)
        ll.addWidget(retry)
        self.session_path = self.root / 'session.json'
        split.addWidget(left)
        middle = QtWidgets.QWidget()
        ml = QtWidgets.QVBoxLayout(middle)
        self.run_box = QtWidgets.QComboBox()
        self.candidate_box = QtWidgets.QComboBox()
        ml.addWidget(self.run_box)
        ml.addWidget(self.candidate_box)
        bar = QtWidgets.QHBoxLayout()
        self.markers = QtWidgets.QCheckBox('比较图叠加中心／掩膜')
        self.overlay = combo(('无', '候选目标位置', '机器拟合排除', '机器保护权重', '机器分析排除', '人工核心', '人工保护', '人工忽略', '评价区域'))
        self.auxiliary = combo(('RGB参考', 'RMS', 'PSF', '修改前残差'))
        self.reveal = QtWidgets.QPushButton('评价后揭示模型身份')
        for w in (self.markers, self.overlay, self.auxiliary, self.reveal):
            bar.addWidget(w)
        self.figure = Figure(figsize=(10, 7), constrained_layout=True)
        self.figure.set_layout_engine('constrained', h_pad=.02, w_pad=.02, hspace=.04, wspace=.04)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.visual_tabs = QtWidgets.QTabWidget()
        self.mask_page = QtWidgets.QWidget()
        mask_layout = QtWidgets.QVBoxLayout(self.mask_page)
        mask_layout.setContentsMargins(0, 3, 0, 0)
        mask_body = QtWidgets.QHBoxLayout()
        mask_layout.addLayout(mask_body,1)
        layer_panel = QtWidgets.QWidget()
        layer_panel.setMaximumWidth(195)
        layer_controls = QtWidgets.QVBoxLayout(layer_panel)
        layer_controls.setContentsMargins(1,1,4,1)
        layer_controls.addWidget(QtWidgets.QLabel('图层 · 独立显示开关'))
        self.mask_context = QtWidgets.QLabel()
        self.mask_context.setWordWrap(True)
        layer_grid = QtWidgets.QGridLayout()
        self.mask_checks = {}
        for index, (key, title, colour, default, meaning) in enumerate(LAYERS):
            check = QtWidgets.QCheckBox(title)
            check.setChecked(default)
            check.setStyleSheet('QCheckBox {color:' + colour + ';font-weight:600;}')
            check.setToolTip(meaning)
            check.toggled.connect(self.draw_mask_view)
            self.mask_checks[key] = check
            layer_grid.addWidget(check, index, 0)
        layer_controls.addLayout(layer_grid)
        mask_tools = QtWidgets.QVBoxLayout()
        self.mask_centers = QtWidgets.QCheckBox('显示中心点')
        self.mask_centers.setChecked(True)
        self.mask_centers.toggled.connect(self.draw_mask_view)
        self.mask_alpha = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.mask_alpha.setRange(0, 60)
        self.mask_alpha.setValue(22)
        self.mask_alpha.setMaximumWidth(130)
        self.mask_alpha.valueChanged.connect(self.draw_mask_view)
        self.mask_style = combo(('填色与边界', '仅边界'))
        self.mask_style.currentIndexChanged.connect(self.draw_mask_view)
        self.unmarked_button = QtWidgets.QPushButton('无标记原图')
        self.unmarked_button.clicked.connect(self.toggle_unmarked)
        for widget in (self.mask_centers, QtWidgets.QLabel('填色透明度'), self.mask_alpha,
                       self.mask_style, self.unmarked_button):
            mask_tools.addWidget(widget)
        layer_controls.addLayout(mask_tools)
        layer_controls.addWidget(self.mask_context)
        layer_controls.addStretch(1)
        side_scroll=QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setWidget(layer_panel)
        side_scroll.setMaximumWidth(205)
        side_scroll.setMinimumWidth(165)
        side_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        mask_body.addWidget(side_scroll)
        self.mask_figure = Figure(figsize=(8, 7), constrained_layout=True)
        self.mask_figure.set_layout_engine('constrained',h_pad=.01,w_pad=.01)
        self.mask_canvas = FigureCanvasQTAgg(self.mask_figure)
        self.mask_toolbar = NavigationToolbar2QT(self.mask_canvas, self)
        image_layout=QtWidgets.QVBoxLayout()
        nav_row=QtWidgets.QHBoxLayout()
        nav_row.addWidget(self.mask_toolbar,1)
        focus=QtWidgets.QPushButton('放大目标')
        focus.clicked.connect(self.focus_foreground_view)
        full=QtWidgets.QPushButton('显示整张图')
        full.clicked.connect(self.full_mask_view)
        nav_row.addWidget(focus);nav_row.addWidget(full)
        image_layout.addLayout(nav_row)
        image_layout.addWidget(self.mask_canvas,1)
        mask_body.addLayout(image_layout,1)
        self.mask_summary = QtWidgets.QLabel()
        self.mask_summary.setWordWrap(True)
        mask_layout.addWidget(self.mask_summary)
        self.visual_tabs.addTab(self.mask_page, '原图与标注预览')
        comparison_page = QtWidgets.QWidget()
        comparison_layout = QtWidgets.QVBoxLayout(comparison_page)
        comparison_layout.setContentsMargins(0,0,0,0)
        comparison_layout.addLayout(bar)
        comparison_layout.addWidget(self.toolbar)
        comparison_layout.addWidget(self.canvas,1)
        self.visual_tabs.addTab(comparison_page, '原图／模型／残差比较')
        ml.addWidget(self.visual_tabs, 1)
        self.editor_button = QtWidgets.QPushButton('编辑标注')
        self.editor_button.setToolTip('进去后选：前景范围、透镜像／疑似弧保护、污染排除、中心等。')
        self.editor_button.setStyleSheet('QPushButton {background:#fff0c6;color:#483a12;font-weight:600;padding:7px;}')
        self.editor_button.clicked.connect(self.open_annotation_editor)
        ml.addWidget(self.editor_button)
        split.addWidget(middle)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        form_scroll = QtWidgets.QScrollArea()
        form_scroll.setWidgetResizable(True)
        form = QtWidgets.QWidget()
        form_layout = QtWidgets.QVBoxLayout(form)
        # Single-user desktop workflow: no identity/exposure questions. Retain
        # existing provenance when editing an old record, without asking again.
        self.record_reviewer = 'local_user'
        self.legacy_prior_knowledge = None
        self.item_notes = {}
        self.note_buttons = {}
        help_text = QtWidgets.QLabel('先评价当前方案；不改图时无需填人工项。\n每项右侧可写备注，选填。')
        help_text.setWordWrap(True)
        form_layout.addWidget(help_text)
        self.section_buttons = {}
        self.section_widgets = {}
        machine_form = self.add_review_section(form_layout, 'machine', '其他机器评价（选填）', False)
        extent_form = self.add_review_section(form_layout, 'extent', '人工前景范围（黄色，用于学习）', True)
        extent_help = QtWidgets.QLabel('点“编辑标注”后选择“前景星系范围”。透镜像／疑似弧保护也在同一个窗口。')
        extent_help.setWordWrap(True)
        extent_form.addRow(extent_help)
        self.extent_status = combo(('NOT_REVIEWED', 'DRAWN', 'CHECKED_NO_CHANGE', 'UNCERTAIN', 'NOT_ASSESSABLE'))
        self.add_noted_row(extent_form, '前景范围检查状态', self.extent_status, 'foreground_extent')
        self.extent_status.currentIndexChanged.connect(self.changed)
        self.extent_audit = QtWidgets.QLabel('本例前景尚未确认。编辑后可确认不改，也可修改后确认。')
        self.extent_audit.setWordWrap(True)
        extent_form.addRow(self.extent_audit)
        manual_form = self.add_review_section(form_layout, 'manual', '拟合修订（可选）')
        manual_help = QtWidgets.QLabel('这里只评价你画的图。可信核心不是绿色SEP轮廓；未画核心不用评价其范围。')
        manual_help.setWordWrap(True)
        manual_form.addRow(manual_help)
        self.improvement_form = self.add_review_section(form_layout, 'improvement', '修改后复审（重拟合完成后填写）')
        preference_form = self.add_review_section(form_layout, 'preference', '比较多个候选（选填）')
        problem_form = self.add_review_section(form_layout, 'problems', '所见问题（选填）')
        scope_form = self.add_review_section(form_layout, 'scope', '检查范围（只看局部时再设置）')
        scope_help = QtWidgets.QLabel('日常评价不用重复填三层有效域。只检查局部时，声明并画出评价范围；未声明不代表整幅已检查。')
        scope_help.setWordWrap(True)
        scope_form.addRow(scope_help)
        self.review_scope = combo(('NOT_REVIEWED', 'FULL_IMAGE_CHECKED', 'EVALUATION_REGION_ONLY'))
        for index, title in enumerate(('未声明（可不填）', '已检查整幅图', '只检查框选局部')):
            self.review_scope.setItemText(index, title)
        self.add_noted_row(scope_form, '本次检查范围', self.review_scope, 'review_scope')
        self.review_scope.currentIndexChanged.connect(self.changed)
        advanced_form = self.add_review_section(form_layout, 'advanced', '进阶与旧记录（通常不用填）')
        advanced_help = QtWidgets.QLabel('原因只是推测，可以不选。旧版重复评价及逐层范围保留在这里，已有答案不会删除。')
        advanced_help.setWordWrap(True)
        advanced_form.addRow(advanced_help)
        self.field_sections = {}
        self.fields = {}
        for key, values in FIELDS.items():
            box = combo((*UNKNOWN, *values))
            self.fields[key] = box
            section = ('manual' if key == 'core_extent' else
                       'improvement' if key.startswith('improvement_') else
                       'preference' if key == 'preference' else
                       'advanced' if key == 'candidate_quality' else 'machine')
            destination = {'machine':machine_form, 'manual':manual_form,
                'improvement':self.improvement_form, 'preference':preference_form,
                'advanced':advanced_form}[section]
            self.field_sections[key] = section
            title = '当前方案可用性' if key == 'usability' else (
                '旧版候选质量（无需重复评价）' if key == 'candidate_quality' else LABELS[key])
            self.add_noted_row(destination, title, box, key)
            box.currentIndexChanged.connect(self.changed)
        self.preferred = QtWidgets.QListWidget()
        self.preferred.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.MultiSelection)
        self.preferred.setMaximumHeight(100)
        self.add_noted_row(preference_form, '偏好集合（可多选）', self.preferred, 'preferred_candidates')
        self.layer_fields = {}
        self.coverage_fields = {}
        for key, label in [('core','人工核心'), ('protection','人工保护'), ('ignore','人工忽略')]:
            box = combo(LAYER_STATUS)
            self.layer_fields[key] = box
            coverage = combo(('NOT_REVIEWED', 'FULL_IMAGE_CHECKED', 'EVALUATION_REGION_ONLY'))
            self.coverage_fields[key] = coverage
            self.add_noted_row(manual_form, label + '检查状态', box, 'layers.' + key + '.status')
            self.add_noted_row(advanced_form, '旧版：' + label + '有效域', coverage, 'layers.' + key + '.coverage')
            box.currentIndexChanged.connect(self.changed)
            coverage.currentIndexChanged.connect(self.changed)
        self.problems = {}
        self.causes = {}
        for key in PROBLEMS:
            box = QtWidgets.QCheckBox(LABELS[key])
            self.problems[key] = box
            self.add_noted_row(problem_form, '所见问题', box, 'observed_problems.' + key)
            box.toggled.connect(self.changed)
        for key in CAUSES:
            box = QtWidgets.QCheckBox(LABELS.get(key, key))
            self.causes[key] = box
            self.add_noted_row(advanced_form, '怀疑原因', box, 'suspected_causes.' + key)
            box.toggled.connect(self.changed)
        self.confidence = combo(('NOT_REVIEWED', 'low', 'medium', 'high'))
        self.add_noted_row(advanced_form, '判断／原因信心', self.confidence, 'confidence')
        self.note = QtWidgets.QPlainTextEdit()
        self.note.setPlaceholderText('修订理由、局部限制或现象；怀疑原因不等于确定因果')
        self.note.setMaximumHeight(100)
        form_layout.addWidget(QtWidgets.QLabel('总体说明／修订理由'))
        form_layout.addWidget(self.note)
        form_layout.addStretch(1)
        form_scroll.setWidget(form)
        rl.addWidget(form_scroll, 1)
        self.diagnostics = QtWidgets.QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setMaximumHeight(160)
        self.diagnostics.hide()
        diagnostic_toggle = QtWidgets.QToolButton()
        diagnostic_toggle.setText('运行诊断（可选查看，不用填写）')
        diagnostic_toggle.setCheckable(True)
        diagnostic_toggle.toggled.connect(self.diagnostics.setVisible)
        rl.addWidget(diagnostic_toggle)
        rl.addWidget(self.diagnostics)
        save = QtWidgets.QPushButton('保存草稿')
        submit = QtWidgets.QPushButton('提交本次评价（可不修改）')
        rerun = QtWidgets.QPushButton('提交人工修订并后台重拟合')
        save.clicked.connect(lambda: self.save())
        submit.clicked.connect(lambda: self.save(submitted=True))
        rerun.clicked.connect(self.submit_correction)
        for w in (save, submit, rerun):
            rl.addWidget(w)
        split.addWidget(right)
        split.setSizes([230, 1020, 380])
        self.status = QtWidgets.QLabel('正在载入固定队列')
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.objects.currentItemChanged.connect(self.select_object)
        self.run_box.currentIndexChanged.connect(self.select_run)
        self.candidate_box.currentIndexChanged.connect(self.select_candidate)
        self.search.textChanged.connect(self.filter_objects)
        self.filter.currentIndexChanged.connect(self.refresh_queue)
        self.markers.toggled.connect(self.draw)
        self.overlay.currentIndexChanged.connect(self.draw)
        self.auxiliary.currentIndexChanged.connect(self.draw)
        self.reveal.clicked.connect(self.reveal_models)
        refresh.clicked.connect(self.refresh_queue)
        export.clicked.connect(self.export)
        self.note.textChanged.connect(self.changed)
        self.preferred.itemSelectionChanged.connect(self.changed)
        self.confidence.currentIndexChanged.connect(self.changed)
        self.autosave = QtCore.QTimer(self)
        self.autosave.setInterval(2500)
        self.autosave.timeout.connect(self.autosave_draft)
        self.autosave.start()
        self.progress_timer = QtCore.QTimer(self)
        self.progress_timer.setInterval(20000)
        self.progress_timer.timeout.connect(self.poll_machine)
        self.progress_timer.start()
        self.refresh_queue()
        self.poll_machine()
        if self.session_path.exists():
            session = load(self.session_path)
            for index in range(self.objects.count()):
                if self.objects.item(index).data(QtCore.Qt.ItemDataRole.UserRole) == session.get('object_id'):
                    self.objects.setCurrentRow(index)
                    break
        # Resume only explicitly submitted corrections, never create annotations
        # or launch an automatic scientific queue merely by opening a window.
        QtCore.QTimer.singleShot(800, self.restore_jobs)

    def add_review_section(self, parent_layout, key, title, expanded=False):
        button = QtWidgets.QToolButton()
        button.setText(title)
        button.setCheckable(True)
        button.setChecked(expanded)
        button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        button.setMinimumWidth(0)
        button.setToolTip(title)
        button.setStyleSheet('QToolButton {text-align:left;padding:6px;font-weight:600;}')
        content = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(content)
        layout.setContentsMargins(4, 2, 0, 8)
        layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
        layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        def toggle(checked):
            content.setVisible(checked)
            button.setArrowType(QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow)
        button.toggled.connect(toggle)
        toggle(expanded)
        self.section_buttons[key] = button
        self.section_widgets[key] = content
        parent_layout.addWidget(button)
        parent_layout.addWidget(content)
        return layout

    def update_review_sections(self):
        paired = bool(self.run and self.run.get('parent_run_id'))
        self.section_buttons['improvement'].setVisible(paired)
        if not paired:
            self.section_buttons['improvement'].setChecked(False)
            self.section_widgets['improvement'].hide()
        has_core = bool(np.any(self.masks.get('core', False)))
        self.fields['core_extent'].setEnabled(has_core)
        self.note_buttons['core_extent'].setEnabled(has_core)
        self.fields['core_extent'].setToolTip('评价青绿色人工核心；没有人工核心时不用填。')

    def add_noted_row(self, form, label, control, key):
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        if isinstance(control, QtWidgets.QComboBox):
            control.setMinimumContentsLength(8)
            control.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            control.setMinimumWidth(0)
            control.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        layout.addWidget(control, 1)
        button = QtWidgets.QPushButton('写备注')
        button.setFixedWidth(70)
        button.setProperty('annotation_note_key', key)
        title = label + (' · ' + control.text() if isinstance(control, QtWidgets.QCheckBox) else '')
        button.clicked.connect(lambda checked=False, k=key, t=title: self.edit_item_note(k, t))
        layout.addWidget(button)
        self.note_buttons[key] = button
        form.addRow(label, row)

    def edit_item_note(self, key, title):
        value, accepted = QtWidgets.QInputDialog.getMultiLineText(
            self, title + ' · 备注', '记录这一项的判断依据或限制（选填；清空可删除）：',
            self.item_notes.get(key, ''))
        if accepted:
            self.set_item_note(key, value)

    def set_item_note(self, key, value):
        value = value.strip()
        if value == self.item_notes.get(key, ''):
            return
        if value:
            self.item_notes[key] = value
        else:
            self.item_notes.pop(key, None)
        self.refresh_note_widgets()
        self.changed()

    def refresh_note_widgets(self):
        for key, button in self.note_buttons.items():
            value = self.item_notes.get(key, '')
            button.setText('已备注' if value else '写备注')
            button.setToolTip(value or '给这一项写备注；不改变选项或掩膜')

    def changed(self, *args):
        if not self.loading:
            self.dirty = True

    def message(self, value):
        self.status.setText(str(value))

    def guarded(self, func):
        try:
            return func()
        except Exception as exc:
            self.message(f'{type(exc).__name__}: {exc}')
            return False

    def refresh_queue(self):
        if self.editor_open:
            self.message('请先完成或退出像素编辑')
            return
        if self.dirty and not self.save():
            return
        oid = self.oid
        self.loading = True
        self.objects.clear()
        completed = 0
        confirmed_count = 0
        for row in self.queue:
            name = row['object_id']
            pointer = self.root / 'objects' / name / 'machine.json'
            state = load(pointer)['status'] if pointer.exists() else 'PENDING'
            _, record, current_masks = self.store.current(name)
            approved=confirmation(self.root,name,current_masks.get('foreground_extent',np.zeros((0,0),bool)),row['input_sha256'])
            confirmed_count+=int(approved is not None)
            submitted = self.has_submission(name)
            if submitted:
                completed += 1
            correction_files = list((self.root / 'objects' / name).glob('correction_*.json'))
            needs = bool(correction_files and (not record or record['run_id'] not in {load(p)['run_id'] for p in correction_files}))
            status = '待复审' if needs else ('已有提交' if submitted else '待检查')
            must_draw = row.get('requires_manual_drawing', False)
            drawing_done = False
            if must_draw:
                drawing_done = any(load(p).get('correction') and load(p)['status'] == 'SUBMITTED'
                    and load(p)['evaluation'].get('layers',{}).get('core',{}).get('status') == 'DRAWN'
                    for p in (self.root / 'reviews' / name).glob('*/record.json'))
            if state not in ('COMPLETE', 'PENDING'):
                status = '技术失败'
            mode = self.filter.currentData()
            if mode == '历史失败必画' and not must_draw:
                continue
            if mode == '待人工绘制' and (not must_draw or drawing_done):
                continue
            if mode=='待确认前景' and approved:
                continue
            if mode=='前景已确认' and not approved:
                continue
            if mode not in ('全部', '历史失败必画', '待人工绘制', '待确认前景', '前景已确认', status):
                continue
            text = ('前景已确认' if approved else '待确认前景') + ' · ' + status + (' · 有人工修订' if drawing_done else '')
            item = QtWidgets.QListWidgetItem(name + '\n' + text + (' · 待生成' if state == 'PENDING' else ''))
            item.setToolTip(name)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, name)
            self.objects.addItem(item)
        self.loading = False
        self.filter_objects()
        self.message(f'共{len(self.queue)}例，前景已确认 {confirmed_count}例；每例确认，可改也可不改，其他评价选填。')
        for i in range(self.objects.count()):
            if self.objects.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == oid:
                self.objects.setCurrentRow(i)
                return
        if self.objects.count():
            self.objects.setCurrentRow(0)

    def has_submission(self, oid, run_id=None):
        for path in (self.root / 'reviews' / oid).glob('*/record.json'):
            record = load(path)
            if record['status'] == 'SUBMITTED' and (run_id is None or record['run_id'] == run_id):
                return True
        return False

    def filter_objects(self):
        text = self.search.text().strip()
        for i in range(self.objects.count()):
            item = self.objects.item(i)
            item.setHidden(text not in item.text())

    def poll_machine(self):
        all_progress = self.root / 'all335_progress.json'
        if all_progress.exists():
            p = load(all_progress)
            failed = sum(r['status'] != 'COMPLETE' for r in p['records'])
            self.progress_label.setText(f'全量原始FITS新运行：{p["completed"]}/335；技术异常 {failed}。每例先确认前景范围；可保留机器范围、修改或重画。')
            if self.run is None and self.oid and (self.root / 'objects' / self.oid / 'machine.json').exists() and not self.dirty:
                self.select_object(self.objects.currentItem())
            return
        progress = self.root / 'batch_progress.json'
        if progress.exists():
            p = load(progress)
            extra = load(self.root / 'extension_progress.json') if (self.root / 'extension_progress.json').exists() else dict(records=[],completed=0)
            failed = sum(r['status'] != 'COMPLETE' for r in p['records'] + extra['records'])
            completed = p['completed'] + extra['completed']
            self.progress_label.setText(f'原始FITS新运行：{completed}/{len(self.queue)}；技术异常 {failed}。历史失败对象即使本轮恢复也需人工绘制。')
        else:
            self.progress_label.setText(f'共{len(self.queue)}例；此窗口不启动自动拟合。')
        if self.run is None and self.oid and (self.root / 'objects' / self.oid / 'machine.json').exists() and not self.dirty:
            self.select_object(self.objects.currentItem())

    def catalog_reference(self):
        row=self.catalog_references.get(self.oid,{})
        queue_row=next((r for r in self.queue if r['object_id']==self.oid),{})
        matched=bool(row and row.get('input_sha256')==queue_row.get('input_sha256'))
        grade=row.get('reference_grade_for_sampling_only') if matched else None
        return dict(grade=grade if grade in ('A','B','C') else '未知',
            visible=True,source=str(self.catalog_reference_source),
            source_sha256=sha(self.catalog_reference_source),input_hash_matched=matched,
            purpose='user_requested_catalog_reference_display_not_model_prediction')

    def select_object(self, item, previous=None):
        if self.loading or item is None:
            return
        if self.editor_open or (self.dirty and not self.save()):
            self.loading = True
            self.objects.setCurrentItem(previous)
            self.loading = False
            self.message('请先完成像素编辑或保存当前内容')
            return
        self.oid = item.data(QtCore.Qt.ItemDataRole.UserRole)
        reference=self.catalog_reference()
        self.catalog_grade.setText('目录参考等级：'+reference['grade']+'　·　'+self.oid)
        self.catalog_grade.setToolTip('来源：'+str(self.catalog_reference_source)+'\n字段：reference_grade_for_sampling_only；按对象编号与输入hash匹配。')
        atomic_json(self.session_path, dict(object_id=self.oid, saved_utc=now()))
        self.revision, record, _ = self.store.current(self.oid)
        self.loading = True
        self.run_box.clear()
        base = self.root / 'objects' / self.oid
        pointers = [base / 'machine.json', *sorted(base.glob('correction_*.json'), key=lambda p:p.stat().st_mtime)]
        desired = record['run_id'] if record else None
        for pointer in pointers:
            if pointer.exists():
                ref = load(pointer)
                self.run_box.addItem(('机器原始运行' if pointer.name == 'machine.json' else '人工修订后运行')
                    + ' · ' + ref['status'] + ' · ' + ref['run_id'][-8:], ref)
        index = next((i for i in range(self.run_box.count()) if self.run_box.itemData(i)['run_id'] == desired), 0)
        self.run_box.setCurrentIndex(index)
        self.loading = False
        self.select_run()

    def select_run(self, *args):
        if self.loading:
            return
        if self.editor_open:
            return
        if self.dirty and not self.save():
            return
        ref = self.run_box.currentData()
        self.run = None
        self.arrays = {}
        self.mask_display_binding = {}
        self.mask_display_binding = {}
        self.mask_figure.clear()
        self.mask_canvas.draw_idle()
        self.mask_context.setText('本对象尚无已绑定的机器像素；待生成完成后刷新。')
        self.mask_summary.setText('')
        if not ref:
            self.message('本对象尚未生成机器结果')
            self.figure.clear()
            self.canvas.draw_idle()
            return
        def read():
            self.run_dir = self.root / ref['run_dir']
            self.run = verify_run(self.run_dir)
            frozen = next(r for r in self.queue if r['object_id'] == self.oid)
            if self.run['input_sha256'] != frozen['input_sha256']:
                raise ValueError('队列与运行输入hash不一致，拒绝绑定')
            arrayfile = self.run_dir / 'foreground_candidates.npz'
            if arrayfile.exists():
                with np.load(arrayfile, allow_pickle=False) as arrays:
                    self.arrays = {k: arrays[k].copy() for k in arrays.files}
            self.revealed = False
            self.loading = True
            self.candidate_box.clear()
            self.preferred.clear()
            for index, c in enumerate(anonymous_order(self.run)):
                cid = c['candidate_id']
                text = '候选 ' + str(index + 1) + (' · 无有效图像' if not c.get('model') else '')
                self.candidate_box.addItem(text, cid)
                item = QtWidgets.QListWidgetItem(text)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, cid)
                self.preferred.addItem(item)
            if self.has_submission(self.oid, self.run['run_id']):
                self.candidate_box.addItem('主模型（评价后可见）', 'primary')
            if not self.candidate_box.count():
                self.candidate_box.addItem('运行错误（无候选）', 'primary')
            _, latest, _ = self.store.current(self.oid)
            if latest and latest['run_id'] == self.run['run_id']:
                index = self.candidate_box.findData(latest['evaluation'].get('candidate_id'))
                if index >= 0:
                    self.candidate_box.setCurrentIndex(index)
            self.loading = False
            self.select_candidate()
        self.guarded(read)

    def record_for(self, cid):
        pointer, current, masks = self.store.current(self.oid)
        self.revision = pointer
        records = sorted((self.root / 'reviews' / self.oid).glob('*/record.json'), key=lambda p:p.stat().st_mtime, reverse=True)
        for path in records:
            record = load(path)
            if record['run_id'] == self.run['run_id'] and record['evaluation'].get('candidate_id') == cid:
                if sha(path.parent / 'labels.npz') != record['labels_sha256']:
                    raise ValueError('历史修订像素hash不符')
                with np.load(path.parent / 'labels.npz', allow_pickle=False) as arrays:
                    self.mask_origin = dict(revision=record['revision'], run_id=record['run_id'],
                        labels_sha256=record['labels_sha256'], use='same_candidate_revision_restored')
                    return record, {k: arrays[k].copy() for k in arrays.files}
        # Corrections can initialize the same native grid, but evaluation never
        # transfers to another run/candidate automatically.
        if current and current['input_sha256'] == self.run['input_sha256']:
            masks = {k: v for k,v in masks.items() if k in ('foreground_extent', 'core', 'protection', 'ignore')}
            self.mask_origin = dict(revision=current['revision'], run_id=current['run_id'],
                labels_sha256=current['labels_sha256'], use='editing_start_requires_confirmation')
        else:
            masks = {}
            self.mask_origin = dict(use='empty_unreviewed')
        return None, masks

    def select_candidate(self, *args):
        if self.loading or self.run is None or self.editor_open:
            return
        # Save before changing the bound candidate. The previous binding is
        # retained in self.bound_candidate, independent of combobox signals.
        if self.dirty and not self.save():
            return
        self.bound_candidate = self.candidate_box.currentData()
        self.bound_run_dir = self.run_dir
        def restore():
            self.loading = True
            record, masks = self.record_for(self.bound_candidate)
            shape = tuple(self.run.get('native_shape', (0,0)))
            self.masks = {k: np.asarray(masks.get(k, np.zeros(shape, bool)), bool).copy()
                          for k in ('foreground_extent', 'core', 'protection', 'ignore', 'evaluation_region')}
            evaluation = record['evaluation'] if record else {}
            for key, box in self.fields.items():
                box.setCurrentIndex(max(0, box.findData(evaluation.get(key, 'NOT_REVIEWED'))))
            for key, box in self.layer_fields.items():
                box.setCurrentIndex(max(0, box.findData(evaluation.get('layers', {}).get(key, {}).get('status', 'NOT_REVIEWED'))))
                cover = self.coverage_fields[key]
                cover.setCurrentIndex(max(0, cover.findData(evaluation.get('layers', {}).get(key, {}).get('coverage', 'NOT_REVIEWED'))))
            for key, box in self.problems.items():
                box.setChecked(key in evaluation.get('observed_problems', []))
            for key, box in self.causes.items():
                box.setChecked(key in evaluation.get('suspected_causes', []))
            self.note.setPlainText(evaluation.get('note', ''))
            self.confidence.setCurrentIndex(max(0, self.confidence.findData(evaluation.get('confidence', 'NOT_REVIEWED'))))
            self.record_reviewer = (record.get('reviewer') if record else None) or 'local_user'
            self.legacy_prior_knowledge = evaluation.get('prior_object_or_grade_knowledge')
            self.item_notes = deepcopy(evaluation.get('item_notes', {}))
            self.refresh_note_widgets()
            self.review_scope.setCurrentIndex(max(0, self.review_scope.findData(evaluation.get('review_scope', 'NOT_REVIEWED'))))
            self.extent_status.setCurrentIndex(max(0, self.extent_status.findData(
                evaluation.get('foreground_extent_review', {}).get('status', 'NOT_REVIEWED'))))
            self.extent_origin = evaluation.get('foreground_extent_review', {}).get('initialization', 'empty_or_unconfirmed_editing_start')
            for key in ('manual', 'preference', 'problems', 'scope', 'advanced', 'improvement'):
                self.section_buttons[key].setChecked(False)
            self.update_review_sections()
            self.update_extent_audit()
            self.annotated_center = evaluation.get('annotated_center_xy', self.run.get('machine', {}).get('center_selection', {}).get('selected_centroid_xy'))
            for i in range(self.preferred.count()):
                item = self.preferred.item(i)
                item.setSelected(item.data(QtCore.Qt.ItemDataRole.UserRole) in evaluation.get('preferred_candidates', []))
            self.loading = False
            self.dirty = False
            self.draw()
        self.guarded(restore)
        self.loading = False

    def current_candidate(self):
        return next((c for c in self.run.get('candidates', []) if c['candidate_id'] == getattr(self, 'bound_candidate', None)), None)

    def toggle_unmarked(self):
        self.mask_unmarked = not self.mask_unmarked
        self.unmarked_button.setText('恢复掩膜显示' if self.mask_unmarked else '无标记原图')
        for widget in [*self.mask_checks.values(),self.mask_centers,self.mask_alpha,self.mask_style]:
            widget.setEnabled(not self.mask_unmarked)
        self.draw_mask_view()

    def full_mask_view(self):
        if self.run is None or 'data' not in self.arrays or getattr(self,'mask_ax',None) is None:
            return
        h,w=self.arrays['data'].shape
        self.mask_ax.set_xlim(-.5,w-.5);self.mask_ax.set_ylim(-.5,h-.5)
        self.mask_canvas.draw_idle()

    def focus_foreground_view(self):
        if self.run is None or 'data' not in self.arrays or getattr(self,'mask_ax',None) is None:
            return
        machine=self.run.get('machine',{})
        masks=native_layers(self.arrays,machine,self.masks)
        region=masks['core'] if masks['core'] is not None and np.any(masks['core']) else masks['target']
        if region is not None and np.any(region):
            yy,xx=np.where(region)
            cx,cy=(float(xx.min()+xx.max())/2,float(yy.min()+yy.max())/2)
            half=max(25.,.75*max(float(np.ptp(xx)),float(np.ptp(yy)))+10.)
        else:
            point=self.annotated_center or machine.get('center_selection',{}).get('selected_centroid_xy')
            if not point:
                return
            cx,cy=point;half=35.
        h,w=self.arrays['data'].shape
        self.mask_ax.set_xlim(max(-.5,cx-half),min(w-.5,cx+half))
        self.mask_ax.set_ylim(max(-.5,cy-half),min(h-.5,cy+half))
        self.mask_canvas.draw_idle()

    def draw_mask_view(self, *args):
        if self.loading or self.run is None or not hasattr(self,'mask_canvas'):
            return
        data = self.arrays.get('data')
        if data is None:
            self.mask_figure.clear()
            self.mask_canvas.draw_idle()
            self.mask_context.setText('本运行未保存可用原图。查看技术失败说明，不能制造空掩膜代替缺测。')
            return
        identity = (self.oid, tuple(data.shape))
        limits = None
        if self.mask_view_identity == identity and getattr(self,'mask_ax',None) is not None:
            limits = (self.mask_ax.get_xlim(),self.mask_ax.get_ylim())
        self.mask_figure.clear()
        self.mask_ax = ax = self.mask_figure.subplots()
        self.mask_view_identity = identity
        finite = data[np.isfinite(data)]
        low,high = np.percentile(finite,[1,99.7]) if finite.size else (0,1)
        ax.imshow(data,origin='lower',interpolation='nearest',cmap='gray',vmin=low,vmax=high)
        machine = self.run.get('machine',{})
        values = native_layers(self.arrays,machine,self.masks)
        counts = []
        from matplotlib.colors import to_rgb
        alpha = self.mask_alpha.value()/100.
        for key,title,colour,default,meaning in LAYERS:
            value = values[key]
            if value is None:
                counts.append(title+'：不可用')
                self.mask_checks[key].setToolTip(meaning+'；当前运行不可用')
                continue
            active = np.isfinite(value) & (np.asarray(value)>0)
            count = int(active.sum())
            counts.append(title+' '+str(count)+'px')
            self.mask_checks[key].setToolTip(meaning+f'；保存像素 {count}')
            if self.mask_unmarked or not self.mask_checks[key].isChecked() or not count:
                continue
            if self.mask_style.currentData() == '填色与边界' and key not in ('target','analysis'):
                rgba = np.zeros((*data.shape,4),float)
                rgba[...,:3] = to_rgb(colour)
                strength = np.clip(np.nan_to_num(np.asarray(value,float)),0,1) if key == 'weight' else active.astype(float)
                rgba[...,3] = alpha*strength
                ax.imshow(rgba,origin='lower',interpolation='nearest')
            if active.all():
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((-.5,-.5),data.shape[1],data.shape[0],fill=False,edgecolor=colour,lw=1.4))
            else:
                ax.contour(np.arange(data.shape[1]),np.arange(data.shape[0]),active.astype(float),
                    levels=[.5],colors=[colour],linewidths=1.3)
        if not self.mask_unmarked and self.mask_centers.isChecked():
            center = machine.get('center_selection',{}).get('selected_centroid_xy')
            nucleus = machine.get('nucleus_yx')
            if center:
                ax.plot(*center,'o',mfc='none',mec='#28c86f',ms=10,mew=1.4)
            if nucleus:
                ax.plot(nucleus[1],nucleus[0],'+',color='#ffe86d',ms=8)
            if self.annotated_center:
                ax.plot(*self.annotated_center,'x',color='#25c7bb',ms=8)
        ax.set_title('VIS 原图 · '+('无标记' if self.mask_unmarked else '掩膜与中心'),fontsize=10)
        ax.set_xlabel('原生 x（0起点）',fontsize=8)
        ax.set_ylabel('原生 y（0起点）',fontsize=8)
        ax.tick_params(labelsize=8)
        if limits:
            ax.set_xlim(limits[0]);ax.set_ylim(limits[1])
        else:
            ax.set_xlim(-.5,data.shape[1]-.5);ax.set_ylim(-.5,data.shape[0]-.5)
        self.mask_context.setText('绿线：当前运行目标标签，原始机器运行来自SEP；人工重拟合可为核心标签。\n黄色：你的前景可见范围。两者不随匿名候选切换。')
        short={'target':'目标','fit':'拟合排除','weight':'自动保护','analysis':'分析排除',
               'foreground_extent':'人工可见范围','core':'人工核心','protection':'人工保护','ignore':'人工忽略','evaluation_region':'评价域'}
        compact=[short[k]+('不可用' if v is None else str(int(np.count_nonzero(np.isfinite(v)&(np.asarray(v)>0)))))
                 for k,v in values.items()]
        self.mask_summary.setText('｜'.join(compact)+'（像素）\n所有绘图都在“编辑标注”里；进入后选择要画的内容，再用画笔或橡皮。')
        self.mask_summary.setToolTip('；'.join(counts))
        self.mask_display_binding = dict(origin='lower',native_shape=list(data.shape),
            array_sha256={k:array_hash(v) for k,v in values.items() if v is not None},
            visible_layers=[] if self.mask_unmarked else [k for k,c in self.mask_checks.items() if c.isChecked()],
            fill_alpha=alpha,style=self.mask_style.currentData(),unmarked=self.mask_unmarked,
            centers_visible=self.mask_centers.isChecked() and not self.mask_unmarked,
            machine_mask_stage='bank_entry_saved_run_state',intensity_limits=[float(low),float(high)])
        self.mask_canvas.draw_idle()

    def draw(self, *args):
        if self.loading or self.run is None:
            return
        self.figure.clear()
        self.axes = self.figure.subplots(2, 2, sharex=True, sharey=True)
        data = self.arrays.get('data')
        candidate = self.current_candidate()
        if getattr(self, 'bound_candidate', None) == 'primary':
            model, residual = self.arrays.get('model'), self.arrays.get('residual')
        else:
            model = self.arrays.get((candidate or {}).get('model', {}).get('key')) if (candidate or {}).get('model') else None
            residual = self.arrays.get((candidate or {}).get('residual', {}).get('key')) if (candidate or {}).get('residual') else None
        finite = data[np.isfinite(data)] if data is not None else np.array([])
        low, high = np.percentile(finite, [1, 99.7]) if len(finite) else (0, 1)
        rms = self.arrays.get('rms')
        snr = np.divide(residual, rms, out=np.zeros_like(residual), where=rms > 0) if residual is not None and rms is not None else None
        auxiliary = self.auxiliary.currentData()
        aux = None
        if auxiliary == 'RGB参考' and (self.run_dir / 'rgb_native.npy').exists():
            aux = np.load(self.run_dir / 'rgb_native.npy', allow_pickle=False)
        elif auxiliary in ('RMS', 'PSF'):
            aux = self.arrays.get(auxiliary.lower())
        elif auxiliary == '修改前残差' and self.run.get('parent_run_id'):
            parent = self.run_dir.parent / self.run['parent_run_id'] / 'foreground_candidates.npz'
            if parent.exists():
                with np.load(parent, allow_pickle=False) as a:
                    aux = np.divide(a['residual'], a['rms'], out=np.zeros_like(a['residual']), where=a['rms'] > 0)
        title = self.candidate_box.currentText()
        for ax, values, label, cmap, limits in [
            (self.axes[0,0], data, 'VIS 原始光强', 'gray', (low, high)),
            (self.axes[0,1], model, title + ' · 模型', 'gray', (low, high)),
            (self.axes[1,0], snr, '同一候选残差 / 输入RMS', 'coolwarm', (-5,5)),
            (self.axes[1,1], aux, auxiliary + (' · 仅定位' if auxiliary == 'RGB参考' else ''), 'coolwarm' if auxiliary == '修改前残差' else 'gray', (-5,5) if auxiliary == '修改前残差' else (None,None))]:
            if values is not None:
                if auxiliary == 'PSF' and ax is self.axes[1,1]:
                    # PSF has its own pixel grid. Do not stretch it into VIS coordinates.
                    ax.text(.5, .1, 'PSF独立网格；不用于标注', transform=ax.transAxes, ha='center')
                    inset = ax.inset_axes([.18,.2,.64,.7])
                    inset.imshow(values, origin='lower', cmap='gray')
                else:
                    im = ax.imshow(values, origin='lower', interpolation='nearest', cmap=cmap,
                        vmin=limits[0], vmax=limits[1])
                    if values.ndim == 2:
                        colorbar = self.figure.colorbar(im, ax=ax, fraction=.035, pad=.012)
                        colorbar.ax.tick_params(labelsize=7)
            else:
                ax.text(.5, .5, '不可用：未生成／失败／无此辅助数据', ha='center', va='center', transform=ax.transAxes, wrap=True)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel('x · 0起点', fontsize=8)
            ax.set_ylabel('y · 原生像素', fontsize=8)
            ax.tick_params(labelsize=7)
            if data is not None:
                ax.set_xlim(-.5, data.shape[1]-.5)
                ax.set_ylim(-.5, data.shape[0]-.5)
        if self.markers.isChecked() and data is not None:
            machine = self.run.get('machine', {})
            center = machine.get('center_selection', {}).get('selected_centroid_xy')
            nucleus = machine.get('nucleus_yx')
            overlay = self.overlay.currentData()
            key = {'机器拟合排除':'machine_fit_mask', '机器保护权重':'machine_source_protection_weight',
                   '机器分析排除':'machine_source_mask'}.get(overlay)
            mask = self.arrays.get(key) if key else self.masks.get({'人工核心':'core','人工保护':'protection',
                '人工忽略':'ignore','评价区域':'evaluation_region'}.get(overlay))
            for ax in self.axes.ravel():
                if overlay == '候选目标位置':
                    for target in machine.get('center_selection', {}).get('candidates', []):
                        if target.get('centroid_xy'):
                            ax.plot(*target['centroid_xy'], 'o', mfc='none', mec='orange', ms=7)
                if mask is not None:
                    ax.imshow(np.ma.masked_where(mask == (1 if overlay == '机器保护权重' else 0), mask),
                        origin='lower', cmap='Blues', alpha=.35, interpolation='nearest')
                if center:
                    ax.plot(*center, 'o', mfc='none', mec='lime', ms=9)
                if nucleus:
                    ax.plot(nucleus[1], nucleus[0], '+', color='yellow', ms=8)
                if self.annotated_center:
                    ax.plot(*self.annotated_center, 'x', color='cyan', ms=8)
        self.update_diagnostics()
        self.canvas.draw_idle()
        self.display_binding = dict(array_hashes={k: array_hash(v) for k,v in
            dict(data=data, model=model, residual=residual, rms=rms, auxiliary=aux).items() if v is not None},
            intensity_limits=[float(low),float(high)], residual_rms_limits=[-5,5],
            origin='lower', interpolation='nearest', markers_visible=self.markers.isChecked(),
            overlay=self.overlay.currentData(), auxiliary=auxiliary, model_identity_revealed=self.revealed)
        self.draw_mask_view()

    def update_diagnostics(self):
        c = self.current_candidate()
        machine = self.run.get('machine', {})
        details = dict(run_id=self.run['run_id'], parent_run_id=self.run.get('parent_run_id'),
            initial_sma5=machine.get('initial_fit'), R03=machine.get('bank_entry', {}).get('multistart'),
            candidate_stage=(c or {}).get('stage'), candidate_numerical_success=(c or {}).get('success'),
            candidate_quality=(c or {}).get('quality'), candidate_attempt=(c or {}).get('audit'),
            candidate_array_role=(c or {}).get('array_role'),
            competition_eligible=(c or {}).get('competition_eligible'),
            exclusion_reason=(c or {}).get('exclusion_reason'),
            model_center_xy=(c or {}).get('model_center_xy'),
            annotated_center_xy=self.annotated_center,
            actual_refined_center_xy=machine.get('center_selection', {}).get('selected_centroid_xy'),
            actual_nucleus_yx=machine.get('nucleus_yx'),
            psf_source=self.run.get('psf_source'), rms_source=self.run.get('rms_source'),
            technical_failure=self.run.get('error'))
        # Quality diagnostics are visible; ranking scores and selected identity
        # are hidden until a real evaluation has been submitted.
        def scrub(value):
            if isinstance(value, dict):
                return {k:scrub(v) for k,v in value.items() if self.revealed or k not in
                    {'selection_score','selected_score','selected_factor','selected_sma0','method','selected_method'}}
            if isinstance(value, list):
                return [scrub(v) for v in value]
            if isinstance(value, str):
                import re
                value = re.sub(r'[A-Za-z]:[\\/][^\n\r\"\']*', '[输入路径已隐藏]', value)
            return value
        if self.revealed:
            details['model_identity'] = (c or {}).get('method')
            details['machine_bank_policy'] = machine.get('bank')
        self.diagnostics.setPlainText(json.dumps(scrub(details), ensure_ascii=False, indent=2))

    def evaluation(self):
        return dict(run_id=self.run['run_id'], run_manifest_sha256=sha(self.run_dir / 'run.json'),
            catalog_reference_display=self.catalog_reference(),
            candidate_id=self.bound_candidate, before_run_id=self.run.get('parent_run_id'),
            **{k: box.currentData() for k,box in self.fields.items()},
            layers={k:dict(status=b.currentData(), coverage=self.coverage_fields[k].currentData(),
                empty_reason=b.currentData() if not self.masks[k].any() else None) for k,b in self.layer_fields.items()},
            observed_problems=[k for k,b in self.problems.items() if b.isChecked()],
            suspected_causes=[k for k,b in self.causes.items() if b.isChecked()],
            confidence=self.confidence.currentData(), note=self.note.toPlainText(),
            review_scope=self.review_scope.currentData(),
            foreground_extent_review=dict(status=self.extent_status.currentData(),
                initialization=getattr(self, 'extent_origin', 'empty'),
                mask_sha256=array_hash(self.masks['foreground_extent']),
                purpose='visible_foreground_extent_annotation_only_not_applied_to_fitting',
                unmarked_pixels='unlabelled_not_confirmed_background',
                physical_total_light_boundary=False),
            evaluation_subjects={'core_extent':'current_human_core_draft',
                'other_quality_fields':'bound_run_and_candidate'},
            human_core_evaluated_sha256=array_hash(self.masks['core']) if self.fields['core_extent'].currentData() not in UNKNOWN else None,
            item_notes=deepcopy(self.item_notes),
            **({'prior_object_or_grade_knowledge': self.legacy_prior_knowledge}
               if self.legacy_prior_knowledge is not None else {}),
            annotated_center_xy=self.annotated_center,
            preferred_candidates=[i.data(QtCore.Qt.ItemDataRole.UserRole) for i in self.preferred.selectedItems()],
            seen_pixels=dict(comparison=deepcopy(self.display_binding),mask_view=deepcopy(getattr(self,'mask_display_binding',{})),
                active_view=self.visual_tabs.tabText(self.visual_tabs.currentIndex()),
                mask_viewport_xy=[list(self.mask_ax.get_xlim()),list(self.mask_ax.get_ylim())] if getattr(self,'mask_ax',None) is not None else None),
            ui_version=UI_VERSION+'_maskview_v6_single_editor', ui_source_sha256=sha(__file__),
            overlay_source_sha256=sha(Path(__file__).with_name('foreground_overlay.py')),
            annotation_editor_source_sha256=sha(Path(__file__).with_name('annotation_editor.py')),
            annotation_source='current_native_grid; any_prior_mask_is_only_an_editing_start',
            mask_initialization_source=self.mask_origin,
            available_target_tasks=[k for k,b in self.fields.items() if b.currentData() not in UNKNOWN],
            conflict_pixels=int(np.count_nonzero(self.masks['core'] & (self.masks['protection'] | self.masks['ignore']))),
            effective_mask_priority='existing_apply_foreground_override; raw_intent_preserved',
            physical_source_flux_preservation='NOT_ESTABLISHED_BY_VISUAL_REVIEW')

    def save(self, submitted=False, correction=False):
        if self.run is None:
            return False
        def write():
            if submitted and self.extent_status.currentData() in ('DRAWN', 'CHECKED_NO_CHANGE') and not np.any(self.masks.get('foreground_extent', False)):
                raise ValueError('前景可见范围为空，不能标为已绘制或已确认；看不清可选不确定。')
            if submitted and self.review_scope.currentData() == 'EVALUATION_REGION_ONLY' and not np.any(self.masks.get('evaluation_region', False)):
                raise ValueError('只检查局部时，请先在比较页原图画出局部评价范围')
            masks = self.masks if self.run.get('native_shape') else {}
            revision = self.store.save(self.oid, self.run_dir, self.evaluation(), masks,
                expected_revision=self.revision, reviewer=self.record_reviewer, submitted=submitted, correction=correction)
            self.revision = revision
            self.dirty = False
            self.message(('已提交' if submitted else '草稿已自动保存') + ' · 修订 ' + revision[:8]
                + '；原机器结果保留，训练未释放。')
            return True
        return self.guarded(write)

    def autosave_draft(self):
        if self.dirty and not self.loading and not self.editor_open:
            self.save()

    def update_extent_audit(self):
        if not self.run:
            return
        approved=confirmation(self.root,self.oid,self.masks['foreground_extent'],self.run['input_sha256'])
        if approved:
            machine=native_layers(self.arrays,self.run.get('machine',{}),self.masks)['target']
            report=compare_extent(machine,self.masks['foreground_extent'],self.masks['protection'],
                self.run.get('machine',{}).get('center_selection',{}).get('selected_centroid_xy'))
            self.extent_audit.setText(audit_text(report))
        else:
            self.extent_audit.setText('本例前景尚未确认。可以修改机器范围、从空白重画，也可以直接确认机器范围合适。')

    def reveal_models(self):
        if not self.run or not self.has_submission(self.oid, self.run['run_id']):
            self.message('请先提交至少一份主动评价，再揭示身份')
            return
        self.revealed = True
        if self.candidate_box.findData('primary') < 0:
            self.candidate_box.addItem('主模型（评价后可见）', 'primary')
        for i in range(self.candidate_box.count()):
            cid = self.candidate_box.itemData(i)
            c = next((r for r in self.run.get('candidates', []) if r['candidate_id'] == cid), None)
            if c:
                self.candidate_box.setItemText(i, f'候选 {i+1} · {c.get("method", c["stage"])}')
        self.draw()

    def restore_jobs(self):
        if self.process is not None:
            self.message('已有后台任务在运行')
            return
        queued = set()
        for job in sorted((self.root / 'jobs').glob('*.json')):
            record = load(job)
            pointer = self.root / 'objects' / record['object_id'] / ('correction_' + job.stem + '.json')
            if pointer.exists():
                result = load(pointer)
                run = verify_run(self.root / result['run_dir'])
                if run['status'] == 'COMPLETE':
                    continue
            directory = Path(record['correction'])
            if directory.name not in queued:
                self.pending.append((record['object_id'], directory, record['parent_run_id']))
                queued.add(directory.name)
        self.message(f'已恢复 {len(queued)} 个待处理修订；已完成且hash核对通过的结果复用。')
        self.start_next_correction()

    def enable_region(self):
        if not self.run or 'data' not in self.arrays:
            return
        self.region_selector = RectangleSelector(self.axes[0,0], self.region_selected, useblit=True,
            button=[1], minspanx=1, minspany=1, spancoords='pixels', interactive=False)
        self.message('在VIS原图拖出矩形评价域；用于局部可用与标注覆盖范围')

    def region_selected(self, start, end):
        if None in (start.xdata,start.ydata,end.xdata,end.ydata):
            return
        yy,xx = np.indices(self.masks['evaluation_region'].shape)
        self.masks['evaluation_region'] |= ((xx >= min(start.xdata,end.xdata)) & (xx <= max(start.xdata,end.xdata))
            & (yy >= min(start.ydata,end.ydata)) & (yy <= max(start.ydata,end.ydata)))
        self.region_selector.set_active(False)
        self.dirty = True
        self.markers.setChecked(True)
        self.overlay.setCurrentIndex(self.overlay.findData('评价区域'))
        self.draw()

    def clear_region(self):
        if 'evaluation_region' in self.masks:
            self.masks['evaluation_region'][:] = False
            self.changed()
            self.draw()

    def focus_editor_layer(self,key):
        prefix = {'center':'1 ','core':'2 ','protection':'3 ','ignore':'4 '}.get(key,'2 ')
        layer = next((l for l in self.editor.layers if l.name.startswith(prefix)),None)
        if layer is not None:
            self.editor.layers.selection.active = layer
            layer.visible = True
            layer.mode = 'select' if key == 'center' else 'paint'
        self.editor.window._qt_window.raise_()
        self.editor.window._qt_window.activateWindow()

    def open_annotation_editor(self, *args, focus='foreground_extent'):
        if self.editor_open:
            if self.annotation_session:
                self.annotation_session['select_role'](focus)
                window=self.annotation_session['viewer'].window._qt_window
                window.raise_()
                window.activateWindow()
            return
        if not self.run or 'data' not in self.arrays:
            self.message('当前没有可编辑的原图')
            return
        initial={key:value.copy() for key,value in self.masks.items()}
        machine_region=native_layers(self.arrays,self.run.get('machine',{}),self.masks)['target']
        self.editor_open=True
        for widget in (self.run_box,self.candidate_box,self.objects):
            widget.setEnabled(False)

        def draft(payload):
            changed=False
            for key in ('foreground_extent','core','protection','ignore','evaluation_region'):
                value=np.asarray(payload[key],bool)
                if not np.array_equal(value,self.masks[key]):
                    self.masks[key]=value.copy()
                    changed=True
                    if key=='foreground_extent':
                        self.extent_status.setCurrentIndex(self.extent_status.findData('NOT_REVIEWED'))
                    elif key in self.layer_fields:
                        self.layer_fields[key].setCurrentIndex(self.layer_fields[key].findData('NOT_REVIEWED'))
            point=payload.get('center_xy')
            if point is not None and list(point)!=self.annotated_center:
                self.annotated_center=list(point)
                changed=True
            if changed:
                self.changed()
                self.save()

        def finished(payload,accepted,visited):
            draft(payload)
            session=self.annotation_session
            self.annotation_session=None
            self.editor_open=False
            self.extent_origin=session['origin'] if session else 'user_edit'
            for widget in (self.run_box,self.candidate_box,self.objects):
                widget.setEnabled(True)
            if accepted:
                for key in visited:
                    if key=='center' or not np.any(self.masks.get(key,False)):
                        continue
                    unchanged=np.array_equal(self.masks[key],machine_region) if key=='foreground_extent' and machine_region is not None else np.array_equal(self.masks[key],initial[key])
                    state='CHECKED_NO_CHANGE' if unchanged else 'DRAWN'
                    if key=='foreground_extent':
                        self.extent_status.setCurrentIndex(self.extent_status.findData(state))
                    elif key in self.layer_fields:
                        box=self.layer_fields[key]
                        box.setCurrentIndex(box.findData(state))
                    elif key=='evaluation_region':
                        self.review_scope.setCurrentIndex(self.review_scope.findData('EVALUATION_REGION_ONLY'))
            self.update_review_sections()
            self.changed()
            if self.save():
                if accepted:
                    def approve():
                        record=confirm_extent(self.store,self.oid,self.revision,machine_region,self.masks['protection'],
                            self.run.get('machine',{}).get('center_selection',{}).get('selected_centroid_xy'))
                        self.update_extent_audit()
                        item=self.objects.currentItem()
                        if item:
                            item.setText(item.text().replace('待确认前景','前景已确认',1))
                        self.message(audit_text(record['automatic_extent_audit']))
                    self.guarded(approve)
                else:
                    self.message('草稿已保存，尚未确认前景；没有启动重拟合。')
            self.draw()

        def open_it():
            from .annotation_editor import open_annotation_editor
            self.annotation_session=open_annotation_editor(self.arrays['data'],machine_region,
                self.masks,self.annotated_center,on_draft=draft,on_finished=finished,
                viewer=self.editor,focus=focus,reference_text=self.catalog_grade.text())
            self.editor=self.annotation_session['viewer']
        if self.guarded(open_it) is False:
            self.editor_open=False
            for widget in (self.run_box,self.candidate_box,self.objects):
                widget.setEnabled(True)

    # Compatibility entry points for old callers. Both use the same window.
    def open_extent_editor(self, *args):
        self.open_annotation_editor(focus='foreground_extent')

    def open_editor(self, *args, focus_layer=None):
        self.open_annotation_editor(focus=focus_layer or 'foreground_extent')

    def submit_correction(self):
        if self.editor_open:
            self.message('请先完成像素编辑')
            return
        if self.layer_fields['core'].currentData() not in ('DRAWN', 'CHECKED_NO_CHANGE'):
            self.section_buttons['manual'].setChecked(True)
            self.message('请确认人工核心：画过选“已检查并绘制”；已有核心合适可选“已检查，无需修改”。')
            return
        if not self.save(submitted=True, correction=True):
            return
        revision_dir = self.store.pointer(self.oid).parent / self.revision
        self.pending.append((self.oid, revision_dir, self.run['run_id']))
        self.start_next_correction()

    def start_next_correction(self):
        if self.process is not None or not self.pending:
            return
        oid, directory, parent = self.pending.pop(0)
        # Queue state survives closing/crashing before the worker starts.
        job = self.root / 'jobs' / (directory.name + '.json')
        atomic_json(job, dict(object_id=oid, correction=str(directory), parent_run_id=parent,
            status='RUNNING', created_utc=now()))
        process = QtCore.QProcess(self)
        self.process = process
        process.setWorkingDirectory(str(ROOT))
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONPATH', str(ROOT / 'src'))
        env.insert('MPLBACKEND', 'Agg')
        env.insert('OPENBLAS_NUM_THREADS', '1')
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.worker_log = ''
        def read():
            self.worker_log += bytes(process.readAllStandardOutput()).decode('utf-8', errors='replace')
        def finished(code, status):
            read()
            log = job.with_suffix('.log')
            log.write_text(self.worker_log, encoding='utf-8')
            result_pointer = self.root / 'objects' / oid / ('correction_' + directory.name + '.json')
            state = load(result_pointer)['status'] if result_pointer.exists() else 'WORKER_ERROR'
            atomic_json(job, dict(object_id=oid, correction=str(directory), parent_run_id=parent,
                status=state, exit_code=code, finished_utc=now()))
            self.process = None
            self.message('后台重拟合完成：' + state + '。刷新后选择人工修订后运行进行复审。')
            self.start_next_correction()
        process.readyReadStandardOutput.connect(read)
        process.finished.connect(finished)
        process.errorOccurred.connect(lambda error: self.message('后台进程错误：' + process.errorString() + '；标注已保存，可恢复／重试'))
        from .app import _worker_python
        script = ('run_foreground_annotation_all335_20261015.py' if self.manual_every_object else
            ('run_foreground_annotation_20261015.py' if oid in self.original_ids else 'run_foreground_annotation_extension_20261015.py'))
        process.start(_worker_python(), ['-X','utf8',str(ROOT / 'scripts' / script),
            '--worker',oid,'--correction',str(directory),'--parent-run',parent])
        self.message('人工修订已提交，后台重新拟合；可继续审查其他对象。')

    def export(self):
        def write():
            path=self.root/'review_export.json'
            count=self.store.export(path)
            approved=[]
            for row in self.queue:
                _,_,masks=self.store.current(row['object_id'])
                record=confirmation(self.root,row['object_id'],masks.get('foreground_extent',np.zeros((0,0),bool)),row['input_sha256'])
                if record:
                    approved.append(record)
            content=load(path)
            content['foreground_confirmations']=approved
            atomic_json(path,content)
            self.message(f'已导出 {count} 份评价和 {len(approved)} 份明确的前景确认；训练未释放。')
        self.guarded(write)

    def closeEvent(self, event):
        if self.annotation_session:
            self.annotation_session['finish'](False)
        if self.extent_session:
            self.extent_session['finish'](False)
        if self.editor_open:
            session = getattr(self.editor, '_sl_review_session', None)
            if session:
                session['cancel']()
        if self.dirty and not self.save():
            event.ignore()
            return
        if self.process is not None:
            self.message('后台重拟合正在运行；完成后再关闭，其他审查操作仍可使用。')
            event.ignore()
            return
        if self.editor is not None:
            self.editor.close()
        for viewer in self.extent_viewers:
            viewer.close()
        event.accept()
