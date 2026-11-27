"""Annotation-only visible foreground extent. Never enters the light fitter."""
from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtWidgets


def open_extent_editor(data, machine_region, initial, *, on_draft, on_finished, viewer=None):
    import napari
    from ..vision.foreground_review import _native_to_fits_display, _add_colored_labels
    from .foreground_overlay import boundary

    viewer = viewer or napari.Viewer(show=False)
    previous_dock = getattr(viewer, '_sl_extent_dock', None)
    if previous_dock is not None:
        viewer.window.remove_dock_widget(previous_dock)
    viewer.layers.clear()
    viewer.title = '修正前景可见范围 · 用于学习 · 不参与当前拟合'
    finite = np.asarray(data)[np.isfinite(data)]
    limits = np.percentile(finite, [1, 99.7]) if finite.size else (0, 1)
    viewer.add_image(_native_to_fits_display(data), name='原图：辨认前景星系本体',
                     colormap='gray', contrast_limits=limits)
    if machine_region is not None:
        reference = _add_colored_labels(viewer,
            _native_to_fits_display(boundary(machine_region)).astype(np.uint8),
            name='绿色：当前运行目标轮廓（只读参考）', color='#28c86f', opacity=.9)
        reference.editable = False
    layer = _add_colored_labels(viewer,
        _native_to_fits_display(initial).astype(np.uint8),
        name='黄色：你确认的前景可见范围', color='#ffd166', opacity=.35)
    layer.selected_label = 1
    layer.brush_size = 5
    viewer.layers.selection.active = layer
    layer.mode = 'paint'
    panel = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(panel)
    text = QtWidgets.QLabel('这次只做一件事：涂出你能辨认属于前景星系本体的可见区域。\n'
        '黄色是你的答案，绿色仅供参考。不要只画中央亮核，也不要包进疑似弧或邻近天体。\n'
        '边缘拿不准就保守留出，并回主窗口写备注。无需猜测看不见的外晕。\n'
        '这张范围图用于以后学习，不会作为可信核心送入当前拟合。')
    text.setWordWrap(True)
    layout.addWidget(text)
    copy = QtWidgets.QPushButton('复制绿色区域起稿（仍需你检查修改）')
    layout.addWidget(copy)
    accept = QtWidgets.QPushButton('确认这张范围图并返回')
    layout.addWidget(accept)
    draft = QtWidgets.QPushButton('返回主窗口（仅保留草稿）')
    layout.addWidget(draft)
    status = QtWidgets.QLabel('画笔填内部，橡皮擦去多余部分；标签值用1。')
    status.setWordWrap(True)
    layout.addWidget(status)
    viewer._sl_extent_dock = viewer.window.add_dock_widget(panel, area='right', name='前景可见范围标注')
    session = {'viewer':viewer, 'layer':layer, 'finished':False,
               'origin':'existing_human_mask' if np.any(initial) else 'empty'}

    def snapshot():
        mask = _native_to_fits_display(np.asarray(layer.data, bool)).copy()
        on_draft(mask)
        return mask

    def finish(accepted=False):
        if session['finished']:
            return
        mask = snapshot()
        if accepted and not mask.any():
            status.setText('范围为空，不能确认。看不清时请仅保留草稿，回主窗口选“不确定”。')
            return
        session['finished'] = True
        timer.stop()
        viewer.window._qt_window.removeEventFilter(close_filter)
        timer.deleteLater()
        close_filter.deleteLater()
        viewer.window._qt_window.hide()
        on_finished(mask, accepted)

    def copy_machine():
        if machine_region is None:
            status.setText('当前没有可用SEP区域，请自己画。')
            return
        if np.any(layer.data):
            status.setText('已有范围图；为避免覆盖你的工作，先用橡皮清空后再复制。')
            return
        layer.data = _native_to_fits_display(machine_region).astype(np.uint8).copy()
        session['origin'] = 'saved_target_label_copy_requires_expert_confirmation'
        snapshot()
        status.setText('已复制为起稿；不是专家答案。请检查、修正，再明确确认。')

    class SaveOnClose(QtCore.QObject):
        def eventFilter(self, watched, event):
            if event.type() == QtCore.QEvent.Type.Close and not session['finished']:
                event.ignore()
                finish(False)
                return True
            return False

    close_filter = SaveOnClose(viewer.window._qt_window)
    viewer.window._qt_window.installEventFilter(close_filter)
    timer = QtCore.QTimer(viewer.window._qt_window)
    timer.setInterval(1200)
    timer.timeout.connect(snapshot)
    timer.start()
    copy.clicked.connect(copy_machine)
    accept.clicked.connect(lambda: finish(True))
    draft.clicked.connect(lambda: finish(False))
    session.update(finish=finish, snapshot=snapshot, copy_machine=copy_machine,
                   timer=timer, close_filter=close_filter)
    viewer.reset_view()
    viewer.show(block=False)
    return session
