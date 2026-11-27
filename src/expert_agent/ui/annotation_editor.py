"""One editing window for independently saved annotation roles, on native pixels."""
from __future__ import annotations

import numpy as np
from time import monotonic
from qtpy import QtCore, QtWidgets

MASK_ROLES = (
    ('foreground_extent', '前景星系范围（黄色）', '#ffd166',
     '涂前景星系本体的可见区域；不要把旁边的疑似弧或其他天体包进去。'),
    ('protection', '透镜像／疑似弧：保护（浅蓝）', '#65c7ff',
     '涂希望保留、避免被前景模型扣掉的弧、环或疑似透镜像；不需要先证明它一定是透镜像。'),
    ('ignore', '无关天体／污染：排除（粉色）', '#f875a7',
     '只涂确定无关的污染；这些区域不参与拟合和后续分析。疑似透镜像不要放这里。'),
    ('core', '拟合用的中央亮区（青色，可选）', '#25c7bb',
     '仅在需要修订拟合时画：前景中央可靠的一小块亮区，不是完整星系范围。'),
    ('evaluation_region', '只检查这部分（紫色，可选）', '#a991ff',
     '只有没检查整张图时才需画：表示这次判断仅适用于这一部分，不改变拟合。'),
)


def open_annotation_editor(data, machine_region, masks, center_xy, *,
                           on_draft, on_finished, viewer=None, focus='foreground_extent',reference_text=None):
    import napari
    from ..vision.foreground_review import _native_to_fits_display, _native_y_to_display, _display_y_to_native, _add_colored_labels
    from .foreground_overlay import boundary
    from .annotation_display import stretched_image
    from .direct_brush import DirectBrushStroke

    viewer = viewer or napari.Viewer(show=False)
    camera=getattr(getattr(viewer,'scene',None),'camera',None)
    if camera is None:
        camera=viewer.camera
    old_dock = getattr(viewer, '_annotation_dock', None)
    if old_dock is not None:
        viewer.window.remove_dock_widget(old_dock)
    viewer.layers.clear()
    viewer.title = '编辑标注 · 选要画的内容，再在原图上涂画'
    h, w = data.shape
    display_source=np.array(_native_to_fits_display(data),copy=True)
    image=viewer.add_image(stretched_image(display_source), name='原图（仅显示拉伸）',
                     colormap='gray', contrast_limits=(0,1))
    reference = None
    if machine_region is not None:
        reference = _add_colored_labels(viewer,
            np.ascontiguousarray(_native_to_fits_display(boundary(machine_region)), dtype=np.uint8),
            name='机器绿线（只读参考）', color='#28c86f', opacity=.9)
        reference.editable = False
    layers = {}
    seeded_machine=False
    for key, title, color, _ in MASK_ROLES:
        initial = np.asarray(masks.get(key, np.zeros((h,w),bool)), bool)
        if key=='foreground_extent' and not initial.any() and machine_region is not None:
            initial=np.asarray(machine_region,bool).copy()
            seeded_machine=True
        layer = _add_colored_labels(viewer,
            np.array(_native_to_fits_display(initial), dtype=np.uint8, order='C', copy=True),
            name=title, color=color, opacity=.55)
        layer.editable = True
        # Flat 2-D overlays must not be hidden by another label layer's
        # depth buffer (including transparent pixels of the machine reference).
        layer.blending = 'translucent_no_depth'
        layer.selected_label = 1
        layer.brush_size = 8
        layer.visible = False
        layers[key] = layer
    cx, cy = center_xy if center_xy is not None else ((w-1)/2, (h-1)/2)
    center = viewer.add_points(np.array([[_native_y_to_display(cy,h),cx]],float),
        name='前景中心（拖动十字）', symbol='cross', face_color='#25c7bb',
        border_color='#25c7bb', size=14, visible=False)
    layers['center'] = center
    panel = QtWidgets.QWidget()
    panel.setMinimumWidth(285)
    layout = QtWidgets.QVBoxLayout(panel)
    if reference_text:
        reference_label=QtWidgets.QLabel(reference_text)
        reference_label.setWordWrap(True)
        reference_label.setStyleSheet('font-weight:bold; color:#ffd166;')
        layout.addWidget(reference_label)
    layout.addWidget(QtWidgets.QLabel('要画什么：'))
    selector = QtWidgets.QComboBox()
    for key, title, _, _ in MASK_ROLES:
        selector.addItem(title,key)
    selector.addItem('前景中心（拖动十字）','center')
    layout.addWidget(selector)
    help_text = QtWidgets.QLabel()
    help_text.setWordWrap(True)
    layout.addWidget(help_text)
    mode_row = QtWidgets.QHBoxLayout()
    modes = QtWidgets.QButtonGroup(panel)
    mode_buttons = {}
    for mode,title in [('paint','画笔'),('erase','橡皮'),('pan_zoom','移动视野')]:
        button = QtWidgets.QPushButton(title)
        button.setCheckable(True)
        modes.addButton(button)
        mode_buttons[mode] = button
        mode_row.addWidget(button)
    layout.addLayout(mode_row)
    brush_row = QtWidgets.QHBoxLayout()
    brush_row.addWidget(QtWidgets.QLabel('笔刷直径（屏幕像素）：'))
    brush = QtWidgets.QSpinBox()
    brush.setRange(2,120)
    brush.setValue(16)
    brush_row.addWidget(brush)
    layout.addLayout(brush_row)
    undo = QtWidgets.QPushButton('撤销这层上一次绘制')
    layout.addWidget(undo)
    copy = QtWidgets.QPushButton('从空白重新画前景（可撤销）')
    layout.addWidget(copy)
    show_reference = QtWidgets.QCheckBox('显示机器绿线参考')
    show_reference.setChecked(True)
    layout.addWidget(show_reference)
    reset = QtWidgets.QPushButton('图像放不下？重置视野')
    layout.addWidget(reset)
    display_box=QtWidgets.QGroupBox('看不清？调整显示（不改标注）')
    display_form=QtWidgets.QFormLayout(display_box)
    stretch=QtWidgets.QComboBox()
    for title,key in [('线性（默认）','linear'),('Asinh（看暗弱外围）','asinh'),
                      ('对数（强提亮暗部）','log'),('平方根（温和提亮）','sqrt')]:
        stretch.addItem(title,key)
    display_form.addRow('拉伸方式',stretch)
    intensity_range=QtWidgets.QComboBox()
    for title,interval in [('默认：1–99.7%',(1.,99.7)),('暗部：1–99%',(1.,99.)),
                           ('保留亮核：0.1–99.9%',(.1,99.9)),('完整范围：0–100%',(0.,100.))]:
        intensity_range.addItem(title,interval)
    display_form.addRow('亮度范围',intensity_range)
    gamma=QtWidgets.QDoubleSpinBox()
    gamma.setRange(.2,3.)
    gamma.setSingleStep(.1)
    gamma.setValue(1.)
    gamma.setToolTip('小于1提亮暗部；大于1压暗。1为默认。')
    display_form.addRow('Gamma（小于1更亮）',gamma)
    layout.addWidget(display_box)
    layout.addStretch(1)
    status = QtWidgets.QLabel()
    status.setWordWrap(True)
    layout.addWidget(status)
    done = QtWidgets.QPushButton('确认前景并保存返回（可不修改）')
    layout.addWidget(done)
    note = QtWidgets.QLabel('每例确认一次前景：机器范围合适可直接确认，也可修改或重画。\n没看完可关闭窗口保留草稿，不算已确认。不自动重拟合。')
    note.setWordWrap(True)
    layout.addWidget(note)
    viewer._annotation_dock = viewer.window.add_dock_widget(panel, area='right', name='标注工具')
    # A single role selector is the editing authority: read-only references
    # cannot become the selected paint layer via the ordinary layer list.
    viewer.window._qt_viewer.dockLayerList.hide()
    viewer.window._qt_viewer.dockLayerControls.hide()
    session = dict(viewer=viewer, layers=layers, selector=selector, brush=brush,
                   mode_buttons=mode_buttons, finished=False, visited=set(),
                   origin='machine_copy_unconfirmed' if seeded_machine else 'existing_or_empty',
                   status=status, done=done, resets=[],camera=camera,last_pointer_activity=monotonic())

    def update_display():
        image.data=stretched_image(display_source,stretch.currentData(),intensity_range.currentData())
        image.contrast_limits=(0,1)
        image.gamma=gamma.value()
        # Changing display must preserve the currently selected annotation/tool.

    stretch.currentIndexChanged.connect(update_display)
    intensity_range.currentIndexChanged.connect(update_display)
    gamma.valueChanged.connect(lambda value:setattr(image,'gamma',value))
    session.update(image=image,stretch=stretch,intensity_range=intensity_range,gamma=gamma)

    def sync_brush():
        # Camera zoom is screen pixels / image unit. Both the native cursor
        # and Labels.paint use this same image-space diameter, without moving
        # the mouse or changing operating-system mouse sensitivity.
        if session['finished']:
            return
        zoom=max(float(camera.zoom),1e-6)
        for key,layer in layers.items():
            if key!='center':
                layer.brush_size=max(1,int(round(brush.value()/zoom)))
        direct_brush.update_cursor()

    def set_mode(mode):
        key = selector.currentData()
        layer = layers[key]
        layer.visible = True
        viewer.layers.selection.active = layer
        if key == 'center':
            layer.mode = 'pan_zoom' if mode == 'pan_zoom' else 'select'
            mode_buttons['pan_zoom' if mode == 'pan_zoom' else 'paint'].setChecked(True)
            status.setText('当前：前景中心。拖动十字；需要平移时选“移动视野”。')
        else:
            layer.editable = True
            layer.selected_label = 1
            sync_brush()
            layer.mode = mode
            direct_brush.update_cursor()
            mode_buttons[mode].setChecked(True)
            status.setText('当前：'+selector.currentText()+'\n工具：'+mode_buttons[mode].text()+'；按住左键拖动即可。')
        viewer.window._qt_viewer.canvas.native.setFocus()

    def select_role(key):
        index=selector.findData(key)
        if index<0:
            return
        selector.blockSignals(True)
        selector.setCurrentIndex(index)
        selector.blockSignals(False)
        session['visited'].add(key)
        for name,layer in layers.items():
            layer.visible = name==key
        if reference is not None:
            reference.visible=show_reference.isChecked() and key=='foreground_extent'
        help_text.setText(next((meaning for name,_,_,meaning in MASK_ROLES if name==key),
                              '拖动十字到你判断的前景星系光学中心。'))
        copy.setVisible(key=='foreground_extent')
        mode_buttons['paint'].setText('拖动中心' if key=='center' else '画笔')
        for mode in ('paint','erase'):
            mode_buttons[mode].setEnabled(key!='center' or mode=='paint')
        brush.setEnabled(key!='center')
        undo.setEnabled(key!='center')
        set_mode('paint')

    def snapshot():
        payload={key:_native_to_fits_display(np.asarray(layers[key].data,bool)).copy()
                 for key,_,_,_ in MASK_ROLES}
        points=np.asarray(center.data,float)
        payload['center_xy']=(float(points[0,1]),_display_y_to_native(float(points[0,0]),h)) if points.shape==(1,2) else None
        on_draft(payload)
        return payload

    def finish(accepted=True):
        if session['finished']:
            return
        payload=snapshot()
        if accepted and not payload['foreground_extent'].any():
            status.setText('前景范围为空：请先画出前景；没看清时关闭保留草稿，不必确认。')
            return
        session['finished']=True
        direct_brush.close()
        camera.events.zoom.disconnect(on_zoom)
        timer.stop()
        idle_timer.stop()
        viewer.window._qt_viewer.canvas.native.removeEventFilter(idle_filter)
        viewer.window._qt_window.removeEventFilter(close_filter)
        timer.deleteLater()
        idle_timer.deleteLater()
        idle_filter.deleteLater()
        close_filter.deleteLater()
        viewer.window._qt_window.hide()
        on_finished(payload,accepted,set(session['visited']))

    def copy_machine():
        layer=layers['foreground_extent']
        if machine_region is None:
            status.setText('没有可用机器区域，请直接涂画。')
        elif np.any(layer.data):
            status.setText('已有标注，起稿不会覆盖它；可以用画笔补充、橡皮删减。')
        else:
            layer.data=np.array(_native_to_fits_display(machine_region),dtype=np.uint8,order='C',copy=True)
            session['origin']='saved_target_label_copy_requires_expert_confirmation'
            set_mode('paint')
            snapshot()

    def clear_foreground():
        layer=layers['foreground_extent']
        session['resets'].append(layer.data.copy())
        layer.data=np.zeros_like(layer.data)
        session['origin']='human_blank_redraw'
        set_mode('paint')
        snapshot()

    def undo_current():
        layer=layers[selector.currentData()]
        before=layer.data.copy()
        layer.undo()
        if selector.currentData()=='foreground_extent' and np.array_equal(before,layer.data) and session['resets']:
            layer.data=session['resets'].pop()

    def idle_snapshot():
        if (not session['finished']
                and monotonic()-session['last_pointer_activity']>=1.5
                and QtWidgets.QApplication.mouseButtons()==QtCore.Qt.MouseButton.NoButton):
            snapshot()

    class SaveAfterStroke(QtCore.QObject):
        def eventFilter(self,watched,event):
            if event.type() in (QtCore.QEvent.Type.MouseButtonPress,
                                QtCore.QEvent.Type.MouseMove,
                                QtCore.QEvent.Type.MouseButtonRelease,
                                QtCore.QEvent.Type.Wheel):
                session['last_pointer_activity']=monotonic()
                # A short pause between strokes is still active drawing.
                # Only run synchronous persistence once the pointer is idle.
                idle_timer.start(1800)
            elif event.type()==QtCore.QEvent.Type.Resize:
                QtCore.QTimer.singleShot(0,sync_brush)
            return direct_brush.handle(event)

    class SaveOnClose(QtCore.QObject):
        def eventFilter(self,watched,event):
            if event.type()==QtCore.QEvent.Type.Close and not session['finished']:
                event.ignore()
                finish(False)
                return True
            return False

    close_filter=SaveOnClose(viewer.window._qt_window)
    viewer.window._qt_window.installEventFilter(close_filter)
    timer=QtCore.QTimer(viewer.window._qt_window)
    timer.setInterval(2500)
    timer.timeout.connect(idle_snapshot)
    timer.start()
    idle_timer=QtCore.QTimer(viewer.window._qt_window)
    idle_timer.setSingleShot(True)
    idle_timer.timeout.connect(idle_snapshot)
    direct_brush=DirectBrushStroke(viewer.window._qt_viewer.canvas,viewer)
    session['direct_brush']=direct_brush
    idle_filter=SaveAfterStroke(viewer.window._qt_viewer.canvas.native)
    viewer.window._qt_viewer.canvas.native.installEventFilter(idle_filter)
    def on_zoom(event):
        sync_brush()
    camera.events.zoom.connect(on_zoom)
    selector.currentIndexChanged.connect(lambda:select_role(selector.currentData()))
    for mode,button in mode_buttons.items():
        button.clicked.connect(lambda checked=False,m=mode:set_mode(m))
    brush.valueChanged.connect(lambda value:sync_brush())
    undo.clicked.connect(undo_current)
    copy.clicked.connect(clear_foreground)
    show_reference.toggled.connect(lambda checked:setattr(reference,'visible',checked and selector.currentData()=='foreground_extent') if reference is not None else None)
    reset.clicked.connect(viewer.reset_view)
    done.clicked.connect(lambda:finish(True))
    session.update(select_role=select_role,set_mode=set_mode,snapshot=snapshot,finish=finish,
                   copy_machine=copy_machine,clear_foreground=clear_foreground,sync_brush=sync_brush,
                   timer=timer,close_filter=close_filter)
    viewer.reset_view()
    viewer.show(block=False)
    select_role(focus)
    # Set the writable paint layer AFTER all image/dock/show initialization.
    # Do not rely on the native layer list's current item or a zero label.
    QtCore.QTimer.singleShot(0,lambda:select_role(focus) if not session['finished'] else None)
    QtCore.QTimer.singleShot(0,lambda:idle_snapshot() if not session['finished'] else None)
    return session
