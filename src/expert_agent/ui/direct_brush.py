"""Immediate Qt strokes for the single-view 2-D annotation editor."""
from qtpy import QtCore,QtGui
import math


class DirectBrushStroke:
    def __init__(self,canvas,viewer):
        self.canvas=canvas
        self.viewer=viewer
        self.layer=None
        self.history=None
        self.last=None

    def update_cursor(self):
        layer=self.viewer.layers.selection.active
        if layer is None or layer._type_string!='labels' or str(layer.mode) not in ('paint','erase'):
            return
        # A native cursor follows the system pointer without waiting for an
        # OpenGL frame. Its ring uses the actual (pixel-quantized) brush size.
        self.viewer.cursor.style='standard'
        diameter=max(1.,float(layer.brush_size*self.viewer.scene.camera.zoom))
        side=int(math.ceil(diameter))+6
        ratio=self.canvas.native.devicePixelRatioF()
        pixmap=QtGui.QPixmap(int(math.ceil(side*ratio)),int(math.ceil(side*ratio)))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter=QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect=QtCore.QRectF((side-diameter)/2,(side-diameter)/2,diameter,diameter)
        painter.setPen(QtGui.QPen(QtCore.Qt.GlobalColor.black,3))
        painter.drawEllipse(rect)
        painter.setPen(QtGui.QPen(QtCore.Qt.GlobalColor.white,1))
        painter.drawEllipse(rect)
        painter.end()
        self.canvas.native.setCursor(QtGui.QCursor(pixmap,side//2,side//2))

    def coordinate(self,event):
        pos=event.position()
        point=(pos.x(),pos.y())
        view=self.canvas._get_viewbox_at(point)[0]
        return self.canvas._map_canvas2world(point,view) if view is not None else None

    def close(self):
        if self.history is not None:
            self.history.__exit__(None,None,None)
        self.layer=self.history=self.last=None

    def handle(self,event):
        kind=event.type()
        if kind==QtCore.QEvent.Type.MouseButtonPress:
            layer=self.viewer.layers.selection.active
            if (event.button()!=QtCore.Qt.MouseButton.LeftButton
                    or event.modifiers()!=QtCore.Qt.KeyboardModifier.NoModifier
                    or layer is None or layer._type_string!='labels'
                    or str(layer.mode) not in ('paint','erase') or not layer.editable):
                return False
            self.close()
            self.layer=layer
            self.value=0 if str(layer.mode)=='erase' else layer.selected_label
            self.history=layer.block_history()
            self.history.__enter__()
            self.last=self.coordinate(event)
            layer._draw(self.value,self.last,self.last)
            return True
        if self.layer is None:
            return False
        if kind==QtCore.QEvent.Type.MouseMove:
            current=self.coordinate(event)
            self.layer._draw(self.value,self.last,current)
            self.last=current
            return True
        if kind==QtCore.QEvent.Type.MouseButtonRelease and event.button()==QtCore.Qt.MouseButton.LeftButton:
            try:
                current=self.coordinate(event)
                self.layer._draw(self.value,self.last,current)
            finally:
                self.close()
            return True
        return False
