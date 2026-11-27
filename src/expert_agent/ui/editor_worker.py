"""A warmed, persistent annotation process; scientific reruns belong to the UI queue."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import numpy as np
from qtpy import QtCore, QtWidgets

from ..cli import prepare_foreground_review
from ..vision.foreground_review import (
    _add_colored_labels,
    _create_napari_viewer,
    review_foreground_with_napari,
)


EVENT_PREFIX = "SL_EDITOR_EVENT "


def emit_event(event: str, **values) -> None:
    print(EVENT_PREFIX + json.dumps({"event": event, **values}, ensure_ascii=True), flush=True)


class EditorService(QtCore.QObject):
    command_received = QtCore.Signal(dict)

    def __init__(self, app, *, theme: str = "dark"):
        super().__init__()
        self.app = app
        self.request = None
        self.viewer = None
        self.theme = theme
        self.command_received.connect(self.handle_command)

    def warm(self) -> None:
        import napari

        started = time.perf_counter()
        self.viewer = _create_napari_viewer(napari, title="SL-agent", ui_theme=self.theme)
        # Exercise the same image, point and label machinery used by every
        # sample.  Dummy data is display-only and never saved as an annotation.
        dummy = np.arange(1024, dtype=np.float64).reshape(32, 32)
        self.viewer.add_image(dummy, contrast_limits=(0, 1023))
        self.viewer.add_image(dummy, visible=False)
        self.viewer.add_image(dummy, colormap="coolwarm", visible=False)
        self.viewer.add_image(np.zeros((32, 32, 3), dtype=np.uint8), rgb=True, visible=False)
        self.viewer.add_points(np.array([[16., 16.]]), symbol="ring", size=12)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[12:20, 12:20] = 1
        for color in ("#4FB1B2", "#71b0fd", "#fdc0e1"):
            _add_colored_labels(self.viewer, mask.copy(), name=color, opacity=.4, color=color)
        self.viewer.screenshot(canvas_only=True)
        self.viewer.layers.clear()
        emit_event("ready", warm_seconds=round(time.perf_counter() - started, 3))

    def handle_command(self, command: dict) -> None:
        if command.get("command") == "shutdown":
            if self.request is not None:
                self.viewer._sl_review_session["cancel"]()
            self.app.quit()
            return
        if command.get("command") != "open":
            return
        run_id = command.get("run_id")
        if self.request is not None:
            emit_event("failed", run_id=run_id, error="An annotation session is already open")
            return
        self.request = command
        started = time.perf_counter()
        try:
            args = argparse.Namespace(
                source=command["source"], output=command["output"],
                band="VIS", ring_inner=4., ring_outer=25., foreground_override=None,
            )
            _, output, _, image, prep, existing = prepare_foreground_review(args)
            review_foreground_with_napari(
                image, prep, output / "foreground_override.json", existing=existing,
                ui_theme=command.get("theme", self.theme),
                ui_language=command.get("language", "zh"),
                viewer=self.viewer,
                on_finished=self.finish,
            )
            emit_event("opened", run_id=run_id, open_seconds=round(time.perf_counter()-started, 3))
        except Exception as exc:
            self.request = None
            emit_event("failed", run_id=run_id, error=f"{type(exc).__name__}: {exc}")

    def finish(self, override, error) -> None:
        request = self.request
        self.request = None
        if request is None:
            return
        if error:
            emit_event(
                "cancelled" if error == "cancelled" else "failed",
                run_id=request["run_id"], error=error,
            )
        else:
            emit_event("accepted", run_id=request["run_id"], override_path=str(override.source_json))

    def read_commands(self) -> None:
        for line in sys.stdin:
            try:
                command = json.loads(line)
                if isinstance(command, dict):
                    self.command_received.emit(command)
            except ValueError:
                continue
        self.command_received.emit({"command": "shutdown"})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    service = EditorService(app, theme=args.theme)
    try:
        service.warm()
    except Exception as exc:
        emit_event("warm_failed", error=f"{type(exc).__name__}: {exc}")
        return 1
    threading.Thread(target=service.read_commands, daemon=True).start()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
