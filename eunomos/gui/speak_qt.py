"""選英文的時候，Qt 要顯示的字先經過 `speak.tr`。只換一次；選中文就完全不碰。

輸入框裡的字（`QLineEdit.setText`、`setPlainText`）不換：那是使用者自己的字。
"""

from __future__ import annotations

import functools
from typing import Any

from PySide6 import QtGui, QtWidgets as W

from eunomos.speak import tr

_done = False

METHODS: dict[Any, tuple[str, ...]] = {
    W.QWidget: ("setWindowTitle", "setToolTip", "setStatusTip", "setAccessibleName", "setAccessibleDescription"),
    W.QLabel: ("__init__", "setText"),
    W.QAbstractButton: ("setText",),
    W.QPushButton: ("__init__",), W.QToolButton: (), W.QCheckBox: ("__init__",), W.QRadioButton: ("__init__",),
    W.QGroupBox: ("__init__", "setTitle"),
    W.QLineEdit: ("setPlaceholderText",), W.QTextEdit: ("setPlaceholderText",),
    W.QPlainTextEdit: ("setPlaceholderText", "appendPlainText"),
    W.QComboBox: ("addItem", "addItems", "insertItem", "setItemText", "setCurrentText", "findText", "setPlaceholderText"),
    W.QListWidget: ("addItem", "addItems"), W.QListWidgetItem: ("__init__", "setText"),
    W.QTableWidgetItem: ("__init__", "setText"), W.QTreeWidgetItem: ("setText",),
    W.QAbstractSpinBox: ("setSpecialValueText",), W.QSpinBox: ("setSuffix", "setPrefix"), W.QDoubleSpinBox: ("setSuffix", "setPrefix"),
    W.QFormLayout: ("addRow",), W.QDialogButtonBox: ("addButton",), W.QStatusBar: ("showMessage",), W.QDockWidget: ("__init__", "setWindowTitle"),
    W.QMenu: ("__init__", "addAction", "addMenu", "addSection", "setTitle"), W.QTabWidget: ("addTab",),
    W.QMessageBox: ("setText", "setInformativeText", "setDetailedText"),
    QtGui.QAction: ("__init__", "setText", "setToolTip"),
    QtGui.QPainter: ("drawText",),
    QtGui.QFontMetrics: ("horizontalAdvance", "elidedText", "boundingRect", "size"),
    QtGui.QFontMetricsF: ("horizontalAdvance", "elidedText", "boundingRect", "size"),
}
STATICS: dict[Any, tuple[str, ...]] = {
    W.QMessageBox: ("question", "warning", "information", "critical"),
    W.QInputDialog: ("getText", "getDouble", "getInt", "getMultiLineText"),
    W.QFileDialog: ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"),
    W.QToolTip: ("showText",),
}


def _turn(x: Any) -> Any:
    if isinstance(x, str):
        return tr(x)
    return [tr(i) if isinstance(i, str) else i for i in x] if isinstance(x, list) else x


def _spoken(fn: Any) -> Any:
    @functools.wraps(fn, assigned=("__name__", "__doc__"), updated=())
    def call(*args: Any, **kw: Any) -> Any:
        return fn(*map(_turn, args), **{k: _turn(v) for k, v in kw.items()})

    return call


def _get_item(fn: Any) -> Any:
    def call(parent: Any, title: str, label: str, items: list[str], *rest: Any, **kw: Any) -> tuple[str, bool]:
        shown = [tr(i) for i in items]
        got, ok = fn(parent, tr(title), tr(label), shown, *rest, **kw)
        return items[shown.index(got)] if got in shown else got, ok

    return call


def use_english() -> None:
    global _done
    if _done:
        return
    _done = True
    for cls, names in METHODS.items():
        for name in names:
            setattr(cls, name, _spoken(getattr(cls, name)))
    for cls, names in STATICS.items():
        for name in names:
            setattr(cls, name, staticmethod(_spoken(getattr(cls, name))))
    W.QInputDialog.getItem = staticmethod(_get_item(W.QInputDialog.getItem))
