# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec. Must stay --onedir (COLLECT): the program starts itself as a render worker."""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
WIN = sys.platform.startswith("win")

datas = [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "eunomos" / "recipe" / "schema.json"), "eunomos/recipe"),
    (str(ROOT / "eunomos" / "templates"), "eunomos/templates"),
    (str(ROOT / "eunomos" / "gui" / "theme"), "eunomos/gui/theme"),
]

binaries, hiddenimports = [], ["mido.backends.rtmidi", "PySide6.QtSvg"]
for pkg in ("soundfile", "_soundfile_data", "sounddevice", "_sounddevice_data", "pedalboard"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass
for pkg in ("eunomos", "pedalboard"):
    hiddenimports += collect_submodules(pkg)

a = Analysis(
    [str(ROOT / "eunomos" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        "tkinter", "matplotlib", "pytest", "pytestqt", "torch", "transformers", "IPython", "PIL",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtPdf",
        "PySide6.QtPdfWidgets", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets",
        "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtMultimedia", "PySide6.QtSql",
        "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.Qt3DCore",
    ],
)
# Qt parts that the hooks bring along but a widgets program never loads.
UNUSED = ("opengl32sw", "qt6quick", "qt6qml", "qt6pdf", "qt6virtualkeyboard", "d3dcompiler", "qt6webengine")
a.binaries = [b for b in a.binaries if not Path(b[0]).name.lower().startswith(UNUSED)]
a.datas = [d for d in a.datas if "translations" not in d[0] or "zh_TW" in d[0] or "PySide6" not in d[0]]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Eunomos",
    upx=False,
    console=not WIN or os.environ.get("EUNOMOS_CONSOLE") == "1",
    icon=str(ROOT / "packaging" / "Eunomos.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="Eunomos")
