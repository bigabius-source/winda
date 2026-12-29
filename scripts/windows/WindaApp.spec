# PyInstaller onedir bundle for the complete Winda runtime.
# Build from the repository root: pyinstaller --clean --noconfirm scripts/windows/WindaApp.spec
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))

from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = []

for package in (
    "local",
    "chromadb",
    "onnxruntime",
    "ollama",
    "playwright",
    "PySide6",
    "zmq",
    "pydantic",
    "fastapi",
    "uvicorn",
    "websockets",
    "httpx",
    "yaml",
    "bs4",
    "pypdf",
    "ddgs",
    "multipart",
):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

a = Analysis(
    [str(Path.cwd() / "src" / "local" / "windows_app.py")],
    pathex=[str(Path.cwd() / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib"],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="WindaApp",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="WindaApp",
)
