# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
from PyInstaller.utils.hooks import collect_all

BASE = Path(SPECPATH).resolve().parent
CODI = BASE / "codi"

carpetes = [
    "EXP03",
    "PS01",
    "EXP05",
    "EXP06",
    "EXP07",
    "EXP08"
]

pathex = [
    str(CODI / carpeta)
    for carpeta in carpetes
]

datas = []
binaries = []
hiddenimports = []

for paquet in ("sounddevice", "soundfile"):

    d, b, h = collect_all(paquet)

    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [str(CODI / "EXP08/prototip_asr_v2_portable.py")],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "datasets",
        "peft",
        "tensorflow",
        "matplotlib",
        "pandas",
        "scipy",
        "IPython",
        "pytest"
    ],
    noarchive=False
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PrototipASR_V2",
    debug=False,
    strip=False,
    upx=False,
    console=False
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="PrototipASR_V2"
)
