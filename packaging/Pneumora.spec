# -*- mode: python ; coding: utf-8 -*-
import os
from PyInstaller.utils.hooks import collect_submodules

def _safe_submodules(pkg):
    return [
        m for m in collect_submodules(pkg)
        if ".tests" not in m and not m.endswith(".tests") and ".testing" not in m
    ]

SPEC_DIR = os.path.abspath(SPECPATH)
ROOT_DIR = os.path.abspath(os.path.join(SPEC_DIR, ".."))

datas = [
    (os.path.join(ROOT_DIR, "frontend", "out"), "frontend_out"),
    (os.path.join(ROOT_DIR, "pneumonia_efficientnetb0_finetuned.keras"), "."),
    (os.path.join(ROOT_DIR, "test_evaluation_results.json"), "."),
    (os.path.join(ROOT_DIR, "training_history_stage1.json"), "."),
    (os.path.join(ROOT_DIR, "training_history_stage2.json"), "."),
    (os.path.join(ROOT_DIR, "plots", "accuracy_finetune.png"), "plots"),
    (os.path.join(ROOT_DIR, "plots", "loss_finetune.png"), "plots"),
    (os.path.join(ROOT_DIR, "plots", "confusion_matrix.png"), "plots"),
    (os.path.join(ROOT_DIR, "plots", "roc_curve.png"), "plots"),
]

# Include the 5 benchmark sample X-rays (~934 KB total) so quick-load samples work offline
sample_files = [
    (os.path.join(ROOT_DIR, "archive (5)", "Pneumonia_Chest_Xray", "NORMAL", "IM-0003-0001.jpeg"), os.path.join("processed_dataset", "test", "NORMAL")),
    (os.path.join(ROOT_DIR, "archive (5)", "Pneumonia_Chest_Xray", "NORMAL", "IM-0017-0001.jpeg"), os.path.join("processed_dataset", "test", "NORMAL")),
    (os.path.join(ROOT_DIR, "archive (5)", "Pneumonia_Chest_Xray", "PNEUMONIA", "person1004_bacteria_2935.jpeg"), os.path.join("processed_dataset", "test", "PNEUMONIA")),
    (os.path.join(ROOT_DIR, "archive (5)", "Pneumonia_Chest_Xray", "PNEUMONIA", "person100_bacteria_481.jpeg"), os.path.join("processed_dataset", "test", "PNEUMONIA")),
    (os.path.join(ROOT_DIR, "archive (5)", "Pneumonia_Chest_Xray", "PNEUMONIA", "person1030_virus_1722.jpeg"), os.path.join("processed_dataset", "test", "PNEUMONIA")),
]
for src, dst in sample_files:
    if os.path.exists(src):
        datas.append((src, dst))

hiddenimports = [
    "utils",
    "gradcam",
    "backend",
    "backend.api",
    "fastapi",
    "starlette",
    "starlette.responses",
    "starlette.middleware",
    "starlette.middleware.cors",
    "pydantic",
    "anyio",
    "anyio._backends",
    "anyio._backends._asyncio",
    "h11",
    "python_multipart",
    "multipart",
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "PIL",
    "PIL.Image",
    "cv2",
    "numpy",
    "h5py",
    "keras",
    "tensorflow",
    "absl",
    "google.protobuf",
    "ml_dtypes",
    "optree",
    "namex",
    "rich",
    "wrapt",
    "packaging",
]
for _pkg in ("numpy", "h5py", "keras", "uvicorn", "fastapi", "starlette", "pydantic", "anyio", "PIL", "cv2"):
    hiddenimports.extend(_safe_submodules(_pkg))

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "scipy",
    "pandas",
    "sklearn",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "plotly",
    "altair",
    "pydeck",
    "statsmodels",
    "streamlit",
    "tensorboard",
    "tensorboard_data_server",
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter",
    "jupyterlab",
    "notebook",
    "pytest",
    "playwright",
    "catboost",
    "xgboost",
    "polars",
    "pyarrow",
    "pymupdf",
    "fitz",
    "ultralytics",
    "openai",
    "litellm",
    "sympy",
    "nltk",
    "networkx",
    "sqlalchemy",
    "lxml",
    "cryptography",
    "botocore",
    "boto3",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "kivy",
]

a = Analysis(
    [os.path.join(SPEC_DIR, "pneumora_launcher.py")],
    pathex=[ROOT_DIR, SPEC_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Filter out massive non-runtime files (C++ headers, static libs, profiler, ffmpeg, test suites)
DROP_PATH_SUBSTRINGS = (
    "tensorflow\\include",
    "tensorflow/include",
    "opencv_videoio_ffmpeg",
    "pillow_avif",
    "\\include\\",
    "/include/",
    "\\tests\\",
    "/tests/",
)

DROP_EXTENSIONS = (".lib", ".a", ".h", ".hpp", ".pdb", ".cmake")

def _keep_entry(entry):
    dest_name = entry[0].lower()
    src_name = entry[1].lower()
    for sub in DROP_PATH_SUBSTRINGS:
        if sub in dest_name or sub in src_name:
            return False
    if dest_name.endswith(DROP_EXTENSIONS) or src_name.endswith(DROP_EXTENSIONS):
        return False
    return True

a.binaries = [x for x in a.binaries if _keep_entry(x)]
a.datas = [x for x in a.datas if _keep_entry(x)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Pneumora",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(SPEC_DIR, "pneumora.ico"),
)
