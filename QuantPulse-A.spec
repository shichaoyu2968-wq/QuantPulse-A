# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for QuantPulse-A Windows Desktop (--onedir)."""

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

datas = [
    ("app.py", "."),
    ("data_loader.py", "."),
    ("technical.py", "."),
    ("scanner.py", "."),
    ("timeseries.py", "."),
    ("options_engine.py", "."),
    ("scoring_model.py", "."),
    ("sector_engine.py", "."),
    ("short_term_engine.py", "."),
]
binaries = []
hiddenimports = [
    "app",
    "data_loader",
    "technical",
    "scanner",
    "timeseries",
    "options_engine",
    "scoring_model",
    "sector_engine",
    "short_term_engine",
    "jinja2",
    "pandas.io.formats.style",
    "openpyxl",
    "lxml",
    "lxml.etree",
    "lxml._elementpath",
    "bs4",
    "html5lib",
    "xlrd",
    "tqdm",
    "tornado",
    "requests",
    "urllib3",
    "certifi",
    "packaging",
    "click",
    "blinker",
    "cachetools",
    "tenacity",
    "toml",
    "PIL",
    "google.protobuf",
    "pyarrow",
    "pyarrow.vendored.version",
]

# Full collection for Streamlit, visualization, online data, and econometrics stacks
FULL_COLLECT_PACKAGES = [
    "streamlit",
    "altair",
    "pydeck",
    "plotly",
    "akshare",
    "curl_cffi",
    "certifi",
    "arch",
    "statsmodels",
    "formulaic",
    "patsy",
    "scipy",
    "pyarrow",
]

for pkg in FULL_COLLECT_PACKAGES:
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_binaries
        hiddenimports += pkg_hidden
    except Exception:
        pass

# Optional native JS engine used by select AkShare endpoints
for opt_pkg in ("py_mini_racer", "mini_racer"):
    try:
        datas += collect_data_files(opt_pkg)
        binaries += collect_dynamic_libs(opt_pkg)
        hiddenimports += collect_submodules(opt_pkg)
    except Exception:
        pass

# Explicit metadata copies required by importlib.metadata.version() at runtime
METADATA_PACKAGES = [
    "streamlit",
    "akshare",
    "arch",
    "statsmodels",
    "plotly",
    "scipy",
    "pandas",
    "numpy",
    "pyarrow",
    "altair",
    "pydeck",
    "curl_cffi",
    "formulaic",
    "patsy",
    "requests",
    "tqdm",
    "packaging",
    "rich",
    "pillow",
    "jinja2",
    "tornado",
]

for meta_pkg in METADATA_PACKAGES:
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

hiddenimports = sorted(set(hiddenimports))

# Exclude heavy unrelated Anaconda packages to keep build clean and compact
EXCLUDES = [
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "tkinter",
    "IPython",
    "jupyter",
    "jupyterlab",
    "notebook",
    "sphinx",
    "pytest",
    "spyder",
    "bokeh",
    "dask",
    "distributed",
    "matplotlib",
    "seaborn",
    "torch",
    "tensorflow",
    "cv2",
    "sklearn",
    "sympy",
    "numba",
]

a = Analysis(
    ["run_desktop.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="QuantPulse-A",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="QuantPulse-A",
)
