# PyInstaller spec for the FlyScope executable. Build via tools/build_exe.py,
# which sets FLYSCOPE_BUILD_MODELS_DIR (trained suite checkpoints to bundle)
# and optionally FLYSCOPE_BUILD_TORCH_HOME (torch hub cache for offline DINOv2)
# and FLYSCOPE_BUILD_ONEFILE=1 for a single-file executable.
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
MODELS_DIR = os.environ.get("FLYSCOPE_BUILD_MODELS_DIR", "")
TORCH_HOME = os.environ.get(
    "FLYSCOPE_BUILD_TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch")
)
ONEFILE = os.environ.get("FLYSCOPE_BUILD_ONEFILE", "") == "1"

datas = [
    (os.path.join(ROOT, "frontend"), "frontend"),
    (os.path.join(ROOT, "flyscope", "data", "format.py"), os.path.join("flyscope", "data")),
]
if MODELS_DIR:
    datas.append((MODELS_DIR, "models"))
hub_dir = os.path.join(TORCH_HOME, "hub")
if os.path.isdir(hub_dir):
    datas.append((hub_dir, os.path.join("torch_home", "hub")))

torch_datas, torch_binaries, torch_hidden = collect_all("torch")
tv_datas, tv_binaries, tv_hidden = collect_all("torchvision")
hiddenimports = (
    ["tools.suite_worker"]
    + torch_hidden
    + tv_hidden
    + collect_submodules("sleap_nn")
)
datas += torch_datas + tv_datas + collect_data_files("sleap_nn")

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[ROOT],
    binaries=torch_binaries + tv_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "h5py", "keras", "tensorflow"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="FlyScope",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="FlyScope",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="FlyScope",
    )
