#!/usr/bin/env python3
"""Build the FlyScope Windows executable with trained suite models bundled.

Usage (from the repository root, in the app environment plus
requirements-packaging.txt):

    python tools/build_exe.py --models-dir "C:\\Data\\run-4"

The output lands in dist/FlyScope/FlyScope.exe (or a single dist/FlyScope.exe
with --onefile). See docs/PACKAGING.md.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def suite_checkpoints(models_dir):
    found = []
    for path in sorted(Path(models_dir).rglob("model.json")):
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("kind") == "flyscope-suite-model":
            found.append((path.parent, meta.get("architecture")))
    return found


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models-dir",
        required=True,
        help="Run output directory containing the trained suite checkpoints (model.json files).",
    )
    p.add_argument(
        "--torch-home",
        default=os.environ.get(
            "TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch")
        ),
        help="Torch hub cache to bundle for offline DINOv2 (default: TORCH_HOME or ~/.cache/torch).",
    )
    p.add_argument("--onefile", action="store_true", help="Build a single FlyScope.exe instead of a folder.")
    p.add_argument("--dist", default=str(ROOT / "dist"), help="Output directory (default: dist/).")
    p.add_argument("--work", default=str(ROOT / "build"), help="PyInstaller work directory (default: build/).")
    args = p.parse_args(argv)

    if importlib.util.find_spec("PyInstaller") is None:
        p.error(
            "PyInstaller is not installed in this environment. "
            "Run: python -m pip install -r requirements-packaging.txt"
        )

    checkpoints = suite_checkpoints(args.models_dir)
    if not checkpoints:
        p.error(f"No flyscope-suite-model checkpoints (model.json) found under {args.models_dir}")
    print(f"Bundling {len(checkpoints)} suite checkpoint(s) from {args.models_dir}:")
    for path, architecture in checkpoints:
        print(f"  - {architecture}: {path.relative_to(args.models_dir)}")

    if any(architecture == "dinov2-rf" for _, architecture in checkpoints):
        hub = Path(args.torch_home) / "hub"
        repo = hub / "facebookresearch_dinov2_main"
        weights = list((hub / "checkpoints").glob("*.pth")) if (hub / "checkpoints").is_dir() else []
        if not repo.is_dir() or not weights:
            p.error(
                "A dinov2-rf checkpoint needs the DINOv2 hub cache for offline use, but "
                f"{hub} does not contain facebookresearch_dinov2_main/ and checkpoints/*.pth. "
                "Point --torch-home at the TORCH_HOME used during training."
            )
        print(f"Bundling offline DINOv2 hub cache from {hub}")

    env = dict(os.environ)
    env["FLYSCOPE_BUILD_MODELS_DIR"] = str(Path(args.models_dir).resolve())
    env["FLYSCOPE_BUILD_TORCH_HOME"] = str(Path(args.torch_home).resolve())
    if args.onefile:
        env["FLYSCOPE_BUILD_ONEFILE"] = "1"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(ROOT / "packaging" / "flyscope.spec"),
        "--distpath",
        args.dist,
        "--workpath",
        args.work,
        "--noconfirm",
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, env=env, check=True, cwd=str(ROOT))
    exe = Path(args.dist) / ("FlyScope.exe" if args.onefile else "FlyScope" / "FlyScope.exe")
    print(f"Done: {exe}")


if __name__ == "__main__":
    main()
