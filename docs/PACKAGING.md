# Packaging FlyScope as a Windows `.exe`

`tools/build_exe.py` bundles the web app **plus your trained suite checkpoints** into a
standalone Windows executable. The original CNN weights in `models/legacy/` are **not**
included — only the suite models you point it at (e.g. the six checkpoints of the last
run). The DINOv2 backbone is bundled from the torch hub cache, so the `.exe` also works
fully offline for `dinov2-rf` (its checkpoint only stores the `dinov2.json` descriptor,
not the ~90 MB backbone weights).

## Build (on the Windows PC that has the trained models)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-packaging.txt
python tools/build_exe.py --models-dir "C:\Users\Shini\Projects\ETUDES\FAC\M1_2_IAA_2025_2027\M2IA_2026_2027\ECOBIO_Internship\DATA\comparison-full-run4" --onefile
```

- `--models-dir` is the run output directory that contains the six checkpoint folders
  (each with a `model.json` of kind `flyscope-suite-model`). The build prints every
  checkpoint it bundles, with its architecture.
- `--onefile` produces a single `dist\FlyScope.exe` — the models are bundled as data
  files either way, so nothing model-related breaks. Trade-off: with PyTorch inside,
  the single file is several GB and unpacks to the temp folder on every launch, so
  startup is slower than the default `dist\FlyScope\` folder. Drop the flag if you
  prefer a folder with `FlyScope.exe` inside.
- `--torch-home` defaults to `TORCH_HOME` or `%USERPROFILE%\.cache\torch`; it must be
  the cache used during training so the DINOv2 backbone (`hub/facebookresearch_dinov2_main`
  + `hub/checkpoints/*.pth`) can be bundled for offline use.

## Run

Double-click `FlyScope.exe` (or run it from a terminal), then open
<http://127.0.0.1:5000>. The bundled models appear in the model picker automatically;
no `FLYSCOPE_SUITE_MODELS_DIR` needs to be set. Inference defaults to CPU — set
`FLYSCOPE_INFERENCE_DEVICE=cuda` before starting the exe to use a GPU.

## Giving the `.exe` to someone else

The single-file build is self-contained: app, browser UI, the bundled suite models
(including the `sleap-rf` pose sub-model) and the DINOv2 backbone weights all ship
inside `FlyScope.exe`, and it works fully offline. The recipient needs no Python, no
environment variables and no model files. Handover notes:

- Windows only; as an unsigned executable it triggers SmartScreen — use
  "More info → Run anyway".
- Port 5000 must be free; the app opens <http://127.0.0.1:5000>.
- CPU inference by default; set `FLYSCOPE_INFERENCE_DEVICE=cuda` on a machine with an
  NVIDIA driver for GPU inference.
- One-file builds unpack the whole bundle to `%TEMP%` on every launch (the inference
  worker unpacks it once more), so the target PC needs that much free temp space and
  startup is slower. If that is a problem, build without `--onefile` and zip the
  `dist\FlyScope\` folder instead — equally self-contained, faster to start.
- Only the bundled suite models are included; the legacy CNNs in `models/legacy/` are
  deliberately left out.

## How it works

- `packaging/launcher.py` is the exe entry point. It points
  `FLYSCOPE_SUITE_MODELS_DIR` at the bundled `models/` folder and `TORCH_HOME` at the
  bundled `torch_home/`, then starts the Flask app. When the exe is started with
  `--flyscope-worker`, it runs the model inference worker instead;
  `flyscope/models/adapter.py` spawns it that way when frozen (`sys.frozen`).
- `packaging/flyscope.spec` is the PyInstaller spec; `tools/build_exe.py` validates the
  models directory and invokes PyInstaller with it. Build output goes to `dist/` and
  `build/`, both already git-ignored.
