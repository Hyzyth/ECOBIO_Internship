"""Optional PoseForge (NeLy-EPFL) zero-label pose backend.

PoseForge (https://github.com/NeLy-EPFL/poseforge) estimates Drosophila 3D
keypoints from a single camera view using a model pretrained on NeuroMechFly
simulation renderings, so it needs no local anatomical labels. Its production
inference API is `poseforge.pose.keypoints3d.Pose2p5DModel` +
`Pose2p5DPipeline.inference`, expecting aligned single-fly frames resized to
the model's working size (256x256 in the released production models).

The package and its heavy dependencies (NeuroMechFly, pvio, ...) are NOT part
of requirements.txt; install them separately following the repository Wiki
(Installation / Step-by-step-pipeline). A model directory must contain
`poseforge.json`:

    {
      "kind": "flyscope-poseforge-pose",
      "schema_version": 1,
      "architecture_config": "production_models/keypoints3d/v2/configs/architecture.yaml",
      "checkpoint": "production_models/keypoints3d/v2/production_checkpoint.model.pth",
      "working_size": 256,
      "checkpoint_sha256": "...",            (optional but recommended)
      "architecture_config_sha256": "...",   (optional but recommended)
      "source_crop_preprocessing": "..."     (optional; must match --foreground)
    }

Paths are resolved relative to the model directory. Predictions use the same
record format as the SLEAP pose worker so pose features, quality screening and
the random forests are shared.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

KIND = "flyscope-poseforge-pose"
INSTALL_HINT = (
    "PoseForge is not installed in this environment. Install it from "
    "https://github.com/NeLy-EPFL/poseforge following its Wiki (Installation), "
    "including its production_models/keypoints3d checkpoints, then point "
    "--poseforge-model at a directory containing poseforge.json."
)


def available():
    if "poseforge" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("poseforge") is not None
    except (ImportError, ValueError):
        return False


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_model(root):
    root = Path(root).resolve()
    meta = json.loads((root / "poseforge.json").read_text())
    if meta.get("kind") != KIND or meta.get("schema_version") != 1:
        raise ValueError("Not a FlyScope PoseForge model directory (poseforge.json).")
    # A checkpoint copied next to a trained model records model_root so its
    # upstream files stay reachable without duplicating a large checkpoint.
    base = Path(meta.get("model_root") or root).resolve()
    for key, name in (
        ("checkpoint", "checkpoint"),
        ("architecture_config", "architecture config"),
    ):
        value = meta.get(key)
        if not value:
            raise ValueError(f"poseforge.json is missing its {name} path.")
        path = (base / value).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError(f"PoseForge {name} leaves the model directory or is missing.")
        expected = meta.get(key + "_sha256")
        if expected and sha(path) != expected:
            raise ValueError(f"PoseForge {name} does not match its recorded SHA-256.")
    meta["_root"] = str(root)
    meta["_checkpoint_path"] = str((base / meta["checkpoint"]).resolve())
    meta["_architecture_config_path"] = str((base / meta["architecture_config"]).resolve())
    return meta


class PoseForgeWorker:
    """Batch pose inference with the upstream PoseForge production model."""

    def __init__(self, model, device="cpu", minimum_confidence=0.05):
        if not available():
            raise ValueError(INSTALL_HINT)
        import torch
        import poseforge.pose.keypoints3d as keypoints3d
        from poseforge.neuromechfly import constants as nmf_constants

        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.minimum_confidence = minimum_confidence
        meta = read_model(model)
        self.root = Path(meta["_root"])
        self.working_size = int(meta.get("working_size", 256))
        self.nodes = meta.get("keypoint_names") or list(
            nmf_constants.keypoint_segments_canonical
        )
        self.model = keypoints3d.Pose2p5DModel.create_architecture_from_config(
            meta["_architecture_config_path"]
        )
        self.model.load_weights_from_config(
            keypoints3d.config.ModelWeightsConfig(model_weights=meta["_checkpoint_path"])
        )
        self.pipeline = keypoints3d.Pose2p5DPipeline(
            self.model,
            device=self.device,
            use_float16=self.device.type == "cuda",
        )
        self.meta = meta

    def predict(self, images, identities, batch_size=8):
        import cv2
        import numpy as np
        import torch

        output = []
        for offset in range(0, len(images), batch_size):
            batch = images[offset : offset + batch_size]
            frames = torch.stack(
                [
                    torch.from_numpy(
                        cv2.resize(im, (self.working_size, self.working_size))
                        .transpose(2, 0, 1)
                        .copy()
                    ).float()
                    / 255
                    for im in batch
                ]
            )
            result = self.pipeline.inference(frames)
            pred_xy = result["pred_xy"].float().cpu().numpy()
            conf_xy = result["conf_xy"].float().cpu().numpy()
            for identity, xy, conf in zip(
                identities[offset : offset + batch_size], pred_xy, conf_xy
            ):
                points = [
                    {
                        "x": float(x / self.working_size),
                        "y": float(y / self.working_size),
                        "score": float(c),
                        "visible": bool(c >= self.minimum_confidence),
                    }
                    for (x, y), c in zip(xy, conf)
                ]
                output.append({"id": identity, "nodes": self.nodes, "points": points})
        return output

    def close(self):
        pass
