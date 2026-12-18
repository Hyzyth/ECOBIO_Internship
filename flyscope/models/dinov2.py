"""Frozen DINOv2 backbone used as a directly-injectable feature extractor.

DINOv2 (facebookresearch/dinov2) needs only PyTorch — already a project
dependency — so unlike PoseForge it introduces no new heavy packages or
version conflicts. Its self-supervised features are robust to domain shift and
low resolution, which suits pixelated well crops with many poses. The backbone
stays frozen; coma/awake classification is done by the random forests on top,
exactly like sleap-rf.

Weights load through torch.hub ('facebookresearch/dinov2', pinned release) or
from a local checkout via FLYSCOPE_DINOV2_DIR, with optional FLYSCOPE_DINOV2_WEIGHTS
for fully offline use. Checkpoints record the backbone name, weights URL and
SHA-256 in dinov2.json instead of copying the ~90 MB weights.
"""

import hashlib
import json
import os
from pathlib import Path

KIND = "flyscope-dinov2-features"
HUB_REPO = "facebookresearch/dinov2"

BACKBONES = {
    "dinov2_vits14": {
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "dim": 384,
    },
    "dinov2_vits14_reg": {
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg_pretrain.pth",
        "dim": 384,
    },
    "dinov2_vitb14": {
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "dim": 768,
    },
    "dinov2_vitb14_reg": {
        "url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg_pretrain.pth",
        "dim": 768,
    },
}
DEFAULT_BACKBONE = "dinov2_vits14_reg"
INPUT_SIZE = 224  # 14x14 patch grid at patch size 14


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_backbone(name=DEFAULT_BACKBONE, device="cpu", weights_path=None):
    """Load a frozen DINOv2 backbone. Extracted for tests (monkeypatchable)."""
    if name not in BACKBONES:
        raise ValueError(
            f"Unknown DINOv2 backbone {name!r}; choose from {sorted(BACKBONES)}."
        )
    import torch

    repo = os.environ.get("FLYSCOPE_DINOV2_DIR")
    if weights_path and not Path(weights_path).is_file():
        # A checkpoint recorded on another machine can point at a weights file
        # that does not exist here; fall back to the hub cache instead.
        weights_path = None
    if weights_path is None:
        weights_path = os.environ.get("FLYSCOPE_DINOV2_WEIGHTS")
    if weights_path:
        weights_path = Path(weights_path).resolve()
        if not weights_path.is_file():
            raise ValueError(f"DINOv2 weights not found: {weights_path}")
        if repo:
            model = torch.hub.load(repo, name, source="local", pretrained=False)
        else:
            model = torch.hub.load(HUB_REPO, name, pretrained=False)
        model.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True)
        )
    elif repo:
        model = torch.hub.load(repo, name, source="local")
    else:
        model = torch.hub.load(HUB_REPO, name)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")))


def descriptor(name=DEFAULT_BACKBONE, weights_path=None):
    meta = {
        "kind": KIND,
        "schema_version": 1,
        "backbone": name,
        "weights_url": BACKBONES[name]["url"],
        "feature_dim": BACKBONES[name]["dim"],
        "features": "frozen DINOv2 CLS token concatenated with the mean patch token",
        "input_size": INPUT_SIZE,
    }
    if weights_path:
        meta["weights_path"] = str(Path(weights_path).resolve())
        meta["weights_sha256"] = sha(weights_path)
    return meta


def read_descriptor(root):
    meta = json.loads((Path(root) / "dinov2.json").read_text())
    if meta.get("kind") != KIND or meta.get("schema_version") != 1:
        raise ValueError("Not a FlyScope DINOv2 feature descriptor (dinov2.json).")
    if meta.get("backbone") not in BACKBONES:
        raise ValueError(f"Unknown DINOv2 backbone {meta.get('backbone')!r}.")
    return meta


class DinoV2Worker:
    """Batch frozen-backbone feature extraction over RGB well crops."""

    def __init__(self, backbone=DEFAULT_BACKBONE, device="cpu", weights_path=None):
        import torch

        self.backbone_name = backbone
        self.device = torch.device(
            device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = build_backbone(backbone, self.device, weights_path)
        self.dim = BACKBONES[backbone]["dim"]

    def extract(self, images, batch_size=8):
        import cv2
        import numpy as np
        import torch

        normalize = None
        try:
            from torchvision import transforms

            normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
        except ImportError:
            pass
        out = []
        with torch.inference_mode():
            for offset in range(0, len(images), batch_size):
                batch = images[offset : offset + batch_size]
                tensors = torch.stack(
                    [
                        torch.from_numpy(
                            cv2.resize(im, (INPUT_SIZE, INPUT_SIZE)).transpose(2, 0, 1).copy()
                        ).float()
                        / 255
                        for im in batch
                    ]
                ).to(self.device)
                if normalize is not None:
                    tensors = normalize(tensors)
                features = self.model.forward_features(tensors)
                if isinstance(features, dict):
                    cls = features["x_norm_clstoken"]
                    patches = features["x_norm_patchtokens"].mean(dim=1)
                else:
                    cls = features[:, 0]
                    patches = features[:, 1:].mean(dim=1)
                out.append(
                    torch.cat([cls, patches], dim=1).float().cpu().numpy()
                )
        return np.concatenate(out, axis=0) if out else np.zeros((0, 2 * self.dim), np.float32)

    def extract_tokens(self, images, batch_size=8):
        """Return (cls_tokens, patch_tokens): (N, dim) and (N, P, dim)."""
        import cv2
        import numpy as np
        import torch

        cls_out, patch_out = [], []
        with torch.inference_mode():
            for offset in range(0, len(images), batch_size):
                batch = images[offset : offset + batch_size]
                tensors = torch.stack(
                    [
                        torch.from_numpy(
                            cv2.resize(im, (INPUT_SIZE, INPUT_SIZE)).transpose(2, 0, 1).copy()
                        ).float()
                        / 255
                        for im in batch
                    ]
                ).to(self.device)
                features = self.model.forward_features(tensors)
                if isinstance(features, dict):
                    cls_out.append(features["x_norm_clstoken"].float().cpu().numpy())
                    patch_out.append(features["x_norm_patchtokens"].float().cpu().numpy())
                else:
                    cls_out.append(features[:, 0].float().cpu().numpy())
                    patch_out.append(features[:, 1:].float().cpu().numpy())
        return np.concatenate(cls_out), np.concatenate(patch_out)

    def close(self):
        pass
