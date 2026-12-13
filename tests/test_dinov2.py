"""DINOv2 frozen-backbone + random-forest contracts.

The real backbone loads via torch.hub (network); tests monkeypatch
flyscope.models.dinov2.build_backbone with a tiny deterministic network.
"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import flyscope.models.dinov2 as dinov2


class TinyBackbone(torch.nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward_features(self, x):
        tokens = self.proj(x).flatten(2).transpose(1, 2)  # (N, patches, dim)
        cls = tokens.mean(dim=1, keepdim=True)  # stand-in CLS token
        return {"x_norm_clstoken": cls.squeeze(1), "x_norm_patchtokens": tokens}


def fake_build_backbone(name="dinov2_vits14_reg", device="cpu", weights_path=None):
    if name not in dinov2.BACKBONES:
        raise ValueError("unknown backbone")
    return TinyBackbone(dinov2.BACKBONES[name]["dim"])


class DinoV2Tests(unittest.TestCase):
    def setUp(self):
        self.original = dinov2.build_backbone
        dinov2.build_backbone = fake_build_backbone

    def tearDown(self):
        dinov2.build_backbone = self.original

    def test_descriptor_records_backbone_url_and_optional_weights_hash(self):
        meta = dinov2.descriptor("dinov2_vitb14_reg")
        self.assertEqual(meta["kind"], dinov2.KIND)
        self.assertEqual(meta["feature_dim"], 768)
        self.assertTrue(meta["weights_url"].startswith("https://"))
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "w.pth"
            weights.write_bytes(b"weights")
            meta = dinov2.descriptor("dinov2_vits14_reg", weights)
            self.assertEqual(meta["weights_sha256"], hashlib.sha256(b"weights").hexdigest())

    def test_worker_features_are_deterministic_and_normalized_shape(self):
        worker = dinov2.DinoV2Worker("dinov2_vits14_reg", device="cpu")
        images = [np.random.default_rng(i).integers(0, 255, (100, 90, 3), np.uint8) for i in range(5)]
        a = worker.extract(images, batch_size=2)
        b = worker.extract(images, batch_size=8)
        self.assertEqual(a.shape, (5, 2 * 384))
        np.testing.assert_allclose(a, b, rtol=1e-5)
        worker.close()

    def test_dinov2_rf_trains_and_evaluates_end_to_end(self):
        from tests.test_validation_protocol import annotated_grid
        from flyscope.training.comparison import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, test = annotated_grid(root / "fixture")
            out = root / "results"
            main(
                [
                    "compare",
                    "--train",
                    str(train),
                    "--test",
                    str(test),
                    "--architectures",
                    "dinov2-rf",
                    "--runs",
                    "all-annotated-wells",
                    "--cross-validation-folds",
                    "2",
                    "--epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--device",
                    "cpu",
                    "--output",
                    str(out),
                ]
            )
            checkpoint = out / "dinov2-rf" / "all-annotated-wells" / "fold-0"
            meta = json.loads((checkpoint / "model.json").read_text())
            self.assertEqual(meta["architecture"], "dinov2-rf")
            self.assertEqual(meta["dinov2_backbone"], "dinov2_vits14_reg")
            self.assertTrue((checkpoint / "forest.json").is_file())
            descriptor = json.loads((checkpoint / "dinov2.json").read_text())
            self.assertEqual(descriptor["kind"], dinov2.KIND)
            self.assertEqual(
                meta["pose_parent_sha256"],
                hashlib.sha256((checkpoint / "dinov2.json").read_bytes()).hexdigest(),
            )
            self.assertTrue((out / "summary.csv").is_file())
            from flyscope.models.runtime import SuiteModel

            model = SuiteModel(checkpoint / "model.json", device="cpu")
            self.assertEqual(model.kind, "dinov2-rf")
            model.close()


if __name__ == "__main__":
    unittest.main()
