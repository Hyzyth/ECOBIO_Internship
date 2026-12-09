"""PoseForge backend contracts with a stubbed upstream package.

The real poseforge package (NeLy-EPFL/poseforge) is an optional, heavy
dependency; these tests inject a minimal fake module tree with the same
production inference API (Pose2p5DModel / Pose2p5DPipeline.inference).
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch


def install_fake_poseforge():
    nodes = [f"leg{i}Tip" for i in range(6)] + ["head", "thorax"]

    class FakeModel:
        @classmethod
        def create_architecture_from_config(cls, path):
            assert Path(path).is_file()
            return cls()

        def load_weights_from_config(self, weights_config):
            assert Path(weights_config.model_weights).is_file()

    class FakeWeightsConfig:
        def __init__(self, model_weights=None, feature_extractor_weights=None):
            self.model_weights = model_weights
            self.feature_extractor_weights = feature_extractor_weights

    class FakePipeline:
        def __init__(self, model, device="cpu", use_float16=False):
            self.model = model

        def inference(self, frames):
            n = frames.shape[0]
            k = len(nodes)
            size = frames.shape[-1]
            # Deterministic "pose": keypoint i at a spread grid position.
            xs = torch.linspace(0.1, 0.9, k) * size
            pred_xy = torch.stack(
                [torch.stack([xs, torch.full((k,), 0.5 * size)], dim=1)] * n
            )
            conf_xy = torch.full((n, k), 0.9)
            return {"pred_xy": pred_xy, "conf_xy": conf_xy}

    keypoints3d = types.ModuleType("poseforge.pose.keypoints3d")
    keypoints3d.Pose2p5DModel = FakeModel
    keypoints3d.Pose2p5DPipeline = FakePipeline
    keypoints3d.config = types.SimpleNamespace(ModelWeightsConfig=FakeWeightsConfig)
    constants = types.ModuleType("poseforge.neuromechfly.constants")
    constants.keypoint_segments_canonical = nodes
    neuromechfly = types.ModuleType("poseforge.neuromechfly")
    neuromechfly.constants = constants
    pose = types.ModuleType("poseforge.pose")
    pose.keypoints3d = keypoints3d
    package = types.ModuleType("poseforge")
    package.pose = pose
    package.neuromechfly = neuromechfly
    sys.modules.update(
        {
            "poseforge": package,
            "poseforge.pose": pose,
            "poseforge.pose.keypoints3d": keypoints3d,
            "poseforge.neuromechfly": neuromechfly,
            "poseforge.neuromechfly.constants": constants,
        }
    )
    return nodes


def make_model_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "ckpt.pth").write_bytes(b"fake-weights")
    (root / "arch.yaml").write_text("n_keypoints: 8\n")
    meta = {
        "kind": "flyscope-poseforge-pose",
        "schema_version": 1,
        "architecture_config": "arch.yaml",
        "checkpoint": "ckpt.pth",
        "working_size": 64,
        "checkpoint_sha256": hashlib.sha256(b"fake-weights").hexdigest(),
        "architecture_config_sha256": hashlib.sha256(b"n_keypoints: 8\n").hexdigest(),
    }
    (root / "poseforge.json").write_text(json.dumps(meta))
    return root


class PoseForgeTests(unittest.TestCase):
    def setUp(self):
        self.nodes = install_fake_poseforge()

    def tearDown(self):
        for name in list(sys.modules):
            if name.startswith("poseforge"):
                del sys.modules[name]

    def test_read_model_validates_hashes_and_paths(self):
        from flyscope.models.poseforge import read_model

        with tempfile.TemporaryDirectory() as tmp:
            root = make_model_dir(Path(tmp) / "model")
            meta = read_model(root)
            self.assertEqual(meta["working_size"], 64)
            bad = json.loads((root / "poseforge.json").read_text())
            bad["checkpoint_sha256"] = "0" * 64
            (root / "poseforge.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_model(root)
            bad["checkpoint"] = "../outside.pth"
            (root / "poseforge.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "leaves the model directory"):
                read_model(root)

    def test_worker_predictions_match_the_sleap_record_format(self):
        from flyscope.models.poseforge import PoseForgeWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = make_model_dir(Path(tmp) / "model")
            worker = PoseForgeWorker(root, device="cpu")
            images = [np.zeros((32, 48, 3), np.uint8) for _ in range(3)]
            out = worker.predict(images, ["a", "b", "c"], batch_size=2)
            self.assertEqual([r["id"] for r in out], ["a", "b", "c"])
            self.assertEqual(out[0]["nodes"], self.nodes)
            self.assertEqual(len(out[0]["points"]), len(self.nodes))
            for p in out[0]["points"]:
                self.assertTrue(0 <= p["x"] <= 1 and 0 <= p["y"] <= 1)
                self.assertTrue(p["visible"])
                self.assertAlmostEqual(p["score"], 0.9)
            worker.close()

    def test_poseforge_rf_trains_and_evaluates_end_to_end(self):
        from tests.test_validation_protocol import annotated_grid
        from flyscope.training.comparison import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, test = annotated_grid(root / "fixture")
            model_dir = make_model_dir(root / "poseforge-model")
            out = root / "results"
            main(
                [
                    "compare",
                    "--train",
                    str(train),
                    "--test",
                    str(test),
                    "--architectures",
                    "poseforge-rf",
                    "--runs",
                    "poor-poses",
                    "--poor-well",
                    "W1",
                    "--rich-well",
                    "W2",
                    "--poseforge-model",
                    str(model_dir),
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
            checkpoint = out / "poseforge-rf" / "poor-poses" / "fold-0"
            meta = json.loads((checkpoint / "model.json").read_text())
            self.assertEqual(meta["architecture"], "poseforge-rf")
            self.assertEqual(
                meta["pose_parent_sha256"],
                hashlib.sha256((model_dir / "poseforge.json").read_bytes()).hexdigest(),
            )
            self.assertTrue((checkpoint / "forest.json").is_file())
            self.assertTrue((checkpoint / "poseforge" / "poseforge.json").is_file())
            self.assertTrue((out / "summary.csv").is_file())
            # The saved checkpoint reloads through the suite runtime.
            from flyscope.models.runtime import SuiteModel

            model = SuiteModel(checkpoint / "model.json", device="cpu")
            self.assertEqual(model.kind, "poseforge-rf")
            model.close()


if __name__ == "__main__":
    unittest.main()
