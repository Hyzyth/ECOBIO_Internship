"""Model-explanation visualizations: Grad-CAM for CNNs, patch heatmap for dinov2-rf."""

import json
from pathlib import Path
import tempfile
import unittest

from tests.test_validation_protocol import annotated_grid

import cv2
import numpy as np
import torch

import flyscope.models.dinov2 as dinov2
from flyscope.models.explain import explain


class TinyBackbone(torch.nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward_features(self, x):
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        return {"x_norm_clstoken": tokens.mean(dim=1), "x_norm_patchtokens": tokens}


def train(kind, root, extra=()):
    from tests.test_validation_protocol import annotated_grid
    from flyscope.training.comparison import main

    train_ds, test_ds = annotated_grid(root / "fixture")
    out = root / "results"
    main(
        [
            "compare",
            "--train",
            str(train_ds),
            "--test",
            str(test_ds),
            "--architectures",
            kind,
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
            *extra,
        ]
    )
    return train_ds, out / kind / "all-annotated-wells" / "fold-0"


FULL_IMAGE_WELL = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


class ExplainTests(unittest.TestCase):
    def test_resnet_grad_cam_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ds, checkpoint = train("resnet18", root)
            image = str(train_ds / "images" / "f1.png")
            if not Path(image).is_file():
                image = str(next((train_ds / "images").iterdir()))
            out = root / "explanation.png"
            summary = explain(
                checkpoint, image=image, well_points=FULL_IMAGE_WELL, output=str(out)
            )
            self.assertIn(summary["prediction"], ("coma", "awake", "empty"))
            self.assertIn("grad_cam_max", summary)
            self.assertGreater(summary["grad_cam_max"], 0)
            self.assertTrue(out.is_file() and out.stat().st_size > 5000)
            self.assertTrue(Path(str(out).rsplit(".", 1)[0] + ".json").is_file())

    def test_dataset_annotation_resolves_exact_geometry_on_test_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ds, test_ds = annotated_grid(root / "fixture")
            out = root / "results"
            from flyscope.training.comparison import main

            main(
                [
                    "compare", "--train", str(train_ds), "--test", str(test_ds),
                    "--architectures", "resnet18", "--runs", "all-annotated-wells",
                    "--cross-validation-folds", "2", "--epochs", "1",
                    "--batch-size", "4", "--device", "cpu", "--output", str(out),
                ]
            )
            checkpoint = out / "resnet18" / "all-annotated-wells" / "fold-0"
            annotation = sorted(
                json.loads((test_ds / "annotations.json").read_text())["annotations"],
                key=lambda a: a["id"],
            )[0]["id"]
            summary = explain(
                checkpoint,
                dataset=str(test_ds),
                annotation=annotation,
                target_class="awake",
                output=str(root / "expl-test.png"),
            )
            self.assertEqual(summary["cam_target_class"], "awake")
            self.assertIn(summary["prediction"], ("coma", "awake", "empty"))
            self.assertGreater(summary["grad_cam_max"], 0)

    def test_temporal_cnn_works_from_test_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ds, test_ds = annotated_grid(root / "fixture")
            out = root / "results"
            from flyscope.training.comparison import main

            main(
                [
                    "compare", "--train", str(train_ds), "--test", str(test_ds),
                    "--architectures", "temporal-cnn", "--runs", "all-annotated-wells",
                    "--cross-validation-folds", "2", "--epochs", "1",
                    "--batch-size", "4", "--device", "cpu", "--output", str(out),
                ]
            )
            checkpoint = out / "temporal-cnn" / "all-annotated-wells" / "fold-0"
            annotation = sorted(
                json.loads((test_ds / "annotations.json").read_text())["annotations"],
                key=lambda a: a["id"],
            )[0]["id"]
            summary = explain(
                checkpoint,
                dataset=str(test_ds),
                annotation=annotation,
                output=str(root / "expl-temporal.png"),
            )
            self.assertEqual(summary["architecture"], "temporal-cnn")
            self.assertIn("grad_cam_max", summary)

    def test_deepethogram_explains_without_shape_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ds, test_ds = annotated_grid(root / "fixture")
            out = root / "results"
            from flyscope.training.comparison import main

            main(
                [
                    "compare", "--train", str(train_ds), "--test", str(test_ds),
                    "--architectures", "deepethogram", "--runs", "all-annotated-wells",
                    "--cross-validation-folds", "2", "--epochs", "1",
                    "--batch-size", "4", "--device", "cpu", "--output", str(out),
                ]
            )
            checkpoint = out / "deepethogram" / "all-annotated-wells" / "fold-0"
            annotation = sorted(
                json.loads((test_ds / "annotations.json").read_text())["annotations"],
                key=lambda a: a["id"],
            )[0]["id"]
            summary = explain(
                checkpoint,
                dataset=str(test_ds),
                annotation=annotation,
                output=str(root / "expl-de.png"),
            )
            self.assertEqual(summary["architecture"], "deepethogram")
            self.assertIn("grad_cam_max", summary)
            self.assertIn("prediction", summary)

    def test_dinov2_patch_heatmap_report(self):
        original = dinov2.build_backbone
        dinov2.build_backbone = lambda name="dinov2_vits14_reg", device="cpu", weights_path=None: TinyBackbone(
            dinov2.BACKBONES[name]["dim"]
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                train_ds, checkpoint = train("dinov2-rf", root)
                image = str(next((train_ds / "images").iterdir()))
                out = root / "explanation.png"
                summary = explain(
                    checkpoint,
                    image=image,
                    well_points=FULL_IMAGE_WELL,
                    dataset=str(train_ds),
                    output=str(out),
                )
                self.assertEqual(np.array(summary["patch_grid"]).shape, (16, 16))
                self.assertTrue(summary["top_patches"])
                self.assertTrue(out.is_file())
        finally:
            dinov2.build_backbone = original


if __name__ == "__main__":
    unittest.main()


class ExplainAutoTests(unittest.TestCase):
    def test_auto_picks_one_shared_well_and_emits_reports(self):
        from flyscope.models.explain import explain_auto

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_ds, test_ds = annotated_grid(root / "fixture")
            out = root / "results"
            from flyscope.training.comparison import main

            main(
                [
                    "compare", "--train", str(train_ds), "--test", str(test_ds),
                    "--architectures", "resnet18", "--runs", "all-annotated-wells",
                    "--cross-validation-folds", "2", "--epochs", "1",
                    "--batch-size", "4", "--device", "cpu", "--output", str(out),
                ]
            )
            checkpoint = out / "resnet18" / "all-annotated-wells" / "fold-0"
            prefix = str(root / "auto-viz")
            reports = explain_auto(checkpoint, str(test_ds), prefix)
            name = checkpoint.name
            self.assertTrue(reports)
            # every report is on the SAME well, tagged with the model name
            self.assertEqual(len({r["well_uid"] for r in reports}), 1)
            self.assertEqual({r["model"] for r in reports}, {name})
            by_role = {r["role"].split()[0]: r for r in reports}
            # gt panels always exist; transition semantics: GT ccrt-1 is the
            # last coma frame before the first GT awake frame (ccrt)
            self.assertIn("gt-coma", by_role)
            self.assertIn("gt-awake", by_role)
            self.assertEqual(by_role["gt-coma"]["ground_truth"], "coma")
            self.assertEqual(by_role["gt-awake"]["ground_truth"], "awake")
            self.assertLess(
                by_role["gt-coma"]["frame_index"], by_role["gt-awake"]["frame_index"]
            )
            # pred panels exist only if the model predicts awake on the well
            predicts_awake = any(
                r["prediction_used_for_selection"] == "awake" for r in reports
            ) or "pred-awake" in by_role
            if "pred-awake" in by_role:
                self.assertTrue(predicts_awake)
                self.assertEqual(
                    by_role["pred-awake"]["same_frame_as_gt"],
                    by_role["pred-awake"]["annotation_id"] == by_role["gt-awake"]["annotation_id"],
                )
            if "pred-coma" in by_role:
                self.assertEqual(
                    by_role["pred-coma"]["same_frame_as_gt"],
                    by_role["pred-coma"]["annotation_id"] == by_role["gt-coma"]["annotation_id"],
                )
            self.assertGreaterEqual(len({r["annotation_id"] for r in reports}), 2)
            for role_name, r in by_role.items():
                self.assertIn("prediction", r)
                png = Path(f"{prefix}-{name}-{role_name}.png")
                self.assertTrue(png.is_file())
                per_report = json.loads(png.with_suffix(".json").read_text())
                self.assertEqual(per_report["role"].split()[0], role_name)
                self.assertEqual(per_report["annotation_id"], r["annotation_id"])
                self.assertEqual(per_report["well_uid"], r["well_uid"])
            self.assertTrue(Path(f"{prefix}.json").is_file())


class CamUpsampleTests(unittest.TestCase):
    def test_resize_cam_keeps_peak_location_and_is_smoother_than_raw_resize(self):
        from flyscope.models.explain import resize_cam

        cam = np.zeros((4, 4), np.float32)
        cam[1, 2] = 1.0
        up = resize_cam(cam, 128)
        self.assertEqual(up.shape, (128, 128))
        self.assertGreater(float(up.max()), 0.5)
        self.assertLessEqual(float(up.max()), 1.0)
        peak_y, peak_x = np.unravel_index(int(up.argmax()), up.shape)
        self.assertAlmostEqual(peak_y, 1.5 * 32, delta=8)
        self.assertAlmostEqual(peak_x, 2.5 * 32, delta=8)
        raw = cv2.resize(cam, (128, 128), interpolation=cv2.INTER_LINEAR)

        def max_step(a):
            return float(max(np.abs(np.diff(a, axis=0)).max(), np.abs(np.diff(a, axis=1)).max()))

        self.assertLess(max_step(up), max_step(raw))

    def test_overlay_cam_stays_aligned_with_the_model_input_shape(self):
        from flyscope.models.explain import overlay_cam, resize_cam

        rng = np.random.default_rng(0)
        rgb = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
        cam = np.zeros((4, 4), np.float32)
        cam[3, 0] = 1.0
        out = overlay_cam(rgb, resize_cam(cam, 64))
        self.assertEqual(out.shape, rgb.shape)
        self.assertEqual(out.dtype, np.uint8)
