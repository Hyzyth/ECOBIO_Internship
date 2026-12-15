"""Anatomical data remain manual, hash-verified and grouped by whole fly."""

import json
from pathlib import Path
import tempfile
import unittest
from tests.suite_fixtures import grids
from flyscope.data.pose_labels import prepare, load_examples
from flyscope.training.pose_quality import split_examples


class PoseLabels(unittest.TestCase):
    def test_articulated_project_adds_unlabeled_joints_and_named_edges(self):
        from flyscope.data.pose_labels import NODES, JOINTS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, _ = grids(root / "fixture")
            original = (train / "annotations.json").read_bytes()
            m = prepare(
                train,
                root / "labels",
                count=4,
                size=64,
                articulated=True,
                foreground="fly_v3",
            )
            self.assertEqual(m["nodes"], NODES + JOINTS)
            self.assertIn(["thorax", "forelegLFemurTibia"], m["edges"])
            self.assertIn(["forelegLFemurTibia", "forelegL4"], m["edges"])
            self.assertTrue(
                all(
                    p["status"] == "unlabeled"
                    for e in m["examples"]
                    for p in e["points"]
                )
            )
            self.assertEqual((train / "annotations.json").read_bytes(), original)

    def test_partial_labels_and_whole_individual_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, _ = grids(root / "fixture")
            m = prepare(train, root / "labels", count=12, size=64, wells=["W1", "W2"])
            self.assertEqual(
                {e["state_context"] for e in m["examples"]}, {"coma", "awake"}
            )
            with self.assertRaisesRegex(ValueError, "No reviewed"):
                load_examples(root / "labels/pose-labels.json", 64)
            for e in m["examples"][:6]:
                e["reviewed"] = True
                e["points"] = [
                    dict(status="visible", x=0.4, y=0.6),
                    dict(status="visible", x=0.6, y=0.4),
                ] + [dict(status="occluded", x=None, y=None)] * (len(m["nodes"]) - 2)
            p = root / "labels/pose-labels.json"
            p.write_text(json.dumps(m))
            nodes, examples, _ = load_examples(p, 64)
            self.assertEqual(len(examples), 6)
            self.assertEqual(examples[0][2].sum(), 2)
            fit, val, split = split_examples(examples)
            self.assertEqual(split["unit"], "whole individual")
            self.assertFalse(
                {e[3]["group_id"] for e in fit} & {e[3]["group_id"] for e in val}
            )
            with self.assertRaisesRegex(ValueError, "two independently"):
                split_examples(
                    [
                        e
                        for e in examples
                        if e[3]["group_id"] == examples[0][3]["group_id"]
                    ]
                )
            image = root / "labels" / m["examples"][0]["image_path"]
            image.write_bytes(image.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                load_examples(p, 64)

    def test_test_grids_cannot_prepare_training_keypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, test = grids(root / "fixture")
            with self.assertRaisesRegex(ValueError, "Expected a train"):
                prepare(test, root / "labels")

    def test_whole_individual_folds_cover_every_group_exactly_once(self):
        from flyscope.training.pose_quality import fold_split

        examples = [
            (None, None, None, {"group_id": f"fly-{g}", "frame": f})
            for g in range(5)
            for f in range(3)
        ]
        held = []
        for fold in range(3):
            fit, val, split = fold_split(examples, 3, fold, seed=7)
            self.assertEqual(split["unit"], "whole individual")
            self.assertEqual(split["fold_index"], fold)
            groups = {e[3]["group_id"] for e in val}
            held.extend(groups)
            self.assertFalse({e[3]["group_id"] for e in fit} & groups)
            self.assertEqual(len(val), 3 * len(groups))
        self.assertEqual(
            sorted(held), sorted({e[3]["group_id"] for e in examples})
        )
        with self.assertRaisesRegex(ValueError, "at least two folds"):
            fold_split(examples, 1, 0)
        with self.assertRaisesRegex(ValueError, "Not enough independent individuals"):
            fold_split(examples, 6, 0)

    def test_translation_augmentation_moves_keypoints_with_the_image(self):
        import numpy as np
        from types import SimpleNamespace

        from flyscope.training.pose_quality import augment_example

        image = np.zeros((16, 16, 3), np.uint8)
        image[5, 2] = 255
        rng = SimpleNamespace(integers=lambda *a: 0, uniform=lambda lo, hi: hi)
        shifted, points, _, _ = augment_example(
            (image, np.array([[2.0, 5.0]]), np.array([True]), {}),
            rng,
            max_translate=0.25,
        )
        np.testing.assert_array_equal(points, [[6.0, 9.0]])
        np.testing.assert_array_equal(shifted[9, 6], [255, 255, 255])
        # Without a translation budget the RNG is never asked for one.
        rng = SimpleNamespace(integers=lambda *a: 1)
        rotated, points, _, _ = augment_example(
            (image, np.array([[2.0, 5.0]]), np.array([True]), {}), rng
        )
        np.testing.assert_array_equal(points, [[5, 13]])
        np.testing.assert_array_equal(rotated[13, 5], [255, 255, 255])
