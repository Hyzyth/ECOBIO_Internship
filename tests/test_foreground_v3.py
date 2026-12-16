"""v3 fly isolation/normalization: residual + hysteresis, body-axis rotation.

Unlike v1/v2, the background estimator is a black-hat residual whose kernel
spans the whole well, so smooth well shading cannot leak into the mask;
CLAHE/unsharp are dropped so the body keeps its natural coloring.
"""

import unittest

import cv2
import numpy as np

from flyscope.imaging.foreground import (
    ISOLATED_V3,
    NORMALIZED_V3,
    PREPROCESSINGS,
    TIGHT_V3,
    isolate_v3,
    normalize_fly_v3,
    tight_normalize_v3,
)
from flyscope.models.runtime import crop_rgb


def shaded_well(angle_deg=30, brightness=155, with_wings=True, with_legs=True, with_shading=True):
    """Synthetic well mimicking the real crops: mid-gray interior, broad soft
    shading patch, dark fly."""
    crop = np.full((160, 160, 3), brightness, np.uint8)
    gradient = np.linspace(-15, 15, 160)[None, :, None]
    crop = np.clip(crop.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    if with_shading:
        patch = np.zeros((160, 160), np.float32)
        cv2.circle(patch, (35, 120), 34, 1.0, -1)
        patch = cv2.GaussianBlur(patch, (0, 0), 12) * 28
        crop = np.clip(crop.astype(np.float32) - patch[..., None], 0, 255).astype(np.uint8)
    center = (80, 80)
    # tapered body: wider abdomen half, narrower thorax half (like a real fly)
    rad = np.deg2rad(angle_deg)
    dx, dy = np.cos(rad), np.sin(rad)
    abdomen = (int(center[0] + 14 * dx), int(center[1] + 14 * dy))
    thorax = (int(center[0] - 14 * dx), int(center[1] - 14 * dy))
    cv2.ellipse(crop, abdomen, (20, 10), angle_deg, 0, 360, (45, 45, 45), -1)
    cv2.ellipse(crop, thorax, (10, 7), angle_deg, 0, 360, (55, 55, 55), -1)
    if with_wings:
        wing = (110, 110, 110)
        cv2.ellipse(crop, (center[0] - 6, center[1] - 14), (26, 5), angle_deg, 0, 360, wing, -1)
        cv2.ellipse(crop, (center[0] - 6, center[1] + 14), (26, 5), angle_deg, 0, 360, wing, -1)
    if with_legs:
        for offset in (-18, -9, 9, 18):
            cv2.line(crop, (center[0] + offset, center[1] - 6), (center[0] + offset + 14, center[1] + 12), (70, 70, 70), 1)
    mask = np.full((160, 160), 255, np.uint8)
    return crop, mask


def foreground_angle(out):
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray < 250)
    coords = np.c_[xs, ys] - np.c_[xs.mean(), ys.mean()]
    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    angle = abs(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
    return min(angle, 180 - angle)


class IsolateV3Tests(unittest.TestCase):
    def test_v3_modes_are_versioned_preprocessings(self):
        for mode in (ISOLATED_V3, NORMALIZED_V3, TIGHT_V3):
            self.assertIn(mode, PREPROCESSINGS)

    def test_shaded_background_is_removed(self):
        crop, mask = shaded_well(angle_deg=25)
        new, status = isolate_v3(crop, mask)
        self.assertEqual(status, "isolated_v3")
        new_g = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        self.assertLess(float(gray[new_g < 250].mean()), float(np.median(gray)) - 30)
        self.assertTrue((new_g[100:140, 10:60] == 255).all())

    def test_wings_and_legs_stay_attached(self):
        crop, mask = shaded_well(angle_deg=20)
        out, status = isolate_v3(crop, mask)
        self.assertEqual(status, "isolated_v3")
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        kept = gray < 250
        n, labels, stats, _ = cv2.connectedComponentsWithStats(kept.astype(np.uint8))
        self.assertEqual(n - 1, 1)
        ys, xs = np.nonzero(kept)
        span = max(xs.max() - xs.min(), ys.max() - ys.min())
        self.assertGreater(span, 55)

    def test_thin_scratch_does_not_steal_the_seed_or_join_the_mask(self):
        crop, mask = shaded_well(angle_deg=10)
        # long thin dark mark across the glass, larger area than before but elongated
        cv2.line(crop, (5, 130), (155, 140), (40, 40, 40), 2)
        out, status = isolate_v3(crop, mask)
        self.assertEqual(status, "isolated_v3")
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        kept = gray < 250
        n, labels, stats, _ = cv2.connectedComponentsWithStats(kept.astype(np.uint8))
        self.assertEqual(n - 1, 1)
        ys, xs = np.nonzero(kept)
        self.assertLess(ys.max(), 120)  # the scratch at y~130-140 is excluded

    def test_thin_legs_are_traced_not_cut(self):
        crop = np.full((160, 160, 3), 155, np.uint8)
        mask = np.full((160, 160), 255, np.uint8)
        cv2.ellipse(crop, (80, 80), (24, 9), 0, 0, 360, (45, 45, 45), -1)
        for i, angle in enumerate((-50, -20, 10, 40, 70, 100)):
            rad = np.deg2rad(angle)
            end = (int(80 + 45 * np.cos(rad)), int(80 + 45 * np.sin(rad)))
            cv2.line(crop, (80, 80), end, (95, 95, 95), 1)
        out, status = isolate_v3(crop, mask)
        self.assertEqual(status, "isolated_v3")
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        kept = gray < 250
        ys, xs = np.nonzero(kept)
        self.assertGreater(np.ptp(xs), 50)
        self.assertGreater(np.ptp(ys), 50)

    def test_empty_well_falls_back(self):
        empty = np.full((160, 160, 3), 155, np.uint8)
        mask = np.full((160, 160), 255, np.uint8)
        out, status = isolate_v3(empty, mask)
        self.assertNotEqual(status, "isolated_v3")
        np.testing.assert_array_equal(out, empty)


class NormalizeV3Tests(unittest.TestCase):
    def test_fly_lands_on_white_horizontal_without_mottling(self):
        crop, mask = shaded_well(angle_deg=35)
        out, status = normalize_fly_v3(crop, mask)
        self.assertEqual(status, "normalized_v3")
        self.assertEqual(out.shape, crop.shape)
        self.assertTrue((out[mask == 0] == 255).all())
        self.assertTrue((out[0, 0] == 255).all())
        self.assertLess(foreground_angle(out), 15)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        fly = gray < 250
        self.assertGreater(fly.sum(), 50)
        self.assertLess(int(gray[fly].min()), 60)

    def test_orientation_is_canonical_regardless_of_input_angle(self):
        outs = []
        for a in (10, 80, 120, 170):
            crop, mask = shaded_well(angle_deg=a)
            out, status = normalize_fly_v3(crop, mask)
            self.assertEqual(status, "normalized_v3")
            outs.append(out)
        for out in outs:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            ys, xs = np.nonzero(gray < 250)
            mid = xs.mean()
            self.assertGreaterEqual(
                float(np.std(xs[xs >= mid])), float(np.std(xs[xs < mid])) - 1.5
            )

    def test_axis_follows_the_body_not_the_wings(self):
        crop, _ = shaded_well(angle_deg=0)
        mask = np.full((160, 160), 255, np.uint8)
        big_wing = np.full((160, 160, 3), 155, np.uint8)
        cv2.ellipse(big_wing, (80, 80), (30, 9), 0, 0, 360, (45, 45, 45), -1)
        cv2.ellipse(big_wing, (80, 20), (30, 8), 0, 0, 360, (100, 100, 100), -1)
        out, status = normalize_fly_v3(big_wing, mask)
        self.assertEqual(status, "normalized_v3")
        self.assertLess(foreground_angle(out), 15)

    def test_empty_or_flat_wells_keep_the_fallback(self):
        empty = np.full((160, 160, 3), 155, np.uint8)
        mask = np.full((160, 160), 255, np.uint8)
        out, status = normalize_fly_v3(empty, mask)
        self.assertNotEqual(status, "normalized_v3")
        flat = np.full((160, 160, 3), 155, np.uint8)
        cv2.circle(flat, (80, 80), 20, (153, 153, 153), -1)
        out, status = normalize_fly_v3(flat, mask)
        self.assertIn(
            status,
            ("flat_foreground", "no_reliable_foreground", "insufficient_foreground"),
        )
        np.testing.assert_array_equal(out, isolate_v3(flat, mask)[0])

    def test_tight_v3_zooms_to_the_fly_on_white(self):
        crop, mask = shaded_well(angle_deg=40)
        big = np.full((320, 320, 3), 155, np.uint8)
        big[80:240, 80:240] = crop
        big_mask = np.full((320, 320), 255, np.uint8)
        out, status = tight_normalize_v3(big, big_mask)
        self.assertEqual(status, "tight_normalized_v3")
        self.assertLess(out.shape[0], 320)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertTrue((out[0, 0] == 255).all())
        self.assertGreater((gray < 250).sum(), 50)
        rgb, _ = crop_rgb(big, [[0, 0], [1, 0], [1, 1], [0, 1]], 128, TIGHT_V3)
        self.assertEqual(rgb.shape, (128, 128, 3))

    def test_crop_rgb_supports_the_v3_modes(self):
        crop, mask = shaded_well(angle_deg=45)
        image = np.full((200, 200, 3), 155, np.uint8)
        image[20:180, 20:180] = cv2.resize(crop, (160, 160))
        for mode in (ISOLATED_V3, NORMALIZED_V3, TIGHT_V3):
            rgb, features = crop_rgb(
                image, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], 128, mode
            )
            self.assertEqual(rgb.shape, (128, 128, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertTrue(features is not None)


class V3RobustnessTests(unittest.TestCase):
    def test_lighting_gamma_and_noise_still_normalize_horizontally(self):
        rng = np.random.default_rng(7)
        for kwargs in (
            {"brightness": 130},
            {"brightness": 180},
            {"brightness": 155, "noise": 10.0},
        ):
            noise = kwargs.pop("noise", 0.0)
            crop, mask = shaded_well(**kwargs)
            if noise:
                crop = np.clip(
                    crop.astype(np.float32) + rng.normal(0, noise, crop.shape), 0, 255
                ).astype(np.uint8)
            out, status = tight_normalize_v3(crop, mask)
            self.assertEqual(status, "tight_normalized_v3", kwargs)
            self.assertLess(foreground_angle(out), 15, kwargs)
            self.assertTrue((out[0, 0] == 255).all(), kwargs)


if __name__ == "__main__":
    unittest.main()


class PreprocessingStepsTests(unittest.TestCase):
    def test_steps_cover_the_whole_pipeline_in_order(self):
        from flyscope.imaging.foreground import preprocessing_steps

        crop, mask = shaded_well(angle_deg=30)
        steps = preprocessing_steps(crop, mask)
        names = list(steps)
        self.assertGreaterEqual(len(names), 10)
        self.assertIn("raw crop", names[0])
        self.assertIn("tight", names[-1])
        for img in steps.values():
            self.assertEqual(img.ndim, 3)

    def test_steps_tool_writes_montage_and_per_step_pngs(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        from flyscope.paths import ROOT

        with tempfile.TemporaryDirectory() as tmp:
            image = str(Path(tmp) / "well.png")
            crop, _ = shaded_well(angle_deg=30)
            cv2.imwrite(image, crop)
            out = str(Path(tmp) / "steps")
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "preprocess_steps.py"),
                 "--image", image, "--output", out],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            files = sorted(Path(out).iterdir())
            self.assertTrue((Path(out) / "montage.png").is_file())
            self.assertGreaterEqual(len([f for f in files if f.suffix == ".png"]), 11)
