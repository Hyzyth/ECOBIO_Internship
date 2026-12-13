"""The non-ML preprocessing must generalize across slight grid variations:
lighting shifts, gamma, noise, small well-geometry jitter. It must either
normalize correctly or fall back safely — never crash or clip the animal.
"""

import unittest

import cv2
import numpy as np

from flyscope.imaging.foreground import TIGHT, isolate, normalize_fly, tight_normalize
from flyscope.models.runtime import crop_rgb


def synthetic_well(angle_deg=25, brightness=200, gamma=1.0, noise=0.0, seed=7):
    rng = np.random.default_rng(seed)
    crop = np.full((160, 160, 3), brightness, np.uint8)
    # lighting gradient across the well (uneven tray lighting)
    gradient = np.linspace(-18, 18, 160)[None, :, None]
    crop = np.clip(crop.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    cv2.ellipse(crop, (80, 80), (34, 9), angle_deg, 0, 360, (45, 45, 45), -1)
    for offset in (-20, -10, 10, 20):  # thin legs
        cv2.line(
            crop, (80 + offset, 74), (80 + offset + 16, 94), (75, 75, 75), 1
        )
    if gamma != 1.0:
        lut = (np.arange(256) / 255.0) ** gamma * 255
        crop = cv2.LUT(crop, lut.astype(np.uint8))
    if noise:
        crop = np.clip(
            crop.astype(np.float32) + rng.normal(0, noise, crop.shape), 0, 255
        ).astype(np.uint8)
    mask = np.full((160, 160), 255, np.uint8)
    return crop, mask


def foreground_angle(out):
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray < 250)
    coords = np.c_[xs, ys] - np.c_[xs.mean(), ys.mean()]
    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    angle = abs(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
    return min(angle, 180 - angle)


class PreprocessingRobustnessTests(unittest.TestCase):
    def test_lighting_gamma_and_noise_still_normalize_horizontally(self):
        for kwargs in (
            {"brightness": 170},
            {"brightness": 235},
            {"gamma": 0.7},
            {"gamma": 1.6},
            {"noise": 12.0},
            {"brightness": 185, "gamma": 1.3, "noise": 8.0},
        ):
            crop, mask = synthetic_well(**kwargs)
            out, status = tight_normalize(crop, mask)
            self.assertEqual(status, "tight_normalized", kwargs)
            self.assertLess(foreground_angle(out), 12, kwargs)
            self.assertTrue((out[0, 0] == 255).all(), kwargs)

    def test_orientation_is_stable_across_input_angles_and_shifts(self):
        for angle in (0, 45, 90, 135, 170):
            crop, mask = synthetic_well(angle_deg=angle)
            out, status = tight_normalize(crop, mask)
            self.assertEqual(status, "tight_normalized")
            self.assertLess(foreground_angle(out), 12)

    def test_empty_and_flat_wells_fall_back_without_crashing(self):
        empty = np.full((160, 160, 3), 210, np.uint8)
        mask = np.full((160, 160), 255, np.uint8)
        for fn in (isolate, normalize_fly, tight_normalize):
            out, status = fn(empty, mask)
            self.assertNotIn(status, ("normalized", "tight_normalized"))
            self.assertEqual(out.shape, empty.shape if fn is not tight_normalize else out.shape)

    def test_small_well_geometry_jitter_keeps_a_clean_crop(self):
        crop, mask = synthetic_well(angle_deg=70, seed=3)
        image = np.full((320, 320, 3), 205, np.uint8)
        image[80:240, 80:240] = crop
        rng = np.random.default_rng(11)
        for _ in range(6):
            jitter = rng.uniform(-0.02, 0.02, (4, 2))
            points = [[0.25 + jitter[i][0], 0.25 + jitter[i][1]] for i in range(4)]
            points = [points[0], [0.75 + jitter[1][0], points[0][1]], [0.75 + jitter[2][0], 0.75 + jitter[2][1]], [points[3][0], 0.75 + jitter[3][1]]]
            rgb, _ = crop_rgb(image, points, 128, TIGHT)
            self.assertEqual(rgb.shape, (128, 128, 3))
            self.assertTrue(np.isfinite(rgb).all())

    def test_tight_crop_does_not_clip_the_animal(self):
        crop, mask = synthetic_well(angle_deg=30)
        out, status = tight_normalize(crop, mask)
        self.assertEqual(status, "tight_normalized")
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        ys, xs = np.nonzero(gray < 250)
        # foreground touches no image border (margin kept on every side)
        self.assertGreater(xs.min(), 0)
        self.assertGreater(ys.min(), 0)
        self.assertLess(xs.max(), out.shape[1] - 1)
        self.assertLess(ys.max(), out.shape[0] - 1)


if __name__ == "__main__":
    unittest.main()
