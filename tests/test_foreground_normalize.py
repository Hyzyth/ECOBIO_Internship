"""Deterministic non-ML fly normalization: white background, legs boosted,
horizontal orientation. No model is involved; failures keep the isolated crop.
"""

import unittest

import cv2
import numpy as np

from flyscope.imaging.foreground import (
    MASKED,
    NORMALIZED,
    PREPROCESSINGS,
    TIGHT,
    isolate,
    normalize_fly,
    tight_normalize,
)
from flyscope.models.runtime import crop_rgb


def fly_crop(angle_deg=30, with_legs=True):
    crop = np.full((120, 120, 3), 200, np.uint8)
    mask = np.full((120, 120), 255, np.uint8)
    center = (60, 60)
    axes = (30, 8)  # elongated body
    cv2.ellipse(crop, center, axes, angle_deg, 0, 360, (40, 40, 40), -1)
    if with_legs:
        for offset in (-18, -9, 9, 18):
            cv2.line(
                crop,
                (center[0] + offset, center[1] - 6),
                (center[0] + offset + 14, center[1] + 12),
                (70, 70, 70),
                1,
            )
    return crop, mask


class NormalizeFlyTests(unittest.TestCase):
    def test_normalized_is_a_versioned_preprocessing(self):
        self.assertIn(NORMALIZED, PREPROCESSINGS)
        self.assertNotEqual(NORMALIZED, MASKED)

    def test_fly_lands_on_white_horizontal_and_contrast_stretched(self):
        crop, mask = fly_crop(angle_deg=30)
        out, status = normalize_fly(crop, mask)
        self.assertEqual(status, "normalized")
        self.assertEqual(out.shape, crop.shape)
        # White background outside the well mask and at the corners.
        self.assertTrue((out[mask == 0] == 255).all())
        self.assertTrue((out[0, 0] == 255).all())
        # Foreground is stretched to use the dark range (legs pop).
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        fly = gray < 250
        self.assertGreater(fly.sum(), 50)
        self.assertLess(int(gray[fly].min()), 60)
        # Principal axis of the remaining foreground is (near-)horizontal.
        ys, xs = np.nonzero(fly)
        coords = np.c_[xs, ys] - np.c_[xs.mean(), ys.mean()]
        _, _, vt = np.linalg.svd(coords, full_matrices=False)
        angle = abs(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
        self.assertLess(min(angle, 180 - angle), 10)

    def test_orientation_is_canonical_regardless_of_input_angle(self):
        crops = [fly_crop(angle_deg=a)[0] for a in (10, 80, 120, 170)]
        masks = [np.full((120, 120), 255, np.uint8)] * 4
        outs = [normalize_fly(c, m)[0] for c, m in zip(crops, masks)]
        # Same anatomy at different rotations normalizes to the same layout:
        # the wider (abdomen) half stays on the right in every output.
        for out in outs:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            ys, xs = np.nonzero(gray < 250)
            mid = xs.mean()
            self.assertGreaterEqual(
                float(np.std(xs[xs >= mid])), float(np.std(xs[xs < mid])) - 1e-6
            )

    def test_empty_or_flat_wells_keep_the_isolated_fallback(self):
        empty = np.full((120, 120, 3), 200, np.uint8)
        mask = np.full((120, 120), 255, np.uint8)
        out, status = normalize_fly(empty, mask)
        self.assertNotEqual(status, "normalized")
        flat = np.full((120, 120, 3), 200, np.uint8)
        cv2.circle(flat, (60, 60), 20, (198, 198, 198), -1)
        out, status = normalize_fly(flat, mask)
        self.assertIn(status, ("flat_foreground", "no_reliable_foreground", "ambiguous_foreground", "insufficient_foreground"))
        np.testing.assert_array_equal(out, isolate(flat, mask)[0])

    def test_tight_normalize_zooms_to_the_fly_on_white(self):
        crop, mask = fly_crop(angle_deg=40)
        # pad the well so the fly is small inside it, like a real well crop
        big = np.full((240, 240, 3), 200, np.uint8)
        big[60:180, 60:180] = crop
        big_mask = np.full((240, 240), 255, np.uint8)
        out, status = tight_normalize(big, big_mask)
        self.assertEqual(status, "tight_normalized")
        self.assertLess(out.shape[0], 240)  # zoomed in
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertTrue((out[0, 0] == 255).all())  # white margin
        self.assertGreater((gray < 250).sum(), 50)  # fly present
        rgb, _ = crop_rgb(big, [[0, 0], [1, 0], [1, 1], [0, 1]], 128, TIGHT)
        self.assertEqual(rgb.shape, (128, 128, 3))
        self.assertIn(TIGHT, PREPROCESSINGS)

    def test_crop_rgb_supports_the_normalized_mode(self):
        crop, mask = fly_crop(angle_deg=45)
        image = np.full((200, 200, 3), 210, np.uint8)
        image[40:160, 40:160] = cv2.resize(crop, (120, 120))
        rgb, features = crop_rgb(
            image, [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], 128, NORMALIZED
        )
        self.assertEqual(rgb.shape, (128, 128, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(features is not None)


if __name__ == "__main__":
    unittest.main()
