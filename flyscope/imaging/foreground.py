"""Optional, deterministic fly isolation. Source images are never modified.

Contrast is a heuristic: dust overlapping the fly and faint limbs cannot be
reliably separated without anatomical labels. Ambiguous/empty crops retain the
well rather than silently erasing a possible animal.
"""

import cv2
import numpy as np

MASKED = "masked-rgb-square-white-0-1-v1"
ISOLATED = "masked-fly-contrast-rgb-square-white-0-1-v2"
PREPROCESSINGS = (MASKED, ISOLATED)


def isolate(crop, mask):
    interior = mask > 0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    core = distance > max(2, min(mask.shape) * 0.06)
    if core.sum() < 25:
        return crop.copy(), "insufficient_interior"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    median = np.median(gray[core])
    mad = np.median(np.abs(gray[core] - median))
    dark = gray < median - max(18, 4 * mad)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (dark & core).astype(np.uint8)
    )
    candidates = sorted(
        range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True
    )
    minimum = max(4, int(core.sum() * 0.0005))
    if not candidates or stats[candidates[0], 4] < minimum:
        return crop.copy(), "no_reliable_foreground"
    best = candidates[0]
    area = stats[best, 4]
    if area > core.sum() * 0.3 or (
        len(candidates) > 1 and stats[candidates[1], 4] >= area * 0.75
    ):
        return crop.copy(), "ambiguous_foreground"
    # A wing lying flat on the well floor has faint contrast, so grow from the
    # strong foreground through any faint pixels connected to it. Detached dust
    # and background shading stay removed; the area guard rejects rim floods.
    # Never use opening, which would remove thin appendages.
    seed = labels == best
    faint = gray < median - max(3, 0.5 * mad)
    region = (interior & faint) | seed
    n2, labels2, _, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    anchor = set(np.unique(labels2[seed]).tolist()) - {0}
    keep = np.isin(labels2, list(anchor))
    if (keep & ~seed).sum() > core.sum() * 0.5:
        return crop.copy(), "ambiguous_foreground"
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    result = np.full_like(crop, 255)
    result[keep & interior] = crop[keep & interior]
    return result, "isolated"
