"""Optional, deterministic fly isolation. Source images are never modified.

Contrast is a heuristic: dust overlapping the fly and faint limbs cannot be
reliably separated without anatomical labels. Ambiguous/empty crops retain the
well rather than silently erasing a possible animal.
"""

import cv2
import numpy as np

MASKED = "masked-rgb-square-white-0-1-v1"
ISOLATED = "masked-fly-contrast-rgb-square-white-0-1-v2"
NORMALIZED = "masked-fly-normalized-white-rgb-v1"
TIGHT = "masked-fly-tight-normalized-white-rgb-v1"
ISOLATED_V3 = "masked-fly-residual-hysteresis-rgb-square-white-0-1-v3"
NORMALIZED_V3 = "masked-fly-residual-normalized-white-rgb-v3"
TIGHT_V3 = "masked-fly-residual-tight-normalized-white-rgb-v3"
PREPROCESSINGS = (MASKED, ISOLATED, NORMALIZED, TIGHT, ISOLATED_V3, NORMALIZED_V3, TIGHT_V3)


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


def normalize_fly(crop, mask):
    """Deterministic, non-ML normalization toward a legible fly on white.

    Isolate the fly, stretch its contrast/luminosity onto the full range,
    boost local contrast (CLAHE + unsharp mask) so thin legs pop, then rotate
    the crop so the body axis is horizontal with the wider abdomen end on the
    right. Falls back to the isolated crop when no reliable foreground exists.
    """
    result, status = isolate(crop, mask)
    if status != "isolated":
        return result, status
    interior = mask > 0
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    fly = interior & (gray < 250)
    if fly.sum() < 25:
        return result, "insufficient_foreground"
    # Contrast/luminosity stretch of the fly onto the full grayscale range;
    # the white background is left untouched.
    lo, hi = np.percentile(gray[fly], [2, 98])
    if hi - lo < 8:
        return result, "flat_foreground"
    stretched = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255)
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(
        stretched.astype(np.uint8)
    ).astype(np.float32)
    sharpened = cv2.addWeighted(enhanced, 1.6, cv2.GaussianBlur(enhanced, (0, 0), 2.0), -0.6, 0)
    ratio = np.divide(
        sharpened,
        np.maximum(stretched, 1e-3),
        out=np.ones_like(sharpened),
        where=stretched > 1e-3,
    )
    enhanced_rgb = np.clip(result.astype(np.float32) * ratio[..., None], 0, 255).astype(np.uint8)
    enhanced_rgb[~fly] = 255
    # Orientation normalization from the foreground's principal axis. The
    # 180-degree ambiguity is resolved with the wider (abdomen) half on the
    # right; this is a geometric heuristic, not an anatomical label.
    ys, xs = np.nonzero(fly)
    coords = np.c_[xs, ys].astype(np.float64)
    center = coords.mean(axis=0)
    _, _, vt = np.linalg.svd(coords - center, full_matrices=False)
    axis = vt[0]
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    height, width = enhanced_rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(
        enhanced_rgb, matrix, (width, height), borderValue=(255, 255, 255)
    )
    rotated_fly = cv2.warpAffine(
        fly.astype(np.uint8), matrix, (width, height), borderValue=0
    ) > 0
    ry, rx = np.nonzero(rotated_fly)
    if len(rx) >= 25:
        mid = rx.mean()
        left_width = float(np.std(rx[rx < mid])) if (rx < mid).any() else 0.0
        right_width = float(np.std(rx[rx >= mid])) if (rx >= mid).any() else 0.0
        if left_width > right_width:
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 180, 1.0)
            rotated = cv2.warpAffine(
                rotated, matrix, (width, height), borderValue=(255, 255, 255)
            )
    rotated[~interior] = 255
    return rotated, "normalized"


def tight_normalize(crop, mask):
    """Normalize, then zoom to a square crop tightly around the fly.

    On pixelated well images the fly occupies a small share of the well crop,
    so the model input wastes most pixels on background. After isolation and
    normalization, crop to the foreground bounding box with a margin and return
    that square on white. Falls back to the normalized crop when no reliable
    foreground exists.
    """
    normalized, status = normalize_fly(crop, mask)
    if status != "normalized":
        return normalized, status
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero((gray < 250) & (mask > 0))
    if len(xs) < 25:
        return normalized, "insufficient_foreground"
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    side = int(max(x1 - x0, y1 - y0) * 1.35) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left, top = cx - side // 2, cy - side // 2
    height, width = crop.shape[:2]
    out = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(width, left + side), min(height, top + side)
    out[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = normalized[
        sy0:sy1, sx0:sx1
    ]
    return out, "tight_normalized"


def _background_residual(gray):
    """Black-hat residual: how much darker each pixel is than its bright surround.

    The closing kernel spans the whole well, so the entire fly (body, wings,
    legs) registers as a dark object while broad well shading stays near zero.
    """
    h, w = gray.shape
    k = max(9, int(min(h, w) * 0.9) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32) - gray.astype(np.float32)


def _gradient_magnitude(gray, sigma=1.2):
    """Sobel edge strength on a lightly Gaussian-smoothed copy."""
    smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, 3)
    return np.hypot(gx, gy)


def isolate_v3(crop, mask):
    """Residual + hysteresis isolation: keep only the fly on white.

    A black-hat residual (closing minus image, kernel spanning the well)
    separates the dark fly from smooth well shading; Otsu on the residual
    picks the strong body core, then a weak layer (moderately dark residual
    OR strong Sobel edge) is geodesically grown from that core so faint
    wings and thin legs stay attached while detached dust and shading do not.
    Falls back to the raw crop when no reliable foreground exists.
    """
    result, status, _, _, _ = _isolate_v3(crop, mask)
    return result, status


def _isolate_v3(crop, mask):
    interior = mask > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resid = _background_residual(gray)
    r_in = resid[interior]
    otsu_t, _ = cv2.threshold(
        np.clip(r_in, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Otsu alone lands too low when the fly covers a small share of the crop;
    # the darkest few percent are the body core in every case. The absolute
    # floor keeps flat/empty wells from thresholding numerical noise.
    core_t = max(otsu_t, np.percentile(r_in, 95), 6.0)
    core = (resid >= core_t) & interior
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    if n < 2:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t
    best = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
    if stats[best, cv2.CC_STAT_AREA] < 20:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t
    seed = labels == best
    seed_area = int(seed.sum())
    t_low = max(0.45 * core_t, np.percentile(r_in, 80))
    mag = _gradient_magnitude(gray)
    m_t = np.percentile(mag[interior], 92)
    weak = ((resid > t_low) | (mag > m_t)) & interior
    region = seed.copy()
    for _ in range(15):
        grown = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        new = region | (weak & grown & interior)
        if (new == region).all() or new.sum() > 3.0 * seed_area:
            break
        region = new
    n2, labels2, _, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    anchor = set(np.unique(labels2[seed]).tolist()) - {0}
    keep = np.isin(labels2, list(anchor))
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    keep &= interior
    if keep.sum() < 25:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t
    result = np.full_like(crop, 255)
    result[keep] = crop[keep]
    return result, "isolated_v3", keep, resid, core_t


def _body_angle(keep, resid, core_t):
    """Principal axis of the dark body core only, not of wings/legs."""
    core = keep & (resid >= core_t)
    ys, xs = np.nonzero(core)
    if len(xs) < 20:
        ys, xs = np.nonzero(keep)
    coords = np.c_[xs, ys].astype(np.float64)
    _, _, vt = np.linalg.svd(coords - coords.mean(axis=0), full_matrices=False)
    angle = np.degrees(np.arctan2(vt[0][1], vt[0][0]))
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    return angle


def normalize_fly_v3(crop, mask):
    """Isolate v3, stretch contrast gently, rotate the body axis horizontal.

    Unlike v1/v2 there is no CLAHE and no unsharp mask: those amplified
    residual shading into mottled color spots on the body. Only a global
    percentile stretch of the fly onto the full range is applied, with the
    per-pixel gain clipped, so the fly's own coloring is preserved. The
    rotation axis comes from the dark body core so wings/legs cannot skew
    it; the 180-degree ambiguity is resolved with the wider abdomen half
    on the right. Falls back to the isolated crop on failure.
    """
    result, status, keep, resid, core_t = _isolate_v3(crop, mask)
    if status != "isolated_v3":
        return result, status
    interior = mask > 0
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    fly = interior & (gray < 250)
    if fly.sum() < 25:
        return result, "insufficient_foreground"
    lo, hi = np.percentile(gray[fly], [2, 98])
    if hi - lo < 8:
        return result, "flat_foreground"
    stretched = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255)
    ratio = np.divide(
        stretched,
        np.maximum(gray, 1e-3),
        out=np.ones_like(stretched),
        where=gray > 1e-3,
    )
    ratio = np.clip(ratio, 0.6, 1.8)
    out = np.clip(result.astype(np.float32) * ratio[..., None], 0, 255).astype(np.uint8)
    out[~fly] = 255
    angle = _body_angle(keep, resid, core_t)
    height, width = out.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(out, matrix, (width, height), borderValue=(255, 255, 255))
    rotated_fly = cv2.warpAffine(fly.astype(np.uint8), matrix, (width, height), borderValue=0) > 0
    ry, rx = np.nonzero(rotated_fly)
    if len(rx) >= 25:
        mid = rx.mean()
        left_width = float(np.std(rx[rx < mid])) if (rx < mid).any() else 0.0
        right_width = float(np.std(rx[rx >= mid])) if (rx >= mid).any() else 0.0
        if left_width > right_width:
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 180, 1.0)
            rotated = cv2.warpAffine(rotated, matrix, (width, height), borderValue=(255, 255, 255))
    rotated[~interior] = 255
    return rotated, "normalized_v3"


def tight_normalize_v3(crop, mask):
    """Normalize v3, then zoom to a square crop tightly around the fly."""
    normalized, status = normalize_fly_v3(crop, mask)
    if status != "normalized_v3":
        return normalized, status
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero((gray < 250) & (mask > 0))
    if len(xs) < 25:
        return normalized, "insufficient_foreground"
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    side = int(max(x1 - x0, y1 - y0) * 1.35) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left, top = cx - side // 2, cy - side // 2
    height, width = crop.shape[:2]
    out = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(width, left + side), min(height, top + side)
    out[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = normalized[
        sy0:sy1, sx0:sx1
    ]
    return out, "tight_normalized_v3"
