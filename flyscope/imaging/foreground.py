"""Deterministic fly isolation (v3). Source images are never modified.

Pipeline: Gaussian smoothing to suppress noise -> fused multi-detector edges
(Sobel, Prewitt, Roberts, Canny, DoG/LoG proxy) -> black-hat residual as the
darkness prior -> compact body-core seed -> hysteresis growth (strong /
thin / membrane layers) -> edge-localized boundary trim -> 3x3 closing.
Ambiguous/empty crops retain the well rather than silently erasing a possible
animal.
"""

from collections import OrderedDict

import cv2
import numpy as np

MASKED = "masked-rgb-square-white-0-1-v1"
ISOLATED_V3 = "masked-fly-residual-hysteresis-rgb-square-white-0-1-v3"
NORMALIZED_V3 = "masked-fly-residual-normalized-white-rgb-v3"
TIGHT_V3 = "masked-fly-residual-tight-normalized-white-rgb-v3"
PREPROCESSINGS = (MASKED, ISOLATED_V3, NORMALIZED_V3, TIGHT_V3)


def _gaussian_smooth(gray, scale=48.0):
    """Noise-suppressing smoothing before any edge detection."""
    sigma = max(1.5, min(gray.shape) / scale)
    return cv2.GaussianBlur(gray, (0, 0), sigma)


def _background_residual(gray):
    """Black-hat residual: how much darker each pixel is than its bright surround.

    The closing kernel spans the whole well, so the entire fly (body, wings,
    legs) registers as a dark object while broad well shading stays near zero.
    """
    h, w = gray.shape
    k = max(9, int(min(h, w) * 0.9) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32) - gray.astype(np.float32)


def _fused_edge_map(gray):
    """Fused multi-scale, multi-detector edge strength.

    Sobel, Prewitt, Roberts, Canny and |DoG| (LoG proxy) are computed on two
    Gaussian scales: a light one keeps 1px legs/antennae alive, a heavier one
    suppresses speckle noise before detection. Each map is normalized by
    its own 99th percentile and fused by max, so no single detector's blind
    spot drops a real edge. Canny provides non-maximum-localized (thin) edges.
    """
    fused = None
    for scale in (96.0, 48.0):
        smooth = _gaussian_smooth(gray, scale)
        sobel = np.hypot(
            cv2.Sobel(smooth, cv2.CV_32F, 1, 0, 3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, 3)
        )
        prewitt = np.hypot(
            cv2.filter2D(smooth, cv2.CV_32F, np.array([[1, 0, -1]] * 3, np.float32)),
            cv2.filter2D(smooth, cv2.CV_32F, np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], np.float32)),
        )
        roberts = np.hypot(
            cv2.filter2D(smooth, cv2.CV_32F, np.array([[1, 0], [0, -1]], np.float32)),
            cv2.filter2D(smooth, cv2.CV_32F, np.array([[0, 1], [-1, 0]], np.float32)),
        )
        med = float(np.median(smooth))
        canny = cv2.Canny(smooth, max(10.0, med * 0.66), max(20.0, med * 1.33)).astype(np.float32)
        sigma = max(1.5, min(smooth.shape) / scale)
        dog = np.abs(cv2.GaussianBlur(smooth, (0, 0), sigma * 1.6) - smooth)
        for m in (sobel, prewitt, roberts, canny * float(np.percentile(sobel, 99) or 1.0), dog):
            norm = m / (np.percentile(m, 99) or 1.0)
            fused = norm if fused is None else np.maximum(fused, norm)
    return fused.astype(np.float32)


def _mask_overlay(base, mask):
    """Red overlay of a binary mask on the image, for step inspection."""
    out = base.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return out


def _to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return img


def isolate_v3(crop, mask):
    """Residual + fused-edge hysteresis isolation: keep only the fly on white."""
    result, status, _, _, _ = _isolate_v3(crop, mask)
    return result, status


def _isolate_v3(crop, mask, steps=None):
    gray0 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Exclude the near-black surround that a bounding-square well polygon can
    # include; it saturates the residual/edge statistics. The well interior
    # and the fly are both brighter than this floor.
    interior = (mask > 0) & (gray0 > 8)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resid = _background_residual(gray)
    edge = _fused_edge_map(gray)
    r_in = resid[interior]
    e_in = edge[interior]
    if steps is not None:
        steps["01 raw crop"] = crop.copy()
        steps["02 gaussian smooth x2 (input to fused edges)"] = _to_bgr(_gaussian_smooth(gray, 48.0))
        steps["03 background residual (black-hat, on RAW gray)"] = _to_bgr(resid * 4)
        steps["04 fused edges sobel+prewitt+roberts+canny+dog (from step 02 scales)"] = _to_bgr(edge * 255 / max(1.0, np.percentile(e_in, 99)))
    otsu_t, _ = cv2.threshold(
        np.clip(r_in, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Otsu alone: a shadow smudge can be darker than the fly, so a p95 cutoff
    # can exclude the fly from the core entirely. The absolute floor keeps
    # flat/empty wells from thresholding numerical noise.
    core_t = max(otsu_t, 6.0)
    core = (resid >= core_t) & interior
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    if n < 2:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t
    # The fly is an interior object: rim/shadow crescents touch the crop border.
    # Prefer core components that do not touch the border; fall back to all.
    height0, width0 = gray.shape
    border_labels = set(np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ])).tolist()) - {0}
    interior_ids = [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= 20
        and stats[i, cv2.CC_STAT_AREA] / max(1, stats[i, 2] * stats[i, 3]) > 0.25
        and i not in border_labels
    ]
    candidates = interior_ids or [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= 20
        and stats[i, cv2.CC_STAT_AREA] / max(1, stats[i, 2] * stats[i, 3]) > 0.25
    ]
    if not candidates:
        candidates = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    if not candidates:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t

    def score(i):
        # Darkest compact interior component wins: a smudge can be bigger or
        # darker, but the fly is the darkest compact object inside the well.
        extent = stats[i, cv2.CC_STAT_AREA] / max(1, stats[i, 2] * stats[i, 3])
        depth = float(np.median(resid[labels == i]))
        return stats[i, cv2.CC_STAT_AREA] * min(extent, 1.0) ** 2 * depth

    best = max(candidates, key=score)
    seed = labels == best
    seed_area = int(seed.sum())
    # Thresholds are relative to the body's own darkness, not to the core
    # cutoff, so a small fly does not lower them into the shading range.
    body_level = float(np.median(resid[seed]))
    t_strong = max(0.45 * body_level, np.percentile(r_in, 82))
    t_membrane = max(0.15 * body_level, np.percentile(r_in, 70))
    t_thin = max(0.07 * body_level, np.percentile(r_in, 60))
    t_blob = max(0.2 * body_level, np.percentile(r_in, 75))
    # Absolute floors (relative to the edge map's own p99) stop near-zero
    # noise from counting as an edge and chaining the growth into smudges.
    m_strong = max(np.percentile(e_in, 95), 0.35 * np.percentile(e_in, 99))
    m_thin = max(np.percentile(e_in, 75), 0.08 * np.percentile(e_in, 99))
    local_mean = cv2.boxFilter(resid, -1, (7, 7), normalize=True)
    height, width = gray.shape
    near_k = max(3, int(min(height, width) * 0.2) | 1)
    near = cv2.dilate(seed.astype(np.uint8), np.ones((near_k, near_k), np.uint8)) > 0
    # Dark residual grows freely (the fly is dark); strong EDGES only near
    # the seed, otherwise rim/smudge edges flood the growth.
    strong = ((resid > t_strong) | ((edge > m_strong) & near)) & interior
    # Faint but locally edged pixels trace thin legs/antennae; the residual
    # floor and the local-mean guard keep smooth blobs (smudges, shadow)
    # from qualifying.
    thin = ((resid > t_thin) & (edge > m_thin) & (local_mean < t_blob)) & interior
    # Faint membrane (translucent wings) near the body, but only where locally
    # edged, so broad shadow/smudge areas do not flood in.
    membrane = (resid > t_membrane) & (edge > m_thin) & interior & near
    weak = strong | thin | membrane
    if steps is not None:
        steps["05 body core seed"] = _mask_overlay(crop, seed)
        steps["06 weak layer (strong|thin|membrane)"] = _mask_overlay(crop, weak)
    region = seed.copy()
    for _ in range(30):
        grown = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        new = region | (weak & grown & interior)
        if (new == region).all() or new.sum() > 4.0 * seed_area:
            break
        region = new
    n2, labels2, _, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    anchor = set(np.unique(labels2[seed]).tolist()) - {0}
    keep = np.isin(labels2, list(anchor)) & interior
    # Edge-localized trim: the silhouette must end on an edge or stay dark.
    # Additionally, if the strong edges close a contour around the body,
    # keep everything inside it (faint wing interiors have no edge of their
    # own) while excluding dark smudges outside that contour.
    # Trim priority is the EDGES, not the darkness: wing membrane has a
    # distinct edge to the background and must survive; gradual shadow has no
    # edge and must be dropped even though its residual is moderate.
    m_trim = max(np.percentile(e_in, 95), 0.2 * np.percentile(e_in, 99))
    edge_band = cv2.dilate(((edge > m_trim) & interior).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # The well rim is a strong edge ring at the interior border; never let it
    # anchor the mask. The fly is well inside the well.
    rim_band = cv2.dilate((interior.astype(np.uint8) ^ cv2.erode(interior.astype(np.uint8), np.ones((9, 9), np.uint8))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    edge_band &= ~rim_band
    keep = keep & ((resid > t_strong) | edge_band | thin)
    # Conditional fringe trim: drop only outer-boundary pixels that are barely
    # darker than the well (the gray halo). Dark boundary pixels (body edge,
    # legs) survive, so this never eats appendages.
    boundary = keep & ~cv2.erode(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    keep = keep & ~(boundary & (resid < 0.25 * body_level))
    walls = cv2.dilate((edge > m_trim).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(walls, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sy, sx = np.nonzero(seed)
    if len(sx):
        px, py = int(sx[0]), int(sy[0])
        best_contour = None
        best_area = None
        for c in contours:
            if cv2.pointPolygonTest(c, (px, py), False) < 0:
                continue
            area = cv2.contourArea(c)
            if area > 6.0 * max(1.0, keep.sum()) or area > 0.25 * interior.sum():
                continue
            if best_area is None or area < best_area:
                best_contour, best_area = c, area
        if best_contour is not None:
            inside = np.zeros(keep.shape, np.uint8)
            cv2.drawContours(inside, [best_contour], -1, 1, -1)
            keep = (keep & ((resid > 0.35 * body_level) | edge_band | thin)) | (keep & inside.astype(bool))
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    keep &= interior
    # Re-anchor after the trim: it can sever thin connections, so keep only
    # components still attached to the body seed.
    n3, labels3, _, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8))
    anchor = set(np.unique(labels3[seed]).tolist()) - {0}
    keep = np.isin(labels3, list(anchor))
    if steps is not None:
        steps["07 grown mask (hysteresis)"] = _mask_overlay(crop, region)
        steps["08 edge-trimmed + closed mask"] = _mask_overlay(crop, keep)
    if keep.sum() < 25:
        return crop.copy(), "no_reliable_foreground", None, resid, core_t
    result = np.full_like(crop, 255)
    result[keep] = crop[keep]
    if steps is not None:
        steps["09 isolated fly on white"] = result.copy()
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


def normalize_fly_v3(crop, mask, steps=None):
    """Isolate v3, stretch contrast gently, rotate the body axis horizontal.

    Only a global percentile stretch of the fly onto the full range is
    applied, with the per-pixel gain clipped, so the fly's own coloring is
    preserved (no CLAHE/unsharp mottling). The rotation axis comes from
    the dark body core so wings/legs cannot skew it; the 180-degree ambiguity
    is resolved with the wider abdomen half on the right. Falls back to the
    isolated crop on failure.
    """
    result, status, keep, resid, core_t = _isolate_v3(crop, mask, steps)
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
    if steps is not None:
        steps["10 contrast stretch (clipped global)"] = out.copy()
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
    if steps is not None:
        steps["11 rotated horizontal (body axis)"] = rotated.copy()
    return rotated, "normalized_v3"


def tight_normalize_v3(crop, mask, steps=None):
    """Normalize v3, then zoom to a square crop tightly around the fly."""
    normalized, status = normalize_fly_v3(crop, mask, steps)
    if status != "normalized_v3":
        return normalized, status
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero((gray < 250) & (mask > 0))
    if len(xs) < 25:
        return normalized, "insufficient_foreground"
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    side = int(max(x1 - x0, y1 - y0) * 1.2) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left, top = cx - side // 2, cy - side // 2
    height, width = crop.shape[:2]
    out = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(width, left + side), min(height, top + side)
    out[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = normalized[
        sy0:sy1, sx0:sx1
    ]
    if steps is not None:
        steps["12 tight square crop (model input)"] = out.copy()
    return out, "tight_normalized_v3"


def preprocessing_steps(crop, mask):
    """Every v3 preprocessing step in order, as named BGR images (for inspection)."""
    steps = OrderedDict()
    tight_normalize_v3(crop, mask, steps)
    return steps
