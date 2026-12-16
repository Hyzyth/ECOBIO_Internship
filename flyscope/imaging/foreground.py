"""Deterministic fly isolation (v3). Source images are never modified.

Pipeline (per well crop): Gaussian smoothing -> LAB black-hat darkness + brownness
core -> Canny edges as a barrier -> flood-fill background from the rim (shadow
cannot cross an edge) -> rim-reflection cleanup + largest blob -> thin-line leg
detection (small-kernel black-hat + hysteresis) -> iterative halo peel that stops
at edges -> pale-patch removal -> targeted thin-and-pale erosion -> leg
reattachment along darkest paths -> keep the main blob. Ambiguous/empty crops
retain the well rather than silently erasing a possible animal.
"""

from collections import OrderedDict

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MASKED = "masked-rgb-square-white-0-1-v1"
ISOLATED_V3 = "masked-fly-residual-hysteresis-rgb-square-white-0-1-v3"
NORMALIZED_V3 = "masked-fly-residual-normalized-white-rgb-v3"
TIGHT_V3 = "masked-fly-residual-tight-normalized-white-rgb-v3"
PREPROCESSINGS = (MASKED, ISOLATED_V3, NORMALIZED_V3, TIGHT_V3)

# Tunables are in pixels for ~260x180 well crops; size-dependent ones scale.
P = dict(
    sigma=0.7,
    rim_frac=0.87,
    core_dark=50,
    core_chroma=14,
    canny=(20, 55),
    close=5,
    edge_margin=4,
    leg_low=7,
    leg_high=18,
    peel=8,
    peel_dark=22,
    peel_chroma=8,
    patch_dark=10,
    thin_dark=30,
    bridge_gap=14,
    bridge_dark=5,
    rim_width=10,
)


def _disk(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


def _hysteresis(img, low, high):
    """Hysteresis threshold: weak pixels kept only if connected to a strong one."""
    strong = img > high
    if not strong.any():
        return strong
    n, lbl = cv2.connectedComponents(strong.astype(np.uint8), connectivity=8)
    keep = np.unique(lbl[(img > low) & (lbl > 0)])
    return np.isin(lbl, keep)


def _route_dark(cost, start, end):
    """Shortest path on the 8-connected grid with edge weight = euclidean step x cost."""
    h, w = cost.shape
    flat = cost.ravel()
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, data = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            step = np.hypot(dx, dy)
            src = idx[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
            dst = idx[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
            rows.append(src.ravel())
            cols.append(dst.ravel())
            data.append((flat[src.ravel()] + flat[dst.ravel()]) * 0.5 * step)
    graph = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w))
    dist, prev = dijkstra(graph, indices=idx[start], return_predecessors=True)
    path = [idx[end]]
    cur = idx[end]
    while cur != idx[start] and prev[cur] >= 0:
        cur = prev[cur]
        path.append(cur)
    path = np.array(path)
    path = np.c_[path // w, path % w]
    return path


def _well_disk(mask, gray):
    """The vial disk. Only auto-detect when there is a dark surround around a
    bright well; otherwise the given mask already is the well."""
    if (mask > 0).mean() < 0.8:
        return mask > 0
    if not (np.percentile(gray, 10) < 60 and np.percentile(gray, 90) > 120):
        return mask > 0
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n < 2:
        return mask > 0
    disk = (labels == max(range(1, n), key=lambda i: stats[i, 4])).astype(np.uint8)
    contours, _ = cv2.findContours(disk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return out > 0


def _inner_region(vial):
    ys, xs = np.nonzero(vial)
    centre = (int(round(xs.mean())), int(round(ys.mean())))
    radius = int(np.sqrt(vial.sum() / np.pi) * P["rim_frac"])
    return cv2.circle(np.zeros_like(vial, dtype=np.uint8), centre, radius, 1, -1).astype(bool)


def _to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return img


def _mask_overlay(base, mask):
    out = base.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return out


def isolate_v3(crop, mask):
    """Isolate the fly on white (v3 flood/barrier pipeline)."""
    result, status, _, _, _ = _isolate_v3(crop, mask)
    return result, status


def _isolate_v3(crop, mask, steps=None):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    vial = _well_disk(mask, gray)
    roi = _inner_region(vial)
    if roi.sum() < 100:
        return crop.copy(), "no_reliable_foreground", None, None, None
    h, w = gray.shape
    bg_kernel = max(21, int(min(h, w) * 0.23) | 1)

    # 1. Smooth; fill outside the vial with the interior median so the outer
    #    edge of the frame does not create a fake contour.
    filled = crop.copy()
    filled[~vial] = np.median(crop[vial], axis=0)
    smooth = cv2.GaussianBlur(filled, (0, 0), P["sigma"])
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, b = lab[..., 0], lab[..., 2]

    # 2. Core: surely-fly pixels - dark against the local background or brown.
    dark = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, _disk(bg_kernel))
    chroma = np.clip(b - np.median(b[roi]), 0, None)
    dark[~roi] = 0
    chroma[~roi] = 0
    core = (dark > P["core_dark"]) | (chroma > P["core_chroma"])
    if core.sum() < 25:
        return crop.copy(), "no_reliable_foreground", None, dark, P["core_dark"]

    # 3. Canny edges inside the rim band act as the barrier.
    inside = cv2.erode(roi.astype(np.uint8), _disk(2 * P["edge_margin"] + 1)) > 0
    edges = (cv2.Canny(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), *P["canny"], L2gradient=True) > 0) & inside

    # 4. Barrier: edges + core, closed so the outline has no small gaps.
    barrier = cv2.morphologyEx((edges | core).astype(np.uint8), cv2.MORPH_CLOSE, _disk(P["close"]))

    # 5. Flood from the rim: pixels reachable without crossing a barrier are
    #    background, however much the shadow darkens them.
    _, lbl = cv2.connectedComponents((barrier == 0).astype(np.uint8), connectivity=4)
    outside = cv2.dilate((~roi).astype(np.uint8), _disk(5)) > 0
    background = np.isin(lbl, np.unique(lbl[outside & (lbl > 0)]))
    filled_shape = (~background & roi).astype(np.uint8)

    # 6. Remove thin reflections along the rim, keep the largest blob.
    band = cv2.erode(roi.astype(np.uint8), _disk(2 * P["rim_width"] + 1)) == 0
    thick = cv2.morphologyEx(filled_shape, cv2.MORPH_OPEN, _disk(5))
    cleaned = np.where(band, thick, filled_shape).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    fly = np.zeros_like(cleaned)
    if n > 1:
        fly = (lbl == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    body = fly.copy()

    # 7. Legs: small-kernel black-hat responds to thin dark lines, not shadow.
    thin = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, _disk(7))
    thin[~roi] = 0
    legs = _hysteresis(thin, P["leg_low"], P["leg_high"]) & roi

    # 8. Peel the halo: from outside, eat pale edge-free pixels, stop at edges.
    pale = ~edges & (dark < P["peel_dark"]) & (chroma < P["peel_chroma"]) & ~legs
    gone = body == 0
    for _ in range(P["peel"]):
        gone |= (cv2.dilate(gone.astype(np.uint8), _disk(3)) > 0) & pale
    fly = (~gone | legs).astype(np.uint8)

    # 9. Remove pale patches boxed in by edges (e.g. between head and leg).
    n, lbl = cv2.connectedComponents((fly.astype(bool) & ~edges & ~legs).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        part = lbl == i
        if np.median(dark[part]) < P["patch_dark"] and np.median(chroma[part]) < P["peel_chroma"]:
            fly[part] = 0

    # 10. Targeted erosion: remove only what is BOTH thin and pale.
    wide = cv2.morphologyEx(fly, cv2.MORPH_OPEN, _disk(3))
    fly[(wide == 0) & (dark < P["thin_dark"]) & ~core] = 0

    # 11. Reattach split leg pieces along the darkest path, if it follows a line.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fly)
    if n > 2:
        main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        from scipy.ndimage import distance_transform_edt

        dist, near_idx = distance_transform_edt(lbl != main, return_indices=True)
        for i in range(1, n):
            if i == main or stats[i, cv2.CC_STAT_AREA] <= 8:
                continue
            ys, xs = np.nonzero(lbl == i)
            k = int(np.argmin(dist[ys, xs]))
            if dist[ys[k], xs[k]] > P["bridge_gap"]:
                continue
            start = (int(ys[k]), int(xs[k]))
            end = (int(near_idx[0][start]), int(near_idx[1][start]))
            path = _route_dark(1.0 / (1.0 + thin), start, end)
            if thin[tuple(path.T)].mean() >= P["bridge_dark"]:
                bridge = np.zeros_like(fly)
                bridge[tuple(path.T)] = 1
                fly |= cv2.dilate(bridge, _disk(3))

    # 12. Keep the main blob and pieces close to it.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fly, connectivity=8)
    if n > 1:
        main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        near = cv2.dilate((lbl == main).astype(np.uint8), _disk(7)) > 0
        keep_ids = [i for i in np.unique(lbl[near]) if i and stats[i, cv2.CC_STAT_AREA] > 8]
        fly = np.isin(lbl, keep_ids).astype(np.uint8)
    keep = fly > 0
    if keep.sum() < 25:
        return crop.copy(), "no_reliable_foreground", None, dark, P["core_dark"]

    if steps is not None:
        steps["01 raw crop"] = crop.copy()
        steps["02 vial interior"] = _to_bgr(roi.astype(np.uint8) * 255)
        steps["03 gaussian smooth"] = smooth.copy()
        steps["04 darkness (black-hat)"] = _to_bgr(dark)
        steps["05 brownness (LAB b*)"] = _to_bgr(chroma * 8)
        steps["06 core (dark or brown)"] = _mask_overlay(crop, core)
        steps["07 canny edges (barrier)"] = _mask_overlay(crop, edges)
        steps["08 flooded background"] = _mask_overlay(crop, background)
        steps["09 body blob (rim cleaned)"] = _mask_overlay(crop, body)
        steps["10 thin lines (legs)"] = _mask_overlay(crop, legs)
        steps["11 final mask (peel+patch+bridge)"] = _mask_overlay(crop, keep)
    result = np.full_like(crop, 255)
    result[keep] = crop[keep]
    if steps is not None:
        steps["12 isolated fly on white"] = result.copy()
    return result, "isolated_v3", keep, dark, float(P["core_dark"])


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
        steps["13 contrast stretch (clipped global)"] = out.copy()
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
        steps["14 rotated horizontal (body axis)"] = rotated.copy()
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
        steps["15 tight square crop (model input)"] = out.copy()
    return out, "tight_normalized_v3"


def preprocessing_steps(crop, mask):
    """Every v3 preprocessing step in order, as named BGR images (for inspection)."""
    steps = OrderedDict()
    tight_normalize_v3(crop, mask, steps)
    return steps
