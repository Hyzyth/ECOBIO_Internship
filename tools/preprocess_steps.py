#!/usr/bin/env python3
"""Dump every v3 preprocessing step for one well image, one PNG per step plus a labeled montage.

Usage: python3 tools/preprocess_steps.py --image WELL.png [--wells '[{"points":[[...]]}]'] --output DIR
Without --wells the whole frame is treated as the well.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--wells", default=None, help="JSON well list; default: whole frame")
    p.add_argument("--output", required=True)
    p.add_argument("--tile", type=int, default=256)
    args = p.parse_args()

    from flyscope.imaging.foreground import preprocessing_steps

    image = cv2.imread(args.image)
    if image is None:
        p.error("Unreadable image.")
    if args.wells:
        wells = json.loads(args.wells)
        points = np.asarray(wells[0]["points"], np.float64) * [image.shape[1], image.shape[0]]
    else:
        # Auto-detect the well: the bright disk on a dark surround. Use its
        # contour so the mask matches what the app passes (well polygon),
        # not the whole frame.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
        disk = max(range(1, n), key=lambda i: stats[i, 4]) if n > 1 else 0
        comp = (labels == disk).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    left, top = np.maximum(0, np.floor(points.min(axis=0))).astype(int)
    right, bottom = np.minimum(image.shape[1::-1], np.ceil(points.max(axis=0))).astype(int)
    crop = image[top:bottom, left:right].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(points - [left, top]).astype(np.int32)], 255)

    steps = preprocessing_steps(crop, mask)
    out = Path(args.output)
    if out.exists():
        p.error("Use a new output directory.")
    out.mkdir(parents=True)
    import re

    def file_safe(name):
        return re.sub(r'[^A-Za-z0-9_.-]+', "_", name).strip("_")

    def fit_label(text, width, font, scale, thickness):
        """Truncate with an ellipsis so the label never exceeds the tile width."""
        if cv2.getTextSize(text, font, scale, thickness)[0][0] <= width - 8:
            return text
        while text and cv2.getTextSize(text + "...", font, scale, thickness)[0][0] > width - 8:
            text = text[:-1]
        return text + "..."

    bar_h, font, fscale, fthick = 26, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
    tiles = []
    for i, (name, img) in enumerate(steps.items()):
        (out / f"{i:02d}-{file_safe(name.split(' ', 1)[1])}.png").write_bytes(
            cv2.imencode(".png", img)[1].tobytes()
        )
        tile = cv2.resize(img, (args.tile, args.tile))
        bar = np.full((bar_h, args.tile, 3), 255, np.uint8)
        label = fit_label(name, args.tile, font, fscale, fthick)
        cv2.putText(bar, label, (4, bar_h - 8), font, fscale, (0, 0, 0), fthick, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, tile], axis=0))
    cols = min(4, len(tiles))
    rows = [np.concatenate(tiles[i : i + cols], axis=1) for i in range(0, len(tiles), cols)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(out / "montage.png"), np.concatenate(rows, axis=0))
    print(json.dumps({"steps": len(steps), "output": str(out)}))


if __name__ == "__main__":
    main()
