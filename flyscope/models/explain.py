"""Visualize what a trained suite model learned, per architecture kind.

- CNN models (resnet18/resnet50, temporal-cnn, deepethogram): Grad-CAM-style
  class activation map from the last convolutional layer, overlaid on the model
  input both unmasked and masked to the fly, plus cam_mass_on_fly (the fraction
  of CAM mass on the foreground) in the JSON summary (temporal models: CAM
  averaged over the window, shown on the last frame; deepethogram:
  appearance-stream CAM).
- sleap-rf: predicted pose overlaid on the crop + permutation importance of the
  keypoint-distance features (which anatomical distances drive the state forest).
- dinov2-rf: per-patch leave-one-out saliency rendered as a heatmap over the
  DINOv2 patch grid, both unmasked and masked to the fly, plus
  saliency_mass_on_fly in the JSON summary (which image regions drive the
  state forest).

Deterministic given the checkpoint and inputs. Writes a PNG report and a JSON
summary next to it.
"""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np


def last_conv_module(network):
    import torch

    convs = [
        m for m in network.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))
    ]
    return convs[-1] if convs else None


def grad_cam(network, inputs, target, device):
    """Class activation map from the last conv layer. inputs: batch tensor."""
    import torch

    layer = last_conv_module(network)
    if layer is None:
        return None, None
    acts, grads = [], []
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        network.zero_grad()
        out = network(inputs)
        out[0, target].backward()
    finally:
        h1.remove()
        h2.remove()
    a, g = acts[0], grads[0]
    if g.dim() == 5:  # Conv3d: average the CAM over time
        g, a = g.mean(dim=2), a.mean(dim=2)
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * a).sum(dim=1))[0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-9)
    return cam.detach().cpu().numpy(), out.detach()


def fly_mask(rgb, grow=5):
    """Foreground of an RGB model input (white background), same criterion as
    tight_normalize_v3 (gray < 250), lightly closed/grown to keep wings and legs."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = (gray < 250).astype(np.uint8)
    disk = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(5))
    return cv2.dilate(m, disk(grow)).astype(np.float32)


def overlay_cam(rgb, cam, mask_to_fly=True):
    """cam is already resized to rgb's size. Alpha follows CAM strength, so
    low-importance pixels keep the original image instead of a blue tint."""
    if mask_to_fly:
        cam = cam * cv2.GaussianBlur(fly_mask(rgb), (0, 0), 2)
        cam = cam / (cam.max() + 1e-9)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    alpha = (0.65 * cam)[..., None]
    over = alpha * heat + (1 - alpha) * rgb.astype(np.float32) / 255
    return (np.clip(over, 0, 1) * 255).astype(np.uint8)


def cam_overlay_panels(rgb, cam, size, label):
    """Unmasked and fly-masked CAM overlays plus the honest attention metric."""
    full = resize_cam(cam, size)
    mass_on_fly = float((full * fly_mask(rgb)).sum() / (full.sum() + 1e-9))
    panels = [
        (f"{label} (unmasked)", overlay_cam(rgb, full, mask_to_fly=False), "image"),
        (f"{label} (masked to fly)", overlay_cam(rgb, full, mask_to_fly=True), "image"),
    ]
    return panels, {"cam_mass_on_fly": mass_on_fly}


def resize_cam(cam, size):
    """Upsample a low-resolution CAM for overlay without blocky cells.

    The last conv feature map is much smaller than the model input (e.g.
    4x4 for a 128px ResNet), so a plain resize shows hard-edged squares.
    Bilinear resize followed by a mild full-size Gaussian keeps the peak
    location and removes the block artifacts.
    """
    cam = cam.astype(np.float32)
    up = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    peak = up.max()
    if peak <= 1e-9:
        return up
    sigma = max(1.0, size / max(cam.shape) / 4.0)
    return cv2.GaussianBlur(up, (0, 0), sigma) / peak


def patch_fly_mask(rgb, side):
    """Patch-grid version of fly_mask: a patch is on the fly if any foreground
    pixel falls inside it (area downsample, so thin legs/wings still count)."""
    return (
        cv2.resize(fly_mask(rgb), (side, side), interpolation=cv2.INTER_AREA) > 1e-3
    ).astype(np.float32)


def saliency_mass_on_fly(grid, rgb):
    """Fraction of positive patch-saliency mass on fly patches."""
    pos = np.clip(grid, 0, None)
    pm = patch_fly_mask(rgb, grid.shape[0])
    return float((pos * pm).sum() / (pos.sum() + 1e-9))


def patch_saliency_overlay(rgb, grid, mask_to_fly=True):
    """Alpha follows patch saliency, so background patches keep the original
    image instead of a heat tint."""
    g = np.clip(grid / (grid.max() + 1e-9), 0, 1)
    if mask_to_fly:
        pm = cv2.GaussianBlur(patch_fly_mask(rgb, grid.shape[0]), (0, 0), 1)
        g = g * pm
        g = g / (g.max() + 1e-9)
    size = rgb.shape[0]
    heat = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    heat = cv2.resize(heat, (size, size), interpolation=cv2.INTER_NEAREST)
    alpha = (0.65 * cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST))[..., None]
    over = alpha * heat + (1 - alpha) * rgb.astype(np.float32) / 255
    return (np.clip(over, 0, 1) * 255).astype(np.uint8)


def permutation_importance(forest, features, labels, top_k):
    """Mean drop in target-class probability when each feature is permuted.

    forest: compiled forest dict; features: (N, F); labels: int class index per
    sample, or None to use the model's own prediction as the target.
    """
    from flyscope.models.runtime import forest_probabilities

    base = forest_probabilities(forest, features)
    targets = np.asarray(labels) if labels is not None else base.argmax(axis=1)
    base_score = float(base[np.arange(len(base)), targets].mean())
    rng = np.random.default_rng(2026)
    scores = {}
    for j in range(features.shape[1]):
        permuted = features.copy()
        permuted[:, j] = rng.permutation(permuted[:, j])
        scores[j] = base_score - float(
            forest_probabilities(forest, permuted)[np.arange(len(base)), targets].mean()
        )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return ranked, base_score


def patch_saliency(forest, cls, patch, target):
    """Leave-one-patch-out saliency for a single frame's target class."""
    from flyscope.models.runtime import forest_probabilities

    cls = cls.reshape(1, -1)
    base = forest_probabilities(forest, np.concatenate([cls, patch.mean(axis=0, keepdims=True)], axis=1))[0, target]
    mean_patch = patch.mean(axis=0)
    grid = np.zeros(patch.shape[0])
    for i in range(patch.shape[0]):
        modified = patch.copy()
        modified[i] = mean_patch
        p = forest_probabilities(
            forest, np.concatenate([cls, modified.mean(axis=0, keepdims=True)], axis=1)
        )[0, target]
        grid[i] = base - p
    side = int(np.sqrt(patch.shape[0]))
    return grid.reshape(side, side)


def patch_importance(forest, cls, patches, labels, top_k):
    """Per-patch permutation importance for token features (N, P, D patches)."""
    from flyscope.models.runtime import forest_probabilities

    features = np.concatenate([cls, patches.mean(axis=1)], axis=1)
    base = forest_probabilities(forest, features)
    targets = np.asarray(labels) if labels is not None else base.argmax(axis=1)
    base_score = float(base[np.arange(len(base)), targets].mean())
    rng = np.random.default_rng(2026)
    n, p, _ = patches.shape
    grid = np.zeros(p)
    for i in range(p):
        permuted = patches.copy()
        permuted[:, i, :] = patches[rng.permutation(n), i, :]
        score = forest_probabilities(
            forest, np.concatenate([cls, permuted.mean(axis=1)], axis=1)
        )[np.arange(n), targets].mean()
        grid[i] = base_score - float(score)
    side = int(np.sqrt(p))
    ranked = sorted(
        ((r * side + c, float(grid[r * side + c])) for r in range(side) for c in range(side)),
        key=lambda kv: kv[1],
        reverse=True,
    )[:top_k]
    return grid.reshape(side, side), ranked, base_score


def pose_feature_names(nodes):
    names = ["visible_fraction", "mean_score"]
    for a, b in itertools.combinations(range(len(nodes)), 2):
        names.append(f"dist_{nodes[a]}<->{nodes[b]}")
    return names


def prob_lines(probs):
    from flyscope.models.runtime import CLASSES

    best = max(range(len(CLASSES)), key=lambda i: probs[i])
    return [
        (f"{CLASSES[i]}: {probs[i]:.2f}" + ("  ← predicted" if i == best else ""), i == best)
        for i in range(len(CLASSES))
    ]


def save_report(path, panels, title, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import textwrap

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5))
    if len(panels) == 1:
        axes = [axes]
    for ax, (name, content, kind) in zip(axes, panels):
        if kind == "bar":
            labels, values = zip(*content)
            wrapped = ["\n".join(textwrap.wrap(str(l), 26)) for l in labels]
            bars = ax.barh(range(len(labels)), values)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
            ax.set_xlim(0, max(values) * 1.18 if values else 1)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(wrapped, fontsize=7)
            ax.invert_yaxis()
        elif kind == "text":
            for i, (line, bold) in enumerate(content):
                ax.text(
                    0.05,
                    0.92 - i * 0.16,
                    line,
                    transform=ax.transAxes,
                    fontsize=12,
                    fontweight="bold" if bold else "normal",
                )
        else:
            ax.imshow(content)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    Path(str(path).rsplit(".", 1)[0] + ".json").write_text(json.dumps(summary, indent=2))


def build_window_clip(data, annotation_id, size, window):
    """Causal window for a temporal model, padded with the first available frame."""
    _, annotation = data.annotations[annotation_id]
    well = annotation["well_uid"]
    frame = annotation["frame_index"]
    images = []
    for f in range(max(0, frame - window + 1), frame + 1):
        candidate = f"f{f + 1}-{well}"
        images.append(data.sample(candidate, size)[0] if candidate in data.annotations else None)
    if images[-1] is None:
        raise ValueError("Annotation frame not found in the dataset.")
    first = next(im for im in images if im is not None)
    images = [first if im is None else im for im in images]
    return [images[0]] * (window - len(images)) + images


class ExplainData:
    """Minimal role-agnostic view of an export (train OR test) for explanations."""

    def __init__(self, root, preprocessing, size):
        import json as _json
        from flyscope.data.datasets import Dataset

        root = Path(root)
        role = _json.loads((root / "annotations.json").read_text()).get("role", "train")
        self.dataset = Dataset(root, role)
        self.preprocessing = preprocessing
        self.size = size
        self.annotations = {aid: (self.dataset, a) for aid, a in self.dataset.annotations.items()}

    def sample(self, identity, size=None):
        from flyscope.models.runtime import crop_rgb

        _, a = self.annotations[identity]
        rgb, _ = crop_rgb(
            self.dataset.image(a["image_path"]),
            a["boundary_normalized"],
            size or self.size,
            self.preprocessing,
        )
        return rgb, None


def resolve_inputs(dataset, annotation, image, well_points, preprocessing, size):
    """Accept either --image/--well or --dataset/--annotation (exact geometry)."""
    if image is None or well_points is None:
        if dataset is None or annotation is None:
            raise ValueError(
                "Provide either --image with --well, or --dataset with --annotation."
            )
        data = ExplainData(dataset, preprocessing, size)
        _, a = data.annotations[annotation]
        image = str(data.dataset.root / a["image_path"])
        well_points = a["boundary_normalized"]
        return image, well_points, data
    return image, well_points, (
        ExplainData(dataset, preprocessing, size) if dataset is not None else None
    )


def explain(model_dir, image=None, well_points=None, dataset=None, annotation=None,
            max_samples=48, top_k=12, output="model-explanation.png", target_class=None,
            note=None):
    """Produce the explanation report. Returns the JSON summary dict."""
    import torch

    from flyscope.imaging.foreground import MASKED
    from flyscope.models.runtime import (
        CLASSES,
        SuiteModel,
        crop_rgb,
        forest_probabilities,
        normalize,
        pose_features,
        pose_input,
        tensor,
    )

    model = SuiteModel(Path(model_dir) / "model.json", device="cpu")
    kind, size = model.kind, model.size
    device = torch.device("cpu")
    summary = {
        "architecture": kind,
        "image_size": size,
        "preprocessing": model.meta["preprocessing"],
    }
    try:
        image, well_points, data = resolve_inputs(
            dataset, annotation, image, well_points, model.meta["preprocessing"], size
        )
        raw = cv2.imdecode(np.frombuffer(Path(image).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError("Unreadable --image.")
        raw_crop, _ = crop_rgb(raw, well_points, size, MASKED)
        if kind in ("resnet18", "resnet50", "sleap-rf", "dinov2-rf"):
            crop, _ = crop_rgb(raw, well_points, size, model.meta["preprocessing"])
            images = [crop]
        else:
            images = build_window_clip(data, annotation, size, model.meta["window"])

        if kind in ("resnet18", "resnet50"):
            x = normalize(tensor(images, device))
            with torch.inference_mode():
                probs = model.network(x).softmax(1)[0].cpu().numpy()
            target = CLASSES.index(target_class) if target_class else int(probs.argmax())
            cam, _ = grad_cam(model.network, x, target, device)
            summary["prediction"] = CLASSES[int(probs.argmax())]
            summary["cam_target_class"] = CLASSES[target]
            summary["probabilities"] = dict(zip(CLASSES, map(float, probs)))
            panels = [("raw well crop", raw_crop, "image"), ("model input", images[0], "image")]
            if cam is not None:
                cam_panels, cam_stats = cam_overlay_panels(images[0], cam, size, f"grad-cam ({CLASSES[target]})")
                panels.extend(cam_panels)
                summary.update(cam_stats)
                summary["grad_cam_max"] = float(cam.max())
            panels.append(("class probabilities", prob_lines(probs), "text"))
        elif kind == "temporal-cnn":
            window = model.meta["window"]
            x = normalize(tensor(images, device)).reshape(1, window, 3, size, size)
            with torch.inference_mode():
                probs = model.network(x).softmax(1)[0].cpu().numpy()
            target = CLASSES.index(target_class) if target_class else int(probs.argmax())
            cam, _ = grad_cam(model.network, x, target, device)
            summary["prediction"] = CLASSES[int(probs.argmax())]
            summary["cam_target_class"] = CLASSES[target]
            summary["probabilities"] = dict(zip(CLASSES, map(float, probs)))
            panels = [("last frame of window", images[-1], "image")]
            if cam is not None:
                cam_panels, cam_stats = cam_overlay_panels(images[-1], cam, size, "grad-cam over window")
                panels.extend(cam_panels)
                summary.update(cam_stats)
                summary["grad_cam_max"] = float(cam.max())
            panels.append(("class probabilities", prob_lines(probs), "text"))
        elif kind == "deepethogram":
            window = model.meta["window"]
            x = normalize(tensor(images, device)).reshape(1, window, 3, size, size)
            with torch.inference_mode():
                current, fusion_logits = model.network.features(x)
                if model.meta.get("deepethogram_variant") == "two-stream":
                    logits = fusion_logits
                else:
                    history = torch.stack([current[0]] * window, dim=1).unsqueeze(0)
                    logits = model.network.temporal(history)[:, :, -1]
                probs = logits.softmax(1)[0].cpu().numpy()
            target = CLASSES.index(target_class) if target_class else int(probs.argmax())
            cam, _ = grad_cam(model.network.spatial, normalize(tensor([images[-1]], device)), target, device)
            summary["prediction"] = CLASSES[int(probs.argmax())]
            summary["cam_target_class"] = CLASSES[target]
            summary["probabilities"] = dict(zip(CLASSES, map(float, probs)))
            panels = [("raw last frame", raw_crop, "image"), ("last frame of window", images[-1], "image")]
            if cam is not None:
                cam_panels, cam_stats = cam_overlay_panels(images[-1], cam, size, "appearance grad-cam")
                panels.extend(cam_panels)
                summary.update(cam_stats)
                summary["grad_cam_max"] = float(cam.max())
            panels.append(("class probabilities", prob_lines(probs), "text"))
        elif kind == "sleap-rf":
            poses = model.pose.predict([pose_input(im) for im in images], ["well-0"])
            pose = poses[0]
            overlay = images[0].copy()
            edges = []
            try:
                pose_meta = json.loads((model.root / "pose/pose.json").read_text())
                edges = [
                    (pose_meta["configuration"]["nodes"].index(a), pose_meta["configuration"]["nodes"].index(b))
                    for a, b in pose_meta["configuration"].get("skeleton", [])
                ]
            except Exception:
                pass
            for a, b in edges:
                pa, pb = pose["points"][a], pose["points"][b]
                if pa["visible"] and pb["visible"]:
                    cv2.line(
                        overlay,
                        (int(pa["x"] * size), int(pa["y"] * size)),
                        (int(pb["x"] * size), int(pb["y"] * size)),
                        (0, 180, 0), 1,
                    )
            for node, p in zip(pose["nodes"], pose["points"]):
                xy = (int(p["x"] * size), int(p["y"] * size))
                if p["visible"]:
                    cv2.circle(overlay, xy, 3, (255, 0, 0), -1)
                else:
                    cv2.circle(overlay, xy, 3, (160, 160, 160), 1)
                cv2.putText(overlay, node, (xy[0] + 3, xy[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 0, 0) if p["visible"] else (160, 160, 160), 1, cv2.LINE_AA)
            panels = [("raw well crop", raw_crop, "image"), ("model input", images[0], "image"), ("predicted pose", overlay, "image")]
            summary["pose_nodes"] = pose["nodes"]
            _, fg = crop_rgb(raw, well_points, size, model.meta["preprocessing"])
            occupancy = forest_probabilities(model.forest["occupancy"], [fg])[0]
            states = forest_probabilities(model.forest["state"], [pose_features(pose, None)])[0]
            probs = states * occupancy[0] if occupancy.ndim == 1 else states * occupancy[:, 0]
            probs = np.asarray(probs).copy()
            probs[2] = occupancy[-1] if occupancy.ndim == 1 else occupancy[2]
            summary["probabilities"] = dict(zip(CLASSES, map(float, probs)))
            panels.append(("class probabilities", prob_lines(probs), "text"))
            if data is not None:
                ids = sorted(data.annotations)[:max_samples]
                crops = [data.sample(k, size) for k in ids]
                pose_list = model.pose.predict([pose_input(c[0]) for c in crops], ids)
                matrix = np.stack([pose_features(p, c[1]) for p, c in zip(pose_list, crops)])
                names = pose_feature_names(pose["nodes"])
                ranked, base_score = permutation_importance(model.forest["state"], matrix, None, top_k)
                ranked = [(names[j], v) for j, v in ranked]
                summary["top_features"] = ranked
                summary["importance_base_score"] = base_score
                panels.append((
                    "top state-forest features",
                    [(f"{name}: {v:.4f}", i == 0) for i, (name, v) in enumerate(ranked)],
                    "text",
                ))
        elif kind == "dinov2-rf":
            feats = model.features.extract(images)
            state = forest_probabilities(model.forest["state"], feats)[0]
            summary["state_probabilities"] = dict(zip(CLASSES, map(float, state)))
            panels = [("raw well crop", raw_crop, "image"), ("model input", images[0], "image")]
            cls1, patches1 = model.features.extract_tokens(images)
            target = CLASSES.index(target_class) if target_class else int(np.argmax(state))
            grid = patch_saliency(model.forest["state"], cls1[0], patches1[0], target)
            summary["cam_target_class"] = CLASSES[target]
            summary["patch_grid"] = grid.tolist()
            summary["saliency_mass_on_fly"] = saliency_mass_on_fly(grid, images[0])
            panels.append((f"patch saliency ({CLASSES[target]}) (unmasked)", patch_saliency_overlay(images[0], grid, mask_to_fly=False), "image"))
            panels.append((f"patch saliency ({CLASSES[target]}) (masked to fly)", patch_saliency_overlay(images[0], grid, mask_to_fly=True), "image"))
            panels.append(("class probabilities", prob_lines(state), "text"))
            if data is not None:
                ids = sorted(data.annotations)[:max_samples]
                crops = [data.sample(k, size)[0] for k in ids]
                cls, patches = model.features.extract_tokens(crops)
                grid_ds, ranked, base_score = patch_importance(model.forest["state"], cls, patches, None, top_k)
                summary["dataset_patch_grid"] = grid_ds.tolist()
                summary["top_patches"] = [(int(i), v) for i, v in ranked]
                summary["importance_base_score"] = base_score
                panels.append((
                    "top patches (dataset-level)",
                    [(f"patch {i} (r{i // grid_ds.shape[0]} c{i % grid_ds.shape[0]}): {v:.5f}", j == 0) for j, (i, v) in enumerate(ranked)],
                    "text",
                ))
        else:
            raise ValueError(f"No visualization available for architecture {kind!r}.")

        title = f"{kind} — what the model looks at" + (f" · {note}" if note else "")
        save_report(output, panels, title, summary)
        return summary
    finally:
        model.close()


def well_frames(data):
    """{well_uid: [annotated frames sorted by frame_index]}."""
    by_well = {}
    for aid, (_, a) in data.annotations.items():
        by_well.setdefault(a["well_uid"], []).append({
            "aid": aid,
            "frame": a["frame_index"],
            "label": a.get("label"),
            "image_path": a["image_path"],
            "points": a["boundary_normalized"],
        })
    for frames in by_well.values():
        frames.sort(key=lambda e: e["frame"])
    return by_well


def find_transition(frames, key):
    """(last coma before first awake, first awake) according to `key(frame)`.

    Returns (None, None) when `key` never says awake; (None, awake) when there
    is no coma frame before the first awake one.
    """
    first_awake = next((e for e in frames if key(e) == "awake"), None)
    if first_awake is None:
        return None, None
    before = [e for e in frames if e["frame"] < first_awake["frame"] and key(e) == "coma"]
    return (before[-1] if before else None), first_awake


def predict_wells(model, data, frames_by_well):
    """Predict EVERY annotated frame of the given wells, in temporal order.

    One session per well, fed contiguously, so temporal models get a real
    history (a fresh session is started if a well's frames are not
    contiguous). Returns {annotation_id: {"prediction", "probabilities"}}.
    """
    from flyscope.models.runtime import CLASSES

    predictions = {}
    for well_uid, frames in frames_by_well.items():
        last_frame = None
        for e in frames:  # already sorted by frame_index
            session = (
                f"auto-{well_uid}"
                if last_frame is None or e["frame"] == last_frame + 1
                else f"auto-{well_uid}-f{e['frame']}"
            )
            last_frame = e["frame"]
            content = (data.dataset.root / e["image_path"]).read_bytes()
            record = model.predict(
                content,
                [{"id": well_uid, "points": e["points"]}],
                session=session,
                frame=e["frame"],
            )[0]
            probs = record.get("state_probabilities") or {}
            predictions[e["aid"]] = {
                "prediction": record.get("raw_prediction")
                or CLASSES[int(np.argmax(list(probs.values())))],
                "probabilities": probs,
            }
    return predictions


def explain_auto_suite(model_dirs, dataset, output_prefix, candidates=5, top_k=12, well_uid=None):
    """Explain several models on ONE shared well.

    Per model: gt-coma (true ccrt-1), gt-awake (true ccrt), and, only if that
    model predicts awakening on the shared well, pred-coma (predicted ccrt-1)
    and pred-awake (predicted ccrt). Writes
    {prefix}-{model}-{role}.png plus {prefix}.json.

    The shared well is chosen WITHOUT rewarding agreement between prediction
    and ground truth: among wells with a true transition, prefer the one where
    the most models predict an awakening, then the one with the most frames.
    """
    from flyscope.models.runtime import SuiteModel

    model_dirs = [Path(d) for d in model_dirs]
    names = [d.name for d in model_dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"Model directories must have distinct names, got {names}.")

    data = ExplainData(dataset, None, None)  # only annotations are used here
    frames_by_well = well_frames(data)

    # candidate wells: those with a TRUE transition (labels only, no model needed)
    gt_ok = {
        w: fr for w, fr in frames_by_well.items()
        if all(x is not None for x in find_transition(fr, lambda e: e["label"]))
    }
    if well_uid is not None:
        if well_uid not in gt_ok:
            raise ValueError(f"Well {well_uid!r} has no ground-truth coma->awake transition.")
        candidate_wells = [well_uid]
    else:
        if not gt_ok:
            raise ValueError("No well has both a coma and a later awake ground-truth label.")
        candidate_wells = sorted(gt_ok, key=lambda w: -len(gt_ok[w]))[:candidates]
    cand_frames = {w: frames_by_well[w] for w in candidate_wells}

    # phase 1: every model predicts every annotated frame of every candidate well
    preds = {}
    for d, name in zip(model_dirs, names):
        model = SuiteModel(d / "model.json", device="cpu")
        try:
            preds[name] = predict_wells(model, data, cand_frames)
        finally:
            model.close()

    def pred_key(name):
        return lambda e: preds[name][e["aid"]]["prediction"]

    def well_score(w):
        found = [find_transition(cand_frames[w], pred_key(n)) for n in names]
        return (
            sum(awake is not None for _, awake in found),
            sum(before is not None and awake is not None for before, awake in found),
            len(cand_frames[w]),
        )

    chosen = max(candidate_wells, key=well_score)
    frames = cand_frames[chosen]
    gt_ccrt1, gt_ccrt = find_transition(frames, lambda e: e["label"])

    # phase 2: one set of reports per model, all on the same well
    all_reports = []
    for d, name in zip(model_dirs, names):
        pr_ccrt1, pr_ccrt = find_transition(frames, pred_key(name))
        roles = [("gt-coma (ccrt-1)", gt_ccrt1), ("gt-awake (ccrt)", gt_ccrt)]
        if pr_ccrt is not None:  # no predicted awakening -> no pred-* reports
            if pr_ccrt1 is not None:
                roles.append(("pred-coma (ccrt-1)", pr_ccrt1))
            roles.append(("pred-awake (ccrt)", pr_ccrt))
        for role, e in roles:
            pred = preds[name][e["aid"]]
            out = f"{output_prefix}-{name}-{role.split()[0]}.png"
            summary = explain(
                d, dataset=dataset, annotation=e["aid"], output=out, top_k=top_k,
                note=f"{name} · {role} · well {chosen} · {e['aid']} · GT={e['label']} → predicted={pred['prediction']}",
            )
            summary.update({
                "model": name,
                "role": role,
                "well_uid": chosen,
                "annotation_id": e["aid"],
                "frame_index": e["frame"],
                "ground_truth": e["label"],
                "prediction_used_for_selection": pred["prediction"],
                "same_frame_as_gt": (
                    role.startswith("pred")
                    and e["aid"] == (gt_ccrt1 if "coma" in role else gt_ccrt)["aid"]
                ),
            })
            Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
            all_reports.append(summary)
    Path(f"{output_prefix}.json").write_text(json.dumps(all_reports, indent=2))
    return all_reports


def explain_auto(model_dir, dataset, output_prefix, max_annotations=None, top_k=12):
    """Single-model convenience wrapper around explain_auto_suite."""
    return explain_auto_suite([model_dir], dataset, output_prefix, top_k=top_k)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Visualize what a trained FlyScope model learned: Grad-CAM for CNN models, pose overlay + feature importance for sleap-rf, patch heatmap for dinov2-rf."
    )
    parser.add_argument("--model", required=True, nargs="+", help="Checkpoint directory(ies) containing model.json; several allowed with --auto (they share one well)")
    parser.add_argument("--image", help="Full-grid image (single-image models)")
    parser.add_argument(
        "--well",
        help="Well polygon as JSON points, e.g. '[[0.1,0.1],[0.9,0.1],[0.9,0.9],[0.1,0.9]]'",
    )
    parser.add_argument(
        "--dataset",
        help="Export directory (train or test role). With --annotation it supplies the exact image and well geometry; also enables forest importance over many samples",
    )
    parser.add_argument("--annotation", help="Annotation id like f75-well-3; with --dataset gives exact geometry (required for temporal models)")
    parser.add_argument("--class", choices=["coma", "awake", "empty"], help="Class to explain in the Grad-CAM panel (default: predicted class)")
    parser.add_argument("--max-samples", type=int, default=48)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--output", default="model-explanation.png")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Pick a well automatically from --dataset and emit up to 4 reports per model on one shared well: {output}-{model}-gt-coma.png, -gt-awake.png, -pred-coma.png, -pred-awake.png, plus a JSON summary",
    )
    parser.add_argument("--candidates", type=int, default=5, help="--auto: number of candidate wells (with a true transition) to evaluate")
    parser.add_argument("--well-uid", help="--auto: force this well instead of choosing one")
    args = parser.parse_args(argv)
    if args.auto:
        if not args.dataset:
            raise SystemExit("--auto needs --dataset.")
        reports = explain_auto_suite(
            args.model, args.dataset, args.output,
            candidates=args.candidates, top_k=args.top_k, well_uid=args.well_uid,
        )
        print(json.dumps([{k: v for k, v in r.items() if k not in ("patch_grid",)} for r in reports], indent=2)[:2000])
        return reports
    if len(args.model) != 1:
        raise SystemExit("Several --model values are only supported with --auto.")
    summary = explain(
        args.model[0],
        image=args.image,
        well_points=json.loads(args.well) if args.well else None,
        dataset=args.dataset,
        annotation=args.annotation,
        max_samples=args.max_samples,
        top_k=args.top_k,
        output=args.output,
        target_class=getattr(args, "class"),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "patch_grid"}, indent=2)[:2000])
    return summary


if __name__ == "__main__":
    main()
