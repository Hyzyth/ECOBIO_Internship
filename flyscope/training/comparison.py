#!/usr/bin/env python3
"""Matched CCRT training and held-out evaluation for all five model families.

Use the app environment installed from requirements.txt. Native
SLEAP pose pretraining runs with the same Python interpreter with tools/sleap_pose.py. No test grid
is used for training, threshold selection, early stopping or normalization.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault(
    "TORCH_HOME",
    str(
        Path(os.environ.get("FLYSCOPE_CACHE_DIR", tempfile.gettempdir()))
        / "flyscope-torch"
    ),
)
from flyscope.data.datasets import Dataset, check_holdouts
from flyscope.models.runtime import torch_setup, digest
from flyscope.training.support import CropCache, Progress
from flyscope.training.trainers import train_model


from .data import TrainingData
from .plans import plan_for, checked_plan
from flyscope.imaging.foreground import MASKED, ISOLATED, NORMALIZED
from .sampling import thin_targets, dense_transition_targets
from flyscope.evaluation import model_paths, finish_evaluation


def fold_validation_summary(meta):
    """Validation-side summary of one trained checkpoint; test data is never read."""
    validation = meta.get("validation") or {}
    policy = (meta.get("recovery_policy") or {}).get("selection") or {}
    summary = {
        "policy_status": policy.get("status"),
        "automatic_recovery_confirmation": (meta.get("recovery_policy") or {}).get(
            "automatic_confirmation"
        ),
        "selected_epochs": validation.get("selected_epochs"),
        "class_support": validation.get("class_support"),
    }
    forest = validation.get("forest_metrics") or {}
    if forest:
        summary["balanced_nll"] = forest.get("balanced_nll")
        summary["balanced_accuracy"] = forest.get("balanced_accuracy")
        summary["coma_recall"] = (forest.get("class_recall") or {}).get("coma")
    else:
        losses = (meta.get("training") or {}).get("validation_loss") or {}
        values = [
            value
            for series in losses.values()
            for value in (series or [])
            if value is not None
        ]
        summary["best_balanced_nll"] = min(values) if values else None
    return summary


def cross_validation_summary(paths, folds):
    """Aggregate per-fold validation metrics for every architecture/run pair."""
    import statistics

    grouped = {}
    for path in paths:
        meta = json.loads(Path(path).read_text())
        key = f"{meta['architecture']} / {meta['selection']['id']}"
        fold = int(Path(path).parent.name.removeprefix("fold-"))
        grouped.setdefault(key, []).append(
            {
                "fold": fold,
                "model": str(path),
                "version": meta.get("version"),
                **fold_validation_summary(meta),
            }
        )
    results = {}
    for key, entries in sorted(grouped.items()):
        entries.sort(key=lambda e: e["fold"])
        nlls = [
            e.get("balanced_nll", e.get("best_balanced_nll"))
            for e in entries
            if e.get("balanced_nll", e.get("best_balanced_nll")) is not None
        ]
        accuracies = [
            e["balanced_accuracy"] for e in entries if e.get("balanced_accuracy")
        ]
        results[key] = {
            "folds": entries,
            "fold_count": len(entries),
            "mean_balanced_nll": (
                statistics.fmean(nlls) if nlls else None
            ),
            "std_balanced_nll": (statistics.pstdev(nlls) if len(nlls) > 1 else 0.0),
            "mean_balanced_accuracy": (
                statistics.fmean(accuracies) if accuracies else None
            ),
            "policy_statuses": [e["policy_status"] for e in entries],
            "note": "Whole-well folds from the training grid(s) only; these are development estimates, not unbiased test performance. Test grids never select folds, checkpoints or policies.",
        }
    return {
        "kind": "flyscope-cross-validation",
        "schema_version": 1,
        "folds": folds,
        "unit": "well",
        "results": results,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    planning = sub.add_parser("plan")
    planning.add_argument("--train", nargs="+", required=True)
    planning.add_argument("--output", required=True)
    planning.add_argument("--seed", type=int)
    planning.add_argument("--poor-well")
    planning.add_argument("--rich-well")
    planning.add_argument(
        "--source-plan",
        help="Existing export plan: inherit its seed and poor/rich individuals, then create a NEW validation-aware plan",
    )
    planning.add_argument("--validation-fraction", type=float, default=0.2)
    planning.add_argument("--validation-wells", nargs="+")
    planning.add_argument("--validation-unit", choices=["well", "grid"], default="well")
    planning.add_argument("--validation-folds", type=int)
    planning.add_argument("--validation-fold", type=int, default=0)
    compare = sub.add_parser("compare")
    compare.add_argument("--train", nargs="+", required=True)
    compare.add_argument("--plan")
    compare.add_argument(
        "--architectures",
        nargs="+",
        choices=[
            "resnet18",
            "resnet50",
            "sleap-rf",
            "poseforge-rf",
            "deepethogram",
            "temporal-cnn",
        ],
        default=[
            "resnet18",
            "resnet50",
            "sleap-rf",
            "deepethogram",
            "temporal-cnn",
        ],
    )
    compare.add_argument("--runs", nargs="+")
    compare.add_argument("--pose-model")
    compare.add_argument(
        "--poseforge-model",
        help="PoseForge model directory containing poseforge.json (production_models from NeLy-EPFL/poseforge); required for poseforge-rf",
    )
    compare.add_argument("--seed", type=int, default=2026)
    compare.add_argument("--poor-well")
    compare.add_argument("--rich-well")
    compare.add_argument(
        "--cross-validation-folds",
        type=int,
        default=1,
        help="Train every architecture/run on each of K whole-well folds (fold i reserved for validation, checkpoint and policy selection); per-fold checkpoints land in fold-i/ subfolders and validation metrics are aggregated in cross-validation.json. Builds fresh per-fold plans, so do not pass --plan.",
    )
    compare.add_argument("--epochs", type=int, default=5)
    compare.add_argument("--flow-epochs", type=int, default=3)
    compare.add_argument("--sequence-epochs", type=int, default=5)
    compare.add_argument("--batch-size", type=int, default=4)
    compare.add_argument(
        "--resnet-batch-size", type=int, help="Override --batch-size for ResNet models"
    )
    compare.add_argument(
        "--pose-batch-size",
        type=int,
        help="Override --batch-size for SLEAP feature extraction",
    )
    compare.add_argument(
        "--temporal-batch-size",
        type=int,
        help="Override --batch-size for temporal models (DeepEthogram, temporal CNN)",
    )
    compare.add_argument(
        "--cache-dir",
        help="Reusable crop cache (default: OUTPUT_PARENT/.flyscope-training-cache)",
    )
    compare.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk crop caching; lower disk use, slower epochs",
    )
    compare.add_argument(
        "--cache-workers", type=int, default=2, help="Concurrent frame preparation jobs"
    )
    compare.add_argument(
        "--prefetch-batches",
        type=int,
        default=2,
        help="CPU batches to prepare ahead; 0 disables prefetch",
    )
    compare.add_argument("--image-size", type=int, default=128)
    compare.add_argument(
        "--foreground",
        choices=["well", "fly", "normalized"],
        default="well",
        help="Fly uses versioned contrast isolation; normalized additionally stretches contrast/luminosity, boosts local contrast so legs pop, and rotates the fly horizontal on white; train NEW checkpoints and inspect previews first",
    )
    compare.add_argument(
        "--thin-static",
        action="store_true",
        help="Thin repetitive fitting targets per well; preserve validation and temporal context",
    )
    compare.add_argument(
        "--dense-transitions",
        type=int,
        default=0,
        metavar="RADIUS",
        help="Keep every frame within +-RADIUS of each well's first Coma->Awake onset and thin the rest chronologically with growing stride (default 0 disables); cannot be combined with --thin-static",
    )
    compare.add_argument(
        "--motion-delta",
        type=int,
        default=8,
        help="Minimum grayscale change (1..255) per pixel",
    )
    compare.add_argument(
        "--motion-pixels",
        type=int,
        default=3,
        help="Changed pixels required at --image-size; includes leg-only movement",
    )
    compare.add_argument(
        "--static-keep-every",
        type=int,
        default=30,
        help="Retain spaced static targets at least every N original frames",
    )
    compare.add_argument(
        "--transition-radius",
        type=int,
        default=5,
        help="Keep a dense ±N-frame window around manual state transitions",
    )
    compare.add_argument("--window", type=int, default=5)
    compare.add_argument(
        "--deepethogram-variant",
        choices=["full", "two-stream", "resnet-temporal", "auto"],
        default="full",
        help="Explicit ablations: two-stream omits TGM; resnet-temporal uses a frozen matched ResNet checkpoint with no motion",
    )
    compare.add_argument(
        "--appearance-model",
        help="Matched ResNet model.json for --deepethogram-variant resnet-temporal (one run at a time)",
    )
    compare.add_argument("--learning-rate", type=float, default=0.0001)
    compare.add_argument(
        "--initialization", choices=["imagenet", "scratch"], default="imagenet"
    )
    compare.add_argument(
        "--backbone",
        choices=["finetune", "frozen"],
        default="finetune",
        help="Controlled low-data ablation: frozen keeps ImageNet feature CNNs fixed; only heads/motion/temporal modules train",
    )
    compare.add_argument("--rf-trees", type=int, default=200)
    compare.add_argument("--false-awake-cost", type=float, default=2)
    compare.add_argument(
        "--policy",
        choices=["auto", "manual"],
        default="auto",
        help="Choose recovery settings on reserved validation wells (default), or use explicit manual settings",
    )
    compare.add_argument("--confidence-threshold", type=float, default=0.8)
    compare.add_argument("--awake-frames", type=int, default=3)
    compare.add_argument(
        "--allow-initial-awake",
        action="store_true",
        help="Allow recovery confirmation without a preceding confident Coma observation (left-censored inputs)",
    )
    compare.add_argument(
        "--allow-no-validation",
        action="store_true",
        help="Explicit legacy/software-smoke opt-out; no early stopping or generalization estimate",
    )
    compare.add_argument(
        "--balance", choices=["well-class", "class", "none"], default="well-class"
    )
    compare.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Validation epochs without improvement before stopping; 0 disables early stopping",
    )
    compare.add_argument("--min-delta", type=float, default=0.0001)
    compare.add_argument("--weight-decay", type=float, default=0.0001)
    compare.add_argument("--rf-min-samples-leaf", type=int, default=5)
    compare.add_argument("--rf-max-depth", type=int, default=12)
    score = sub.add_parser("evaluate")
    score.add_argument("--models", nargs="+", required=True)
    for parser in [compare, score]:
        parser.add_argument(
            "--stop-after-awake",
            action="store_true",
            help="Stop inference per confirmed well; report skipped raw outputs separately (default evaluates every raw frame)",
        )
        parser.add_argument("--test", nargs="+", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        parser.add_argument(
            "--log-every",
            type=float,
            default=5,
            help="Seconds between live progress messages; all batch losses are recorded",
        )
    args = p.parse_args(argv)
    for attribute in ("poor_well", "rich_well"):
        value = getattr(args, attribute, None)
        if isinstance(value, str):
            value = value.strip() or None
            setattr(args, attribute, value)

    # Dataset hashes can take minutes on a large grid. Be visible even before
    # validation succeeds and the output directory may safely be created.
    last = {}

    def announce(event, force=False, **values):
        now = time.monotonic()
        key = (event, values.get("dataset"))
        if force or now - last.get(key, -float("inf")) >= getattr(args, "log_every", 5):
            print(json.dumps({"event": event, **values}), flush=True)
            last[key] = now

    announce("starting", force=True, command=args.command, output=args.output)
    if args.command == "plan":
        data = TrainingData(args.train, announce)
        poor, rich, seed = (
            args.poor_well,
            args.rich_well,
            args.seed if args.seed is not None else 2026,
        )
        if args.source_plan:
            source = checked_plan(data, args.source_plan)
            seed = args.seed if args.seed is not None else source["seed"]
            for run in source["runs"]:
                if run["id"] == "poor-poses" and poor is None:
                    poor = run["well_uids"][0]
                if run["id"] == "rich-poses" and rich is None:
                    rich = run["well_uids"][0]
        plan = plan_for(
            data,
            seed,
            poor,
            rich,
            args.validation_fraction,
            args.validation_wells,
            args.validation_folds,
            args.validation_fold,
            args.validation_unit,
        )
        if args.source_plan:
            plan["source_plan_sha256"] = digest(args.source_plan)
        out = Path(args.output)
        if out.exists():
            raise ValueError(
                "Plan output exists; preserve the existing immutable plan."
            )
        out.write_text(json.dumps(plan, indent=2))
        return
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError(
            "Use a new output directory; results and weights are never overwritten."
        )
    if args.log_every <= 0:
        raise ValueError("--log-every must be positive.")
    tests = [Dataset(root, "test", announce) for root in args.test]
    if args.command == "compare":
        if (
            min(
                args.epochs,
                args.flow_epochs,
                args.sequence_epochs,
                args.batch_size,
                args.rf_trees,
                args.awake_frames,
            )
            < 1
            or args.image_size < 32
            or args.image_size % 8
            or args.window < 2
            or not 0.5 <= args.confidence_threshold <= 1
            or args.false_awake_cost < 1
            or args.cache_workers < 1
            or args.prefetch_batches < 0
            or args.patience < 0
            or args.min_delta < 0
            or args.weight_decay < 0
            or args.cross_validation_folds < 1
            or args.rf_min_samples_leaf < 1
            or args.rf_max_depth < 1
            or not 1 <= args.motion_delta <= 255
            or args.motion_pixels < 1
            or args.dense_transitions < 0
            or (args.dense_transitions > 0 and args.thin_static)
            or args.static_keep_every < 1
            or args.transition_radius < 0
            or any(
                value is not None and value < 1
                for value in (
                    args.resnet_batch_size,
                    args.pose_batch_size,
                    args.temporal_batch_size,
                )
            )
        ):
            raise ValueError("Invalid training parameters.")
        if args.backbone == "frozen" and args.initialization != "imagenet":
            raise ValueError(
                "A frozen backbone requires ImageNet initialization; do not freeze random features."
            )
        data = TrainingData(args.train, announce)
        data.preprocessing = (
            NORMALIZED
            if args.foreground == "normalized"
            else ISOLATED
            if args.foreground == "fly"
            else MASKED
        )
        if any(
            kind in args.architectures for kind in ("deepethogram", "temporal-cnn")
        ) and any(
            d.manifest.get("mode") != "sequence" or len(d.manifest["images"]) < 2
            for d in data.datasets
        ):
            raise ValueError(
                "Temporal models require ordered multi-frame training sequences; select resnet18/resnet50/sleap-rf for independent images."
            )
        for train in data.datasets:
            check_holdouts(train, tests)
        fold_plans = None
        if args.cross_validation_folds > 1:
            if args.plan:
                raise ValueError(
                    "--cross-validation-folds builds fresh per-fold plans; do not pass --plan together with it."
                )
            from .validation import validate_split

            fold_plans = []
            for fold in range(args.cross_validation_folds):
                fold_plan = plan_for(
                    data,
                    args.seed,
                    args.poor_well,
                    args.rich_well,
                    validation_folds=args.cross_validation_folds,
                    validation_fold=fold,
                )
                validate_split(data, fold_plan)
                fold_plans.append(fold_plan)
            plan = fold_plans[0]
        else:
            plan = checked_plan(data, args.plan, args.seed, args.poor_well, args.rich_well)
        selected = [
            r for r in plan["runs"] if args.runs is None or r["id"] in args.runs
        ]
        if args.runs and set(args.runs) - {r["id"] for r in selected}:
            raise ValueError("Requested run is not in the shared plan.")
        if not selected:
            raise ValueError("No shared runs selected.")
        if args.deepethogram_variant == "resnet-temporal" and (
            not args.appearance_model or len(selected) != 1
        ):
            raise ValueError(
                "resnet-temporal requires --appearance-model and exactly one --runs selection matching that ResNet."
            )
        args.validation = plan.get("validation")
        if args.deepethogram_variant == "auto" and not args.validation:
            raise ValueError(
                "Automatic stage selection requires independent validation wells."
            )
        if not args.validation and not args.allow_no_validation:
            raise ValueError(
                "This plan has no independent validation wells. Create a NEW plan with `model_suite.py plan --source-plan ORIGINAL_PLAN --validation-fraction 0.2 ...`, or use --cross-validation-folds K. Use --allow-no-validation only for an explicitly unvalidated legacy run or software smoke test."
            )
        if "sleap-rf" in args.architectures and not args.pose_model:
            raise ValueError(
                "Train the external SLEAP pose model first, then provide --pose-model."
            )
        if "poseforge-rf" in args.architectures and not args.poseforge_model:
            raise ValueError(
                "Provide --poseforge-model: a directory with poseforge.json pointing at the NeLy-EPFL/poseforge production keypoints3d model (see its Wiki)."
            )
    else:
        paths = model_paths(args.models)
        data, selected, plan = None, None, None
    out.mkdir(parents=True)
    progress = Progress(out, args.log_every)
    args.progress = progress
    try:
        progress.emit(
            "validated",
            force=True,
            command=args.command,
            output=str(out),
            arguments={
                k: v
                for k, v in vars(args).items()
                if k not in ("progress", "validation")
            },
        )
        if args.command == "compare":
            # Fail before a costly cache build if requested CUDA is unavailable.
            device = torch_setup(args.seed, args.device)
            progress.emit("device_ready", force=True, device=str(device))
            context_frames = (
                2 * (args.window - 1)
                if any(
                    kind in args.architectures
                    for kind in ("deepethogram", "temporal-cnn")
                )
                else 0
            )

            def train_selection(runs, fold_label=""):
                args.training_sampling = {}
                if args.thin_static or args.dense_transitions > 0:
                    sampler = (
                        (lambda run: dense_transition_targets(data, run, args.dense_transitions))
                        if args.dense_transitions > 0
                        else lambda run: thin_targets(
                            data,
                            run,
                            args.image_size,
                            args.motion_delta,
                            args.motion_pixels,
                            args.static_keep_every,
                            args.transition_radius,
                        )
                    )
                    sampled = [sampler(run) for run in runs]
                    args.training_sampling = {
                        run["id"]: report for run, report in sampled
                    }
                    runs = [run for run, _ in sampled]
                    name = (
                        f"training-sampling-{fold_label}.json"
                        if fold_label
                        else "training-sampling.json"
                    )
                    (out / name).write_text(
                        json.dumps(args.training_sampling, indent=2)
                    )
                    progress.emit(
                        "targets_thinned",
                        force=True,
                        fold=fold_label or None,
                        runs={
                            k: {
                                f: v[f]
                                for f in ("original_targets", "retained_targets")
                            }
                            for k, v in args.training_sampling.items()
                        },
                    )
                trained = []
                for kind in args.architectures:
                    for run in runs:
                        destination = out / kind / run["id"]
                        if fold_label:
                            destination = destination / fold_label
                        trained.append(
                            train_model(kind, data, run, destination, args)
                        )
                return trained

            if fold_plans is None:
                (out / "comparison-plan.json").write_text(json.dumps(plan, indent=2))
                progress.emit(
                    "validation_split" if args.validation else "warning_no_validation",
                    force=True,
                    validation={
                        k: v
                        for k, v in (args.validation or {}).items()
                        if k != "annotation_ids"
                    },
                )
                progress.emit(
                    "suite_start",
                    force=True,
                    selections=len(selected),
                    architectures=args.architectures,
                    training_runs=len(selected) * len(args.architectures),
                )
                if not args.no_cache:
                    data.cache = CropCache.prepare(
                        data,
                        selected
                        + (
                            [{"annotation_ids": args.validation["annotation_ids"]}]
                            if args.validation
                            else []
                        ),
                        args.image_size,
                        context_frames,
                        args.cache_dir or out.parent / ".flyscope-training-cache",
                        progress,
                        args.cache_workers,
                    )
                    data.rgb.cache_clear()
                paths = train_selection(selected)
            else:
                progress.emit(
                    "cross_validation_start",
                    force=True,
                    folds=len(fold_plans),
                    unit="well",
                    selections=len(selected),
                    architectures=args.architectures,
                    training_runs=len(selected)
                    * len(args.architectures)
                    * len(fold_plans),
                )
                if not args.no_cache:
                    cache_runs = []
                    for fold_plan in fold_plans:
                        cache_runs.extend(fold_plan["runs"])
                        cache_runs.append(
                            {
                                "annotation_ids": fold_plan["validation"][
                                    "annotation_ids"
                                ]
                            }
                        )
                    data.cache = CropCache.prepare(
                        data,
                        cache_runs,
                        args.image_size,
                        context_frames,
                        args.cache_dir or out.parent / ".flyscope-training-cache",
                        progress,
                        args.cache_workers,
                    )
                    data.rgb.cache_clear()
                paths = []
                for fold, fold_plan in enumerate(fold_plans):
                    fold_label = f"fold-{fold}"
                    (out / f"comparison-plan-{fold_label}.json").write_text(
                        json.dumps(fold_plan, indent=2)
                    )
                    args.validation = fold_plan["validation"]
                    progress.emit(
                        "validation_split",
                        force=True,
                        fold=fold,
                        validation={
                            k: v
                            for k, v in fold_plan["validation"].items()
                            if k != "annotation_ids"
                        },
                    )
                    fold_selected = [
                        r
                        for r in fold_plan["runs"]
                        if args.runs is None or r["id"] in args.runs
                    ]
                    paths.extend(train_selection(fold_selected, fold_label))
                summary = cross_validation_summary(paths, len(fold_plans))
                (out / "cross-validation.json").write_text(
                    json.dumps(summary, indent=2)
                )
                progress.emit(
                    "cross_validation_complete",
                    force=True,
                    folds=len(fold_plans),
                    models=len(paths),
                )
        finish_evaluation(
            paths, tests, out, args.device, progress, args.stop_after_awake
        )
        progress.emit("complete", force=True, output=str(out), models=len(paths))
    except BaseException as error:
        progress.emit(
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            force=True,
            error=str(error),
            error_type=type(error).__name__,
        )
        raise
    finally:
        if data is not None:
            data.rgb.cache_clear()
            if data.cache is not None:
                data.cache.close()
        progress.close()


if __name__ == "__main__":
    main()
