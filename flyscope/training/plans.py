"""Immutable matched budgets, reserved validation and plan migration."""

import json
import random
from pathlib import Path
from flyscope.data.datasets import load_plan
from .validation import make_validation, validate_split, resolve_wells


def plan_for(
    data,
    seed=2026,
    poor=None,
    rich=None,
    validation_fraction=0,
    validation_wells=None,
    validation_folds=None,
    validation_fold=0,
    validation_unit="well",
):
    samples = data.annotations
    wells = sorted({data.identity(d, a["well_uid"]) for d, a in samples.values()})
    protected = resolve_wells(data, [value for value in (poor, rich) if value])
    validation = make_validation(
        data,
        seed,
        validation_fraction,
        protected,
        validation_wells,
        validation_folds,
        validation_fold,
        validation_unit,
    )
    if validation:
        wells = sorted(set(wells) - set(validation["well_uids"]))
    occupied = [w for w in wells if data.occupied[w]]
    runs = []
    skipped = []

    def run(name, chosen, s):
        runs.append(
            {
                "id": name,
                "seed": s,
                "well_uids": sorted(chosen),
                "annotation_ids": sorted(
                    k
                    for k, (d, a) in samples.items()
                    if data.identity(d, a["well_uid"]) in chosen
                ),
            }
        )

    run("all-annotated-wells", wells, seed)
    for budget, repeats in [("half", 1), (10, 2), (5, 2)]:
        if budget == "half":
            count, name, seed_offset = max(1, len(occupied) // 2), "half", 555557
        else:
            count, name, seed_offset = budget, str(budget), budget * 100003
        if len(occupied) < count:
            skipped.append(
                {
                    "wells": count,
                    "repeats": repeats,
                    "reason": "Insufficient eligible single-individual wells",
                }
            )
            continue
        for n in range(repeats):
            run_seed = (seed + seed_offset + n) % 2**32
            run(
                f"random-{name}-{n+1}",
                random.Random(run_seed).sample(occupied, count),
                run_seed,
            )
    for name, value in [("poor-poses", poor), ("rich-poses", rich)]:
        if not value:
            continue
        annotated = [w for w in wells if w == value or data.well_names[w] == value]
        matching = [w for w in annotated if w in occupied]
        if len(matching) > 1:
            raise ValueError(
                f"The {name} well ID {value!r} matches several training grids; use its "
                f"qualified ID 'manifest-hash-prefix::well-uid' from a saved plan. "
                f"Candidates: {sorted(matching)}."
            )
        if not matching:
            if annotated:
                raise ValueError(
                    f"The {name} well {value!r} resolves to {annotated[0]} but is not a "
                    "single-occupancy individual with eligible annotations; poor/rich "
                    "runs need one occupied, fully eligible well."
                )
            raise ValueError(
                f"The {name} well {value!r} has no eligible annotated frames in the "
                "training grids. Annotate and review it first, or use its qualified "
                "ID 'manifest-hash-prefix::well-uid' from a saved plan."
            )
        run(name, matching, seed)
    return {
        "kind": "flyscope-suite-plan",
        "schema_version": 2 if validation else 1,
        "protocol": "full-half-10x2-5x2-poor-rich-v5",
        "seed": seed,
        "dataset_sha256": [d.sha for d in data.datasets],
        "runs": runs,
        "skipped": skipped,
        "selection_unit": "whole well / single individual for random subsets",
        "test_data_used": False,
        "validation": validation,
    }


def checked_plan(data, path=None, seed=2026, poor=None, rich=None):
    if path is None and len(data.datasets) == 1:
        candidate = data.datasets[0].root / "comparison-plan.json"
        if candidate.is_file():
            path = candidate
    if path:
        plan = json.loads(Path(path).read_text())
        if plan.get("kind") == "flyscope-comparison-plan" and len(data.datasets) == 1:
            original = load_plan(data.datasets[0], path)
            plan = {
                **original,
                "kind": "flyscope-suite-plan",
                "dataset_sha256": [data.datasets[0].sha],
                "runs": [
                    {
                        **r,
                        "well_uids": [
                            data.identity(data.datasets[0], w) for w in r["well_uids"]
                        ],
                        "annotation_ids": [
                            data.identity(data.datasets[0], a)
                            for a in r["annotation_ids"]
                        ],
                    }
                    for r in original["runs"]
                ],
            }
        if set(plan.get("dataset_sha256", [])) != {d.sha for d in data.datasets}:
            raise ValueError("Plan is bound to different training manifests.")
    else:
        plan = plan_for(data, seed, poor, rich)
    names = set()
    validate_split(data, plan)
    for run in plan["runs"]:
        import re

        if not re.fullmatch(r"[A-Za-z0-9_-]+", run["id"]) or run["id"] in names:
            raise ValueError("Invalid or duplicate run names.")
        names.add(run["id"])
        expected = {
            k
            for k, (d, a) in data.annotations.items()
            if data.identity(d, a["well_uid"]) in run["well_uids"]
        }
        if (
            not expected
            or set(run["annotation_ids"]) != expected
            or len(run["annotation_ids"]) != len(expected)
        ):
            raise ValueError(
                "Every model must use exactly the eligible labels of the plan's wells."
            )
    return plan
