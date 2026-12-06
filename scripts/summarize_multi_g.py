"""Summarise the multi-g_il experiment (scripts/ex3/multi_g_array.sh).

Reads ROOT/results/*.csv (one file per run, from evaluate_runs.py --sims all) and prints
  1. per split, model and role (train / interp / extrap): mean and spread over seeds of
     the errors averaged over the simulations with that role;
  2. per split and g_il: the full-field Vm error of each model (mean over seeds),
     plus blocked-vertex counts where FEM or a model shows block.
Writes the merged rows to ROOT/results_merged.csv.

Usage (from the repository root):
    python scripts/summarize_multi_g.py [ROOT] [--checkpoint model_final.pth]
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

METRICS = [("rel_l1_vm", "Vm"), ("rel_l1_vm_scar", "scar"), ("rel_l1_vm_border", "border"),
           ("rel_l1_at", "AT"), ("dice_block", "Dice"), ("rel_l1_w", "W")]
MODEL_ORDER = ["dataonly", "pinn_strict", "pinn_range"]
ROLE_ORDER = ["train", "interp", "extrap"]


def model_name(row):
    if row["physics"] == "0":
        return "dataonly"
    return "pinn_range" if row["collocation_g"].startswith("range") else "pinn_strict"


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def fmt(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return f"{'-':>15s}"
    if values.size == 1:
        return f"{values[0]:15.4f}"
    return f"{values.mean():8.4f}±{values.std():<6.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default="experiments/multi_g")
    parser.add_argument("--checkpoint", default="model_final.pth")
    args = parser.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.root, "results", "*.csv"))):
        with open(path, newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["checkpoint"] == args.checkpoint]
    if not rows:
        raise SystemExit(f"No {args.checkpoint} rows in {args.root}/results/*.csv")
    for r in rows:
        r["model"] = model_name(r)

    merged = os.path.join(args.root, "results_merged.csv")
    with open(merged, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 1. split x model x role: average over the simulations of a role per seed, then over seeds.
    per_seed = defaultdict(lambda: defaultdict(list))  # (split, model, role) -> seed -> rows
    for r in rows:
        per_seed[(r["split"], r["model"], r["role"])][r["seed"]].append(r)
    splits = sorted({r["split"] for r in rows})
    print(f"Checkpoint {args.checkpoint}; mean±std over seeds of the per-seed mean over simulations\n")
    for split in splits:
        print(f"== split {split} ==")
        print(f"{'role':7s} {'model':12s} {'seeds':>5s} " + " ".join(f"{label:>15s}" for _, label in METRICS))
        for role in ROLE_ORDER:
            for model in MODEL_ORDER:
                seeds = per_seed.get((split, model, role))
                if not seeds:
                    continue
                cols = []
                for key, _ in METRICS:
                    vals = [np.nanmean([num(r[key]) for r in rs]) if any(not np.isnan(num(r[key])) for r in rs)
                            else np.nan for rs in seeds.values()]
                    cols.append(fmt(vals))
                print(f"{role:7s} {model:12s} {len(seeds):5d} " + " ".join(cols))
        print()

    # 2. per g_il
    for split in splits:
        print(f"== split {split}: full-field Vm error per g_il (mean over seeds); blocked vertices FEM / model ==")
        models = [m for m in MODEL_ORDER if any(r["model"] == m and r["split"] == split for r in rows)]
        print(f"{'g_il':>6s} {'role':7s} " + " ".join(f"{m:>12s}" for m in models) + "   blocked FEM: "
              + " / ".join(models))
        gs = sorted({num(r["g_il"]) for r in rows if r["split"] == split})
        for g in gs:
            sel = [r for r in rows if r["split"] == split and num(r["g_il"]) == g]
            role = sel[0]["role"]
            errs = [np.mean([num(r["rel_l1_vm"]) for r in sel if r["model"] == m] or [np.nan]) for m in models]
            blk_fem = int(num(sel[0]["blocked_fem"]))
            blk = [np.mean([num(r["blocked_pinn"]) for r in sel if r["model"] == m] or [np.nan]) for m in models]
            show_blk = blk_fem > 0 or any(b > 0 for b in blk if not np.isnan(b))
            print(f"{g:6.3f} {role:7s} " + " ".join(f"{e:12.4f}" for e in errs)
                  + (f"   {blk_fem}: " + " / ".join(f"{b:.0f}" for b in blk) if show_blk else ""))
        print()
    print(f"Merged rows: {merged}")


if __name__ == "__main__":
    main()
