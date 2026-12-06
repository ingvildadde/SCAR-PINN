"""Full-field evaluation of trained runs, at their training g_il or at every g_il.

Every metric uses all mesh vertices and all recorded frames, so it measures
accuracy away from the supervised vertices. Frames before the initial-condition
frame precede the stimulus and are filled with the resting potential.

Usage (from the repository root):
    python scripts/evaluate_runs.py RUN_DIR [RUN_DIR ...] [--csv results.csv] [--sims all]

Appends one row per (run, checkpoint, simulation) to the CSV. With --sims all, every
simulation of the case is evaluated and labelled train, interp or extrap.
"""
import argparse
import contextlib
import csv
import io
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from case_data import case_dataset_path, load_fields  # noqa: E402
from pinn import PINN2D  # noqa: E402
from scar_border import BorderDistance, load_scar_geometry_segments  # noqa: E402
from scar_data_module import ScarPINNDataModule, sim_roles  # noqa: E402
from utils import load_config  # noqa: E402

ACTIVATION_THRESHOLD_MV = -20.0
FIELDS = ["run", "checkpoint", "tag", "seed", "data_vertex_stride", "n_data_vertices", "physics",
          "scar_collocation_frac", "updates", "rel_l1_vm", "rel_l1_vm_scar", "rel_l1_at",
          "blocked_fem", "blocked_pinn", "dice_block", "w_data_w", "rel_l1_w",
          "border_features", "border_collocation", "rel_l1_vm_border", "rel_l1_vm_holes",
          "split", "n_train_sims", "g_input", "collocation_g", "sim", "g_il", "role"]
BORDER_BAND_MM = 0.5  # vertices this close to the scar/healthy interface
HOLE_BAND_MM = 0.2    # vertices this close to a hole in the mesh


def activation_times(vm, t_ms):
    above = vm > ACTIVATION_THRESHOLD_MV  # (T, V)
    at = t_ms[np.argmax(above, axis=0)].astype(np.float64)
    at[~above.any(axis=0)] = np.nan
    return at


def predict_fields(model, data, sim, ic_frame, t_norm):
    """Predicted Vm (mV) and W on all vertices and frames, each (T, V), and the frame times (ms).

    Frames before ic_frame precede the stimulus: Vm at rest, W = 0.
    """
    t_ms = np.arange(data.n_times) * data.dt_ms
    nV = data.n_vertices
    X = np.column_stack([data.vertices[:, 0], data.vertices[:, 1], np.zeros(nV, np.float32),
                         np.full(nV, data.g_il[sim], np.float32), data.vertex_markers]).astype(np.float32)
    X = torch.from_numpy(X).to(model.device)
    vm = np.full((data.n_times, nV), model.vm_rest, dtype=np.float32)
    w = np.zeros((data.n_times, nV), dtype=np.float32)
    with torch.no_grad():
        for f in range(ic_frame, data.n_times):
            X[:, 2] = float(t_ms[f] / t_norm)
            out = model(X)
            vm[f] = (out[:, 0] * model.vm_norm + model.vm_rest).cpu().numpy()
            w[f] = out[:, 1].cpu().numpy()
    return vm, w, t_ms


def predict_field(model, data, sim, ic_frame, t_norm):
    """Predicted Vm (mV), (T, V), and the frame times (ms)."""
    vm, _, t_ms = predict_fields(model, data, sim, ic_frame, t_norm)
    return vm, t_ms


def geometry_masks(data):
    """Vertices near the scar/healthy interface and near the holes of the mesh."""
    segments = load_scar_geometry_segments(data.path)
    xy = torch.tensor(data.vertices, dtype=torch.float32)
    with torch.no_grad():
        d_border = BorderDistance(segments["interface"])(xy).numpy()
        d_holes = BorderDistance(segments["holes"])(xy).numpy()
    return d_border <= BORDER_BAND_MM, d_holes <= HOLE_BAND_MM


def border_label(bf):
    """e.g. '0.3:interface+holes', or None when the border features are off."""
    if not bf:
        return None
    sets = [k for k in ("interface", "holes") if bf.get(k, True)]
    return f"{bf.get('length_mm', 0.3)}:{'+'.join(sets)}"


def rel_l1(pred, ref, mask):
    return np.abs(pred[:, mask] - ref[:, mask]).sum() / np.abs(ref[:, mask]).sum()


def collocation_g_label(sampling):
    colloc = sampling.get("collocation_g") or sampling.get("collocation_sims", "train")
    if isinstance(colloc, dict):
        lo, hi = colloc["range"]
        return f"range:{lo}-{hi}{':log' if colloc.get('log', True) else ''}"
    return str(colloc)


def evaluate_run(run_dir, sims="train", checkpoints=("model_final.pth", "model_best.pth")):
    """One row per (checkpoint, simulation).

    sims: "train" (the training simulations) or "all" (every simulation of the case,
    each labelled train, interp or extrap).
    """
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    cfg["DEVICE"]["multi_gpu"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        dm = ScarPINNDataModule(cfg, case=cfg["DATA"]["case"])
        dm.setup_data()
    data = dm.case_data
    roles = sim_roles(dm.train_sim_indices, data.g_il)
    sim_list = list(range(data.n_sims)) if sims == "all" else [int(i) for i in dm.train_sim_indices]
    scar = data.vertex_markers >= 2.5
    near_border, near_holes = geometry_masks(data)
    lw = cfg["MODEL"]["loss_weights"]
    sampling = cfg["DATA"]["sampling"]
    stride = int(sampling.get("data_vertex_stride", sampling.get("nx_test_slice", 1)) or 1)
    common = dict(
        run=os.path.basename(os.path.normpath(run_dir)),
        tag=cfg["PROJECT"].get("tag"),
        seed=cfg["PROJECT"].get("seed"),
        data_vertex_stride=stride,
        n_data_vertices=len(range(0, data.n_vertices, stride)),
        physics=int(any(float(lw[k]) > 0 for k in ("w_pde", "w_ode", "w_bc"))),
        scar_collocation_frac=sampling.get("scar_collocation_frac"),
        updates=cfg["OPTIM"]["phase2"].get("updates"),
        border_features=border_label(cfg["MODEL"].get("border_features")),
        border_collocation=(sampling.get("border_collocation") or {}).get("frac"),
        w_data_w=float(lw.get("w_data_w", 1.0)),
        split=sampling.get("split") or ("single" if len(dm.train_sim_indices) == 1 else "custom"),
        n_train_sims=len(dm.train_sim_indices),
        g_input=cfg["MODEL"].get("g_input", "linear"),
        collocation_g=collocation_g_label(sampling),
    )

    models = {}
    for name in checkpoints:
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            model = PINN2D(cfg, dm.mins, dm.maxes)
        model.load_state_dict(torch.load(path, map_location=model.device, weights_only=True))
        models[name] = model.eval()

    rows = []
    for sim in sim_list:
        vm_fem, w_fem = (field[0] for field in load_fields(case_dataset_path(data.case), np.array([sim])))
        at_fem = None
        for name, model in models.items():
            pred, pred_w, t_ms = predict_fields(model, data, sim, dm.ic_frame, dm.t_norm)
            if at_fem is None:
                at_fem = activation_times(vm_fem, t_ms)
            at_pinn = activation_times(pred, t_ms)
            both = ~np.isnan(at_fem) & ~np.isnan(at_pinn)
            blk_f, blk_p = np.isnan(at_fem), np.isnan(at_pinn)
            n_blk = blk_f.sum() + blk_p.sum()
            rows.append(dict(
                common, checkpoint=name, sim=sim, g_il=float(data.g_il[sim]), role=roles[sim],
                rel_l1_vm=np.abs(pred - vm_fem).sum() / np.abs(vm_fem).sum(),
                rel_l1_vm_scar=rel_l1(pred, vm_fem, scar),
                rel_l1_vm_border=rel_l1(pred, vm_fem, near_border),
                rel_l1_vm_holes=rel_l1(pred, vm_fem, near_holes),
                rel_l1_at=np.abs(at_pinn[both] - at_fem[both]).sum() / np.abs(at_fem[both]).sum(),
                blocked_fem=int(blk_f.sum()),
                blocked_pinn=int(blk_p.sum()),
                # Undefined (NaN) when neither FEM nor the model has any blocked vertex.
                dice_block=2 * (blk_f & blk_p).sum() / n_blk if n_blk else float("nan"),
                rel_l1_w=np.abs(pred_w - w_fem).sum() / np.abs(w_fem).sum(),
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--csv", help="append results to this CSV file")
    parser.add_argument("--sims", choices=("train", "all"), default="train",
                        help="evaluate the training simulations (default) or every simulation of the case")
    parser.add_argument("--checkpoints", nargs="+", default=["model_final.pth", "model_best.pth"])
    args = parser.parse_args()

    for run in args.runs:
        for row in evaluate_run(run, sims=args.sims, checkpoints=args.checkpoints):
            print(f"{row['run']:55s} {row['checkpoint']:16s} g={row['g_il']:.3f} {row['role']:6s} relL1_Vm={row['rel_l1_vm']:.4f} "
                  f"scar={row['rel_l1_vm_scar']:.4f} border={row['rel_l1_vm_border']:.4f} "
                  f"holes={row['rel_l1_vm_holes']:.4f} AT={row['rel_l1_at']:.4f} "
                  f"blocked={row['blocked_pinn']}/{row['blocked_fem']} dice={row['dice_block']:.3f} "
                  f"W={row['rel_l1_w']:.4f}")
            if args.csv:
                new = not os.path.exists(args.csv)
                fields = FIELDS
                if not new:  # keep the columns of an existing file
                    with open(args.csv, newline="") as fh:
                        fields = next(csv.reader(fh))
                with open(args.csv, "a", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                    if new:
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    main()
