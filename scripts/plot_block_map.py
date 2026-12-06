"""Map where data-only and PINN runs get conduction block wrong.

For each pair of runs (data-only and PINN with the same seed and data), plots
the FEM activation-time map, both predicted maps, and the block errors:
vertices the network leaves non-activated that the FEM activates (extra block)
and the reverse (missed block). Supervised vertices, the scar outline and the
stimulus are overlaid. Also prints where the extra-blocked vertices are
(distance to scar and to the nearest supervised vertex, FEM activation time)
and how far their predicted Vm rises.

Usage (from the repository root):
    python scripts/plot_block_map.py DATA_RUN PINN_RUN [DATA_RUN PINN_RUN ...] --out map.png
"""
import argparse
import contextlib
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from case_data import case_dataset_path, load_fields  # noqa: E402
from evaluate_runs import ACTIVATION_THRESHOLD_MV, activation_times, predict_field  # noqa: E402
from pinn import PINN2D  # noqa: E402
from scar_data_module import ScarPINNDataModule  # noqa: E402
from utils import load_config  # noqa: E402


def load_run(run_dir):
    cfg = load_config(os.path.join(run_dir, "config.yaml"))
    cfg["DEVICE"]["multi_gpu"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        dm = ScarPINNDataModule(cfg, case=cfg["DATA"]["case"])
        dm.setup_data()
        model = PINN2D(cfg, dm.mins, dm.maxes)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model_final.pth"),
                                     map_location=model.device, weights_only=True))
    model.eval()
    data = dm.case_data
    sim = int(dm.train_sim_indices[0])
    pred, t_ms = predict_field(model, data, sim, dm.ic_frame, dm.t_norm)
    sampling = cfg["DATA"]["sampling"]
    stride = int(sampling.get("data_vertex_stride", sampling.get("nx_test_slice", 1)) or 1)
    return dict(cfg=cfg, data=data, sim=sim, pred=pred, t_ms=t_ms,
                sup=np.arange(0, data.n_vertices, stride), tag=cfg["PROJECT"].get("tag"))


def min_distance(points, targets, device):
    p = torch.as_tensor(points, dtype=torch.float32, device=device)
    q = torch.as_tensor(targets, dtype=torch.float32, device=device)
    out = [torch.cdist(p[i:i + 8192], q).min(dim=1).values for i in range(0, len(p), 8192)]
    return torch.cat(out).cpu().numpy()


def describe(name, at_fem, at_net, pred, d_scar, d_sup):
    blk_f, blk_n = np.isnan(at_fem), np.isnan(at_net)
    extra, missed = ~blk_f & blk_n, blk_f & ~blk_n
    peak = pred.max(axis=0)
    act = ~blk_f
    print(f"  {name}: blocked {blk_n.sum()} (FEM {blk_f.sum()}), extra {extra.sum()}, missed {missed.sum()}")
    if extra.any():
        print(f"    extra-blocked: in scar {np.mean(d_scar[extra] == 0):.0%}, "
              f"within 2 mm of scar {np.mean(d_scar[extra] <= 2):.0%} "
              f"(all activated: {np.mean(d_scar[act] <= 2):.0%}); "
              f"median distance to supervised vertex {np.median(d_sup[extra]):.1f} mm "
              f"(all activated: {np.median(d_sup[act]):.1f} mm)")
        print(f"    FEM activation time there: median {np.nanmedian(at_fem[extra]):.0f} ms "
              f"(all activated: {np.nanmedian(at_fem[act]):.0f} ms); "
              f"predicted peak Vm there: median {np.median(peak[extra]):.1f} mV, "
              f"{np.mean(peak[extra] < -70):.0%} below -70 mV")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="pairs: data-only run, PINN run")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.runs) % 2:
        parser.error("give runs in pairs (data-only, PINN)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = [(args.runs[i], args.runs[i + 1]) for i in range(0, len(args.runs), 2)]
    fig, axes = plt.subplots(len(pairs), 5, figsize=(22, 4.4 * len(pairs)), squeeze=False)
    err_cmap = ListedColormap(["#e6e6e6", "#4a4a4a", "#d62728", "#1f77b4"])

    fem_cache = {}
    for row, (run_d, run_p) in enumerate(pairs):
        rd, rp = load_run(run_d), load_run(run_p)
        data, sim, t_ms = rd["data"], rd["sim"], rd["t_ms"]
        if sim not in fem_cache:
            vm_fem = load_fields(case_dataset_path(data.case), np.array([sim]))[0][0]
            scar = data.vertex_markers >= 2.5
            xy = data.vertices
            fem_cache[sim] = dict(
                vm=vm_fem, at=activation_times(vm_fem, t_ms), scar=scar,
                tri=mtri.Triangulation(xy[:, 0], xy[:, 1], data.topology),
                d_scar=np.where(scar, 0.0, min_distance(xy, xy[scar], device)))
        fem = fem_cache[sim]
        xy = data.vertices
        d_sup = min_distance(xy, xy[rd["sup"]], device)
        at_d, at_p = activation_times(rd["pred"], t_ms), activation_times(rp["pred"], t_ms)

        print(f"{rd['tag']}  vs  {rp['tag']}")
        describe("data-only", fem["at"], at_d, rd["pred"], fem["d_scar"], d_sup)
        describe("PINN     ", fem["at"], at_p, rp["pred"], fem["d_scar"], d_sup)

        vmax = np.nanmax(fem["at"])
        panels = [("FEM activation time", fem["at"]), (f"data-only ({rd['tag']})", at_d),
                  (f"PINN ({rp['tag']})", at_p)]
        for col, (title, at) in enumerate(panels):
            ax = axes[row, col]
            ax.tripcolor(fem["tri"], np.zeros(len(xy)), cmap=ListedColormap(["#4a4a4a"]), shading="gouraud")
            masked = mtri.Triangulation(xy[:, 0], xy[:, 1], data.topology,
                                        mask=np.isnan(at)[data.topology].any(axis=1))
            im = ax.tripcolor(masked, np.nan_to_num(at), cmap="viridis", vmin=0, vmax=vmax, shading="gouraud")
            ax.set_title(title, fontsize=10)
            if col == 2:
                fig.colorbar(im, ax=axes[row, :3].tolist(), fraction=0.015, pad=0.01,
                             label="activation time (ms); dark grey = not activated")
        for col, (name, at) in zip((3, 4), (("data-only", at_d), ("PINN", at_p))):
            ax = axes[row, col]
            blk_f, blk_n = np.isnan(fem["at"]), np.isnan(at)
            cat = np.zeros(len(xy))
            cat[blk_f & blk_n] = 1
            cat[~blk_f & blk_n] = 2
            cat[blk_f & ~blk_n] = 3
            ax.tripcolor(fem["tri"], cat, cmap=err_cmap, vmin=-0.5, vmax=3.5, shading="flat")
            ax.set_title(f"{name} block errors\nred = extra ({(~blk_f & blk_n).sum()}), "
                         f"blue = missed ({(blk_f & ~blk_n).sum()})", fontsize=9)
        for ax in axes[row]:
            ax.tricontour(fem["tri"], fem["scar"].astype(float), levels=[0.5], colors="white", linewidths=1.0)
            ax.tricontour(fem["tri"], fem["scar"].astype(float), levels=[0.5], colors="black",
                          linewidths=0.5, linestyles="--")
            ax.plot(xy[rd["sup"], 0], xy[rd["sup"], 1], "o", ms=3, mfc="orange", mec="black", mew=0.4)
            stim = xy[np.argmin(np.nan_to_num(fem["at"], nan=np.inf))]
            ax.plot(*stim, "*", ms=11, mfc="magenta", mec="black", mew=0.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Activation at {ACTIVATION_THRESHOLD_MV:.0f} mV, g_il = {data.g_il[sim]:g}. "
                 "Orange = supervised vertices, star = stimulus, dashed = scar border", fontsize=11)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
