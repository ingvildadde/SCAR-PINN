"""Train a separate PINN for each selected case."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

from utils import load_config, save_config_yaml, set_seed
from pinn import PINN2D
from trainer import PINNTrainer
from scar_data_module import ScarPINNDataModule
from case_data import SUPPORTED_CASES, resolve_cases, case_dataset_path


def case_config(config, case):
    selected = deepcopy(config)
    selected.setdefault("DATA", {})["case"] = case
    return selected


def run_case(config, *, check_loader_only=False):
    case = config["DATA"]["case"]
    set_seed(config)
    dm = ScarPINNDataModule(config, case=case)
    dm.setup_data()
    if check_loader_only:
        # Direct indexing avoids a full-grid permutation for this preview.
        batch = dm.dataset[list(range(min(4, len(dm.dataset))))]
        summary = dict(case=case, dataset=str(dm.case_data.path),
                       vertices=dm.case_data.n_vertices,
                       training_samples=len(dm.dataset),
                       batch_shapes={key: list(value.shape) for key, value in batch.items()},
                       feature_order=["x_mm", "y_mm", "time_ms/t_norm", "g_il", "marker"],
                       ic_frame=dm.ic_frame, ic_points=int(dm.X_ic_all.shape[0]),
                       ic_depolarised=int(dm.ic_active_idx.numel()),
                       optimizer_updates=0)
        print(json.dumps(summary, sort_keys=True))
        return summary

    output_root = Path(config["PROJECT"].get("output_root", "experiments"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = config["PROJECT"].get("tag")
    experiment_dir = output_root / case / (f"run_{tag}_" + stamp if tag else "run_fibernet_" + stamp)
    experiment_dir.mkdir(parents=True, exist_ok=False)
    config["PROJECT"]["path_directory"] = str(experiment_dir)
    save_config_yaml(config, experiment_dir)
    mins, maxes = dm.get_minmax_tensors()
    model = PINN2D(config, mins, maxes)
    model.compile()
    trainer = PINNTrainer(model, dm, config)
    if config["TRAINER"]["train_from_checkpoint"]:
        checkpoint_path = str(config["TRAINER"]["checkpoint"]).format(case=case)
        trainer.train_from_checkpoint(checkpoint_path, config["TRAINER"]["phases"])
    else:
        trainer.train()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_multicase.yaml")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=SUPPORTED_CASES, help="one case")
    selection.add_argument("--cases", nargs="+", choices=SUPPORTED_CASES,
                           help="cases to process sequentially")
    parser.add_argument("--fibernet-checkpoint-template", help="FiberNet path containing {case}")
    parser.add_argument("--check-loader-only", action="store_true",
                        help="load each case and print batch shapes; no model or training")
    parser.add_argument("--tag", help="name used in the run directory")
    parser.add_argument("--seed", type=int, help="override PROJECT.seed")
    parser.add_argument("--data-stride", type=int,
                        help="override DATA.sampling.data_vertex_stride (supervised data on every n-th vertex)")
    parser.add_argument("--output-root", help="override PROJECT.output_root")
    parser.add_argument("--updates", type=int, help="override OPTIM.phase2.updates")
    parser.add_argument("--no-physics", action="store_true",
                        help="data-only baseline: set w_pde, w_ode and w_bc to 0")
    parser.add_argument("--vm-only", action="store_true",
                        help="observe only Vm: drop W from the data loss (W stays in the initial condition)")
    parser.add_argument("--time-curriculum", type=int, metavar="RAMP_UPDATES",
                        help="enable the time curriculum with this ramp length")
    parser.add_argument("--causal", type=float, metavar="EPS",
                        help="enable causal weighting of the physics residuals with this eps")
    parser.add_argument("--stim-collocation", type=int, metavar="N",
                        help="add N physics points per step within 3 mm of the stimulus in the first 60 ms")
    parser.add_argument("--fourier", nargs=3, type=float, metavar=("N", "SIGMA_XY", "SIGMA_T"),
                        help="random Fourier features of (x, y, t)")
    parser.add_argument("--border-features", type=float, metavar="LENGTH_MM",
                        help="add tanh(d/LENGTH_MM) inputs, d = distance to the scar interface and/or the holes")
    parser.add_argument("--border-to", nargs="+", choices=("interface", "holes"),
                        default=("interface", "holes"),
                        help="distances used by --border-features (default: both)")
    parser.add_argument("--border-collocation", nargs=2, type=float, metavar=("FRAC", "BAND_MM"),
                        help="draw FRAC of each collocation batch within BAND_MM of the scar interface")
    parser.add_argument("--split", choices=("paper", "block"),
                        help="train on several g_il: the paper split or the block-extrapolation split")
    parser.add_argument("--g-input", choices=("linear", "log"), help="feed g_il or log(g_il) to the network")
    parser.add_argument("--collocation-g", choices=("train", "all", "range"),
                        help="g_il of the physics points: training values, all simulation values, "
                             "or continuous in --g-range (log-uniform)")
    parser.add_argument("--g-range", nargs=2, type=float, default=(0.005, 0.12), metavar=("LO", "HI"),
                        help="range for --collocation-g range (default 0.005 0.12)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.tag:
        config["PROJECT"]["tag"] = args.tag
    if args.seed is not None:
        config["PROJECT"]["seed"] = args.seed
    if args.data_stride is not None:
        config["DATA"]["sampling"]["data_vertex_stride"] = args.data_stride
    if args.output_root:
        config["PROJECT"]["output_root"] = args.output_root
    if args.updates is not None:
        config["OPTIM"]["phase2"]["updates"] = args.updates
    if args.no_physics:
        for key in ("w_pde", "w_ode", "w_bc"):
            config["MODEL"]["loss_weights"][key] = 0.0
    if args.vm_only:
        config["MODEL"]["loss_weights"]["w_data_w"] = 0.0
    if args.time_curriculum is not None:
        config["OPTIM"]["phase2"]["time_curriculum"] = {"start_frac": 0.1,
                                                        "ramp_updates": args.time_curriculum}
    if args.fourier is not None:
        n, sxy, st = args.fourier
        config["MODEL"]["fourier_features"] = {"n": int(n), "sigma_xy": sxy, "sigma_t": st}
    if args.causal is not None:
        config["OPTIM"]["phase2"]["causal"] = {"eps": args.causal, "n_bins": 24}
    if args.stim_collocation is not None:
        config["DATA"]["sampling"]["stim_collocation"] = {"n": args.stim_collocation,
                                                          "radius_mm": 3.0, "window_ms": 60}
    if args.border_features is not None:
        config["MODEL"]["border_features"] = {"length_mm": args.border_features,
                                              "interface": "interface" in args.border_to,
                                              "holes": "holes" in args.border_to}
    if args.border_collocation is not None:
        frac, band = args.border_collocation
        config["DATA"]["sampling"]["border_collocation"] = {"frac": frac, "band_mm": band}
    if args.split is not None:
        config["DATA"]["sampling"]["split"] = args.split
    if args.g_input is not None:
        config["MODEL"]["g_input"] = args.g_input
    if args.collocation_g is not None:
        config["DATA"]["sampling"]["collocation_g"] = (
            {"range": list(args.g_range), "log": True} if args.collocation_g == "range" else args.collocation_g)
    if args.fibernet_checkpoint_template is not None:
        config.setdefault("DATA", {})["fibernet_checkpoint"] = args.fibernet_checkpoint_template
    cases = resolve_cases(config, case=args.case, cases=args.cases)
    paths = [case_dataset_path(case).resolve() for case in cases]
    if len(set(paths)) != len(paths):
        parser.error("Multiple cases must resolve to different HDF5 files")
    if len(cases) > 1 and config["TRAINER"]["train_from_checkpoint"]:
        if "{case}" not in str(config["TRAINER"]["checkpoint"]):
            parser.error("Multi-case continuation requires {case} in TRAINER.checkpoint")
    return [run_case(case_config(config, case), check_loader_only=args.check_loader_only)
            for case in cases]


if __name__ == "__main__":
    main()
