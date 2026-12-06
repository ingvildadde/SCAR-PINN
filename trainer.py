from __future__ import annotations

import itertools
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from case_data import fibernet_training_arrays, fibernet_checkpoint_path
from fibernet import FiberNet
from soap import SOAP

# Column layouts of the saved loss arrays (column 0 is the iteration).
DATA_COLUMNS = ["mse_v_healthy", "mse_w_healthy", "mse_v_scar", "mse_w_scar",
                "rel_l1_v", "rel_l1_w", "mae_v_mV", "mae_w"]
PHYS_COLUMNS = ["pde_healthy", "ode_healthy", "pde_scar", "ode_scar", "bc", "ic_v", "ic_w"]
FULL_COLUMNS = ["rel_l1_vm_full_field", "rel_l1_v_validation"]


def _make_step_scheduler(optimizer, sched_cfg):
    if not sched_cfg:
        return None
    name = sched_cfg.get("name")
    if name == "StepLR":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=int(sched_cfg["step_size"]), gamma=float(sched_cfg["gamma"]))
    if name == "ExponentialLR":
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(sched_cfg["gamma"]))
    return None


class PINNTrainer:
    """
    Two-phase training of a PINN using the YAML config.

    phase1: data loss only.
    phase2: data + initial condition + physics (PDE, ODE, no-flux BC). Setting the physics
            weights to 0 gives a purely data-driven baseline with the same budget.
    """

    def __init__(self, model, dm, config: dict):
        self.model = model
        self.config = config
        self.dm = dm
        self.dataset = None
        self.device = None

        o1 = config["OPTIM"]["phase1"]
        self.optimizer_phase1 = optim.Adam(
            self.model.parameters(), lr=float(o1["lr"]), weight_decay=float(o1["weight_decay"]))
        self.scheduler_data = _make_step_scheduler(self.optimizer_phase1, o1.get("scheduler"))
        self.min_lr_phase1 = float(o1.get("min_lr", 6e-5))

        o2 = config["OPTIM"]["phase2"]
        if o2["optimizer"] == "soap":
            self.optimizer_phase2 = SOAP(params=self.model.parameters(),
                                         lr=float(o2.get("lr", 3e-3)),
                                         betas=(.95, .95),
                                         weight_decay=float(o2.get("weight_decay", 0.01)),
                                         precondition_frequency=10)
        elif o2["optimizer"] == "adam":
            self.optimizer_phase2 = optim.Adam(
                self.model.parameters(), lr=float(o2["lr"]), weight_decay=float(o2["weight_decay"]))
        else:
            raise ValueError(f"Unsupported optimizer for phase 2: {o2['optimizer']}")
        self.scheduler_phase2 = _make_step_scheduler(self.optimizer_phase2, o2.get("scheduler"))
        self.clip_grad_norm = float(o2.get("clip_grad_norm", 0.0))
        self.time_curriculum = o2.get("time_curriculum")
        causal = o2.get("causal") or {}
        self.causal_eps = float(causal.get("eps", 0.0) or 0.0)
        self.causal_bins = int(causal.get("n_bins", 24))
        self.losses_causal = []

        log_cfg = config.get("LOGGING", {})
        self.log_every = int(log_cfg.get("log_every", 10))
        self.eval_every = int(log_cfg.get("eval_every", 500))

        # bookkeeping
        self.iteration = 0
        self.losses = []
        self.losses_test = []
        self.losses_phys = []
        self.losses_full = []
        self.best_val = float("inf")

        self.out_dir = str(config["PROJECT"]["path_directory"])
        print(f"Outputs (models, losses) will be saved to: {self.out_dir}")
        os.makedirs(self.out_dir, exist_ok=True)

    def build_fibernet(self):
        X, y, mins, maxs = fibernet_training_arrays(self.dm.case_data)
        fibernet = FiberNet(
            input_dim=2,  # x, y
            output_dim=2,  # e_fib_x, e_fib_y
            hidden_layers=3,
            hidden_units=512,
            mins=mins,
            maxs=maxs
        ).to(self.device)
        checkpoint = fibernet_checkpoint_path(self.config, self.dm.case_data.case)
        state_dict = torch.load(checkpoint, map_location=self.device, weights_only=True)
        # Check the checkpoint's coordinate scaling against this case.
        for key in ("layer_norm.weight", "layer_norm.bias"):
            if key not in state_dict or not torch.equal(
                    state_dict[key].detach().cpu(), fibernet.state_dict()[key].detach().cpu()):
                raise ValueError(f"FiberNet checkpoint scaling does not match {self.dm.case_data.case}: {checkpoint}")
        fibernet.load_state_dict(state_dict)
        fibernet.eval()
        for p in fibernet.parameters():
            p.requires_grad = False
        print(f"Loaded {self.dm.case_data.case} FiberNet from {checkpoint}")
        return fibernet

    # -------------------------------------------------------------------------
    # Data acquisition
    # -------------------------------------------------------------------------
    def setup_data(self) -> None:
        self.device = self.dm.device
        self.dataloader = self.dm.dataloader
        self.dataset = self.dm.dataset
        self.collocation_dataloader = self.dm.collocation_dataloader
        self.boundary_dataloader = self.dm.boundary_dataloader

        self.X_test = self.dm.X_test
        self.V_test = self.dm.V_test
        self.W_test = self.dm.W_test
        self.X_eval_full = self.dm.X_eval_full
        self.V_eval_full = self.dm.V_eval_full
        self.t0 = float(self.dm.t_values[0])
        self.t_end = float(self.dm.t_values[-1])

        self.model.to(self.device)
        self.fibernet = self.build_fibernet()

    # -------------------------------------------------------------------------
    # Logging helpers
    # -------------------------------------------------------------------------
    def _plot_loss_array(self, arr, labels, filename, title, logy=True):
        if arr is None or len(arr) == 0:
            return
        data = np.asarray(arr, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] < 2:
            return
        fig, ax = plt.subplots(figsize=(10, 6))
        for col, label in enumerate(labels, start=1):
            if col >= data.shape[1]:
                break
            y = np.clip(data[:, col], 1e-16, None) if logy else data[:, col]
            (ax.semilogy if logy else ax.plot)(data[:, 0], y, label=label, linewidth=1.2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss / metric")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.out_dir, filename), dpi=150)
        plt.close(fig)

    def save_losses(self):
        np.save(os.path.join(self.out_dir, "losses.npy"), np.asarray(self.losses))
        np.save(os.path.join(self.out_dir, "losses_test.npy"), np.asarray(self.losses_test))
        np.save(os.path.join(self.out_dir, "losses_phys.npy"), np.asarray(self.losses_phys))
        np.save(os.path.join(self.out_dir, "losses_full.npy"), np.asarray(self.losses_full))
        if self.losses_causal:
            np.save(os.path.join(self.out_dir, "losses_causal.npy"), np.asarray(self.losses_causal))

    def save_loss_plots(self):
        self._plot_loss_array(self.losses, DATA_COLUMNS, "losses.png", "Training losses / metrics")
        self._plot_loss_array(self.losses_test, DATA_COLUMNS, "losses_test.png", "Validation losses / metrics")
        self._plot_loss_array(self.losses_phys, PHYS_COLUMNS, "losses_phys.png", "Physics losses")
        self._plot_loss_array(self.losses_full, FULL_COLUMNS, "losses_full.png", "Relative L1 error")

    def _log_data_metrics(self, store, X, V, W):
        with torch.no_grad():
            terms = self.model.data_loss(X, V, W)
            rel_v, rel_w = self.model.eval_rel_l1(X, V, W)
            mae_v, mae_w = self.model.eval_mae(X, V, W)
        store.append([self.iteration] + [float(t) for t in terms] + [
            rel_v.item(), rel_w.item(), mae_v.item(), mae_w.item()])

    def evaluate(self):
        """Full-field relative L1 of Vm (all vertices) and validation relative L1 of V.
        Saves model_best.pth when the validation error (held-out supervised rows) improves."""
        rel_full = self.model.eval_rel_l1_vm(self.X_eval_full, self.V_eval_full).item()
        rel_val = self.model.eval_rel_l1(self.X_test, self.V_test, self.W_test)[0].item()
        self.losses_full.append([self.iteration, rel_full, rel_val])
        if rel_val < self.best_val:
            self.best_val = rel_val
            torch.save(self.model.state_dict(), os.path.join(self.out_dir, "model_best.pth"))
        return rel_full, rel_val

    @staticmethod
    def _phase_length(phase_cfg, steps_per_epoch):
        updates = phase_cfg.get("updates")
        if updates is not None:
            updates = int(updates)
            if updates <= 0:
                raise ValueError("OPTIM.<phase>.updates must be a positive integer")
            return updates
        return int(phase_cfg["epochs"]) * steps_per_epoch

    def _time_fraction(self, step):
        tc = self.time_curriculum
        if not tc:
            return 1.0
        start = float(tc.get("start_frac", 0.1))
        ramp = max(1, int(tc.get("ramp_updates", 10000)))
        return start + (1.0 - start) * min(1.0, step / ramp)

    def _causal_weights(self, t, sq_residual):
        """Causal weights (Wang, Sankaran & Perdikaris 2022) for points at times t.

        The time domain is split into n_bins; bin i gets weight exp(-eps * sum of the mean
        squared residuals of the bins before it), so later times only count once earlier
        times satisfy the physics. Returns per-point weights (N,) and bin weights (n_bins,).
        """
        with torch.no_grad():
            M = self.causal_bins
            b = ((t - self.t0) / (self.t_end - self.t0) * M).floor().clamp(0, M - 1).long()
            sums = torch.zeros(M, device=t.device).index_add_(0, b, sq_residual)
            counts = torch.zeros(M, device=t.device).index_add_(0, b, torch.ones_like(sq_residual))
            bin_loss = sums / counts.clamp(min=1.0)
            w_bins = torch.exp(-self.causal_eps * (torch.cumsum(bin_loss, 0) - bin_loss))
            return w_bins[b], w_bins

    def _restrict_time(self, X, frac):
        """Map t in [t0, t_end] onto [t0, t0 + frac (t_end - t0)] (time curriculum)."""
        if frac >= 1.0:
            return X
        t = self.t0 + (X[:, 2:3] - self.t0) * frac
        return torch.cat([X[:, :2], t, X[:, 3:]], dim=1)

    # -------------------------------------------------------------------------
    # Training phases
    # -------------------------------------------------------------------------
    def data_phase(self):
        cfg = self.config["OPTIM"]["phase1"]
        total = self._phase_length(cfg, len(self.dataloader))
        data_iter = itertools.cycle(self.dataloader)
        pbar = tqdm(range(total), desc="Data phase", mininterval=2.0)
        t_start = time.time()
        for step in pbar:
            batch = next(data_iter)
            X = batch["X"].to(self.device, non_blocking=True)
            V = batch["V"].to(self.device, non_blocking=True)
            W = batch["W"].to(self.device, non_blocking=True)

            self.optimizer_phase1.zero_grad(set_to_none=True)
            terms = self.model.data_loss(X, V, W)
            loss = self.model.data_loss_total(terms)
            loss.backward()
            self.optimizer_phase1.step()
            if self.scheduler_data is not None and self.scheduler_data.get_last_lr()[0] > self.min_lr_phase1:
                self.scheduler_data.step()

            if step % self.log_every == 0:
                self.losses.append([self.iteration] + [t.item() for t in terms] + [np.nan] * 4)
                self._log_data_metrics(self.losses_test, self.X_test, self.V_test, self.W_test)
            if step % self.eval_every == 0 or step == total - 1:
                rel_full, rel_val = self.evaluate()
                pbar.set_postfix({"loss": f"{loss.item():.2e}", "val": f"{rel_val:.3e}",
                                  "full": f"{rel_full:.3e}"})
                self.save_losses()
            self.iteration += 1

        print(f"[Data Phase] {total} updates in {time.time() - t_start:.0f} s; "
              f"full-field rel L1 Vm = {self.losses_full[-1][1]:.4e}")
        torch.save(self.model.state_dict(), os.path.join(self.out_dir, "model_data_final.pth"))
        self.save_losses()

    def adam_phase(self):
        cfg = self.config["OPTIM"]["phase2"]
        steps_per_epoch = max(len(self.dataloader), len(self.collocation_dataloader),
                              len(self.boundary_dataloader))
        total = self._phase_length(cfg, steps_per_epoch)
        m = self.model
        use_physics = (m.w_pde > 0) or (m.w_ode > 0) or (m.w_bc > 0)
        causal = use_physics and self.causal_eps > 0
        print(f"Phase 2: {total} updates, physics {'on' if use_physics else 'off (data-only baseline)'}, "
              f"time curriculum {self.time_curriculum}, "
              f"causal weighting {f'eps={self.causal_eps}, {self.causal_bins} bins' if causal else 'off'}")
        w_bins = None

        data_iter = itertools.cycle(self.dataloader)
        collocation_iter = itertools.cycle(self.collocation_dataloader)
        boundary_iter = itertools.cycle(self.boundary_dataloader)
        zero = torch.zeros((), device=self.device)

        pbar = tqdm(range(total), desc="Phase 2", mininterval=2.0)
        t_start = time.time()
        for step in pbar:
            batch = next(data_iter)
            X = batch["X"].to(self.device, non_blocking=True)
            V = batch["V"].to(self.device, non_blocking=True)
            W = batch["W"].to(self.device, non_blocking=True)
            X_ic, V_ic, W_ic = self.dm.sample_ic()

            self.optimizer_phase2.zero_grad(set_to_none=True)
            data_terms = m.data_loss(X, V, W)
            ic_v, ic_w = m.ic_loss(X_ic, V_ic, W_ic)

            if use_physics:
                frac = self._time_fraction(step)
                Xc = self._restrict_time(next(collocation_iter)["X"].to(self.device, non_blocking=True), frac)
                bbatch = next(boundary_iter)
                Xb = self._restrict_time(bbatch["X"].to(self.device, non_blocking=True), frac)
                normals = bbatch["X_normals"].to(self.device, non_blocking=True)
                X_stim = self.dm.sample_stim_collocation()
                if X_stim is not None:
                    Xc = torch.cat([Xc, X_stim], dim=0)
                Xc, Xb = self.dm.with_physics_g(Xc), self.dm.with_physics_g(Xb)
                pde, ode = m.physics_residuals(Xc, self.fibernet)
                weights = None
                if causal:
                    sq = (m.w_pde * pde.pow(2) + m.w_ode * ode.pow(2)).detach()
                    weights, w_bins = self._causal_weights(Xc[:, 2], sq)
                pde_h, ode_h, pde_s, ode_s = m.physics_losses(pde, ode, Xc[:, 4], weights)
                bc = m.bc_loss(Xb, normals, self.fibernet)
            else:
                pde_h = ode_h = pde_s = ode_s = bc = zero

            total_loss = (m.w_pde * (pde_h + pde_s) +
                          m.w_ode * (ode_h + ode_s) +
                          m.w_bc * bc +
                          m.w_ic * (ic_v + ic_w) +
                          m.data_loss_total(data_terms))
            total_loss.backward()
            if self.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), self.clip_grad_norm)
            self.optimizer_phase2.step()
            if self.scheduler_phase2 is not None:
                self.scheduler_phase2.step()

            if step % self.log_every == 0:
                self.losses.append([self.iteration] + [t.item() for t in data_terms] + [np.nan] * 4)
                self.losses_phys.append([self.iteration] + [t.item() for t in
                                        (pde_h, ode_h, pde_s, ode_s, bc, ic_v, ic_w)])
                if w_bins is not None:
                    self.losses_causal.append([self.iteration] + w_bins.tolist())
                self._log_data_metrics(self.losses_test, self.X_test, self.V_test, self.W_test)
            if step % self.eval_every == 0 or step == total - 1:
                rel_full, rel_val = self.evaluate()
                lr = self.optimizer_phase2.param_groups[0]["lr"]
                pbar.set_postfix({
                    "lr": f"{lr:.1e}",
                    "data": f"{sum(data_terms).item():.2e}",
                    "pde": f"{(pde_h + pde_s).item():.2e}",
                    "ode": f"{(ode_h + ode_s).item():.2e}",
                    "bc": f"{bc.item():.2e}",
                    "ic": f"{(ic_v + ic_w).item():.2e}",
                    "val": f"{rel_val:.3e}",
                    "full": f"{rel_full:.3e}",
                    **({"w_last": f"{w_bins[-1].item():.2f}"} if w_bins is not None else {}),
                })
                self.save_losses()
            self.iteration += 1

        elapsed = time.time() - t_start
        print(f"[Phase 2] {total} updates in {elapsed:.0f} s ({total / max(elapsed, 1e-9):.1f} it/s); "
              f"full-field rel L1 Vm = {self.losses_full[-1][1]:.4e}, best validation = {self.best_val:.4e}")
        torch.save(m.state_dict(), os.path.join(self.out_dir, "model_final.pth"))
        self.save_losses()

    def train(self) -> None:
        self.setup_data()
        phases = self.config["TRAINER"].get("phases", ["phase1", "phase2"])
        if "phase1" in phases:
            print("\n=== [Phase 1: Data Pretraining] ===")
            self.data_phase()
        if "phase2" in phases:
            print("\n=== [Phase 2: Data + Physics Training] ===")
            self.adam_phase()
        self.save_loss_plots()

    def train_from_checkpoint(self, checkpoint_path: str, phases: list) -> None:
        """Load model weights from a checkpoint and continue training."""
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.model.device))
        print(f"Loaded model weights from {checkpoint_path}")
        self.setup_data()
        if "phase1" in phases:
            print("\n=== [Continuing Phase 1: Data Pretraining] ===")
            self.data_phase()
        if "phase2" in phases:
            print("\n=== [Continuing Phase 2: Data + Physics Training] ===")
            self.adam_phase()
        self.save_loss_plots()
