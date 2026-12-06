import math
import torch
import torch.nn as nn
import numpy as np

from scar_border import BorderDistance, load_scar_geometry_segments


class WaveAct(nn.Module):
    def __init__(self, omega_0, device):
        super(WaveAct, self).__init__()
        self.A = nn.Parameter(torch.ones(1), requires_grad=True)
        self.phi = nn.Parameter(torch.ones(1), requires_grad=True)
        self.omega_0 = omega_0

    def forward(self, x):
        return self.A * torch.sin(self.phi + x * self.omega_0)


SCAR_MARKER_THRESHOLD = 2.5  # dataset markers: 0 = healthy, 3 = scar


class PINN2D(nn.Module):
    """
    A Physics-Informed Neural Network (PINN) for the 2D Aliev-Panfilov model on an MRI geometry.

    Feature columns passed to every method: [x_mm, y_mm, t_TU, g_il, marker].
    g_il is the scar conductivity of the simulation (one value per simulation). The marker
    (0 = healthy, 3 = scar) selects the local conductivities in the physics losses and is
    only fed to the network when MODEL.use_marker_input is true.
    """

    def __init__(self, config, mins, maxes):
        super(PINN2D, self).__init__()
        print("Initializing PINN")
        self.config = config
        self.device = self._choose_device()

        mcfg = config["MODEL"]

        self.use_marker_input = bool(mcfg.get("use_marker_input", False))
        self.n_in = 5 if self.use_marker_input else 4
        self.n_out = int(mcfg.get("out_features", 2))
        self.n_layers = int(mcfg.get("n_layers", 9))
        self.n_neurons = int(mcfg.get("n_neurons", 256))
        activation = self._get_activation(str(mcfg.get("activation", "tanh")))
        activation_last = self._get_activation(str(mcfg.get("activation_last", "silu")))

        # physics constants
        phys = mcfg.get("physics", {})
        self.a = float(phys.get("a", 0.15))
        self.k = float(phys.get("k", 8.0))
        self.mu1 = float(phys.get("mu1", 0.2))
        self.mu2 = float(phys.get("mu2", 0.3))
        self.eps = float(phys.get("eps", 0.002))
        self.b = float(phys.get("b", 0.15))
        self.vm_rest = float(phys.get("vm_rest", -80.0))  # mV
        self.vm_norm = float(phys.get("vm_norm", 100.0))
        # Converts S/m to mm^2/TU: 12.9 ms/TU / (beta * Cm), beta = 0.14/um, Cm = 1 uF/cm^2.
        # A least-squares fit of the FEM data to the discrete monodomain equation gives 9.21.
        self.kapa = float(phys.get("kappa", 12.9 / 1.4))

        # loss weights
        lw = mcfg.get("loss_weights", {})
        self.w_pde = float(lw.get("w_pde", 0.01))
        self.w_ode = float(lw.get("w_ode", 0.01))
        self.w_bc = float(lw.get("w_bc", 0.01))
        self.w_ic = float(lw.get("w_ic", 1.0))
        self.w_data = float(lw.get("w_data", 1.0))
        # Weight of the W terms in the data loss; 0 = only Vm is observed (W is never measured).
        self.w_data_w = float(lw.get("w_data_w", 1.0))

        # Healthy conductivities (S/m)
        self.h_gil = 2.8
        self.h_git = 0.26
        self.h_gel = 2.2
        self.h_get = 1.3

        # Scar conductivities; scar g_il comes from the input feature.
        self.s_git = 0.002
        self.s_gel = 1.0
        self.s_get = 1.0

        # Min-max scaling of the network inputs to [-1, 1]. A constant feature
        # (e.g. g_il when training on a single simulation) is mapped to 0.
        mins = torch.as_tensor(mins, dtype=torch.float32).flatten()[: self.n_in].cpu().clone()
        maxes = torch.as_tensor(maxes, dtype=torch.float32).flatten()[: self.n_in].cpu().clone()
        # g_il enters as log(g_il) when MODEL.g_input is "log": the response to g_il is
        # steepest at small values (conduction block below about 0.02).
        self.g_log = str(mcfg.get("g_input", "linear")) == "log"
        if self.g_log:
            mins[3], maxes[3] = torch.log(mins[3]), torch.log(maxes[3])
        span = maxes - mins
        scale = torch.where(span > 1e-12, 2.0 / span.clamp_min(1e-12), torch.zeros_like(span))
        self.register_buffer("in_center", 0.5 * (maxes + mins))
        self.register_buffer("in_scale", scale)

        # Optional random Fourier features of the scaled (x, y, t): [cos(pi B z), sin(pi B z)]
        # with B ~ N(0, sigma^2), separate sigma for space and time (Tancik et al. 2020).
        # Lets the network represent the sharp activation front. B is fixed and saved.
        ff = mcfg.get("fourier_features") or {}
        self.n_ff = int(ff.get("n", 0) or 0)
        if self.n_ff > 0:
            B = torch.randn(self.n_ff, 3)
            B[:, :2] *= float(ff.get("sigma_xy", 5.0))
            B[:, 2] *= float(ff.get("sigma_t", 20.0))
            self.register_buffer("ff_B", B)
        # Optional geometry features tanh(d / length) of the distance d to the scar/healthy
        # interface and/or to the holes in the mesh (see scar_border.py). Rebuilt from the
        # case mesh, so a saved model only stores the setting.
        bf = mcfg.get("border_features") or {}
        self.border_length = float(bf.get("length_mm", 0.3))
        self.border_dists = nn.ModuleList()
        self.border_names = []
        if bf:
            from case_data import case_dataset_path
            segments = load_scar_geometry_segments(case_dataset_path(config["DATA"]["case"]))
            for name in ("interface", "holes"):
                if bf.get(name, True):
                    self.border_dists.append(BorderDistance(segments[name]))
                    self.border_names.append(name)
        n_first = self.n_in + 2 * self.n_ff + len(self.border_dists)

        layers = [nn.Linear(n_first, self.n_neurons, dtype=torch.float32)]
        for l in range(self.n_layers):
            act = activation_last if l == self.n_layers - 1 else activation
            layers += [nn.Linear(self.n_neurons, self.n_neurons, dtype=torch.float32), act]
        layers += [nn.Linear(self.n_neurons, self.n_out, dtype=torch.float32)]

        self.model = nn.Sequential(*layers)
        self._initialize_weights()
        self.to(self.device)

        dcfg = config.get("DEVICE", {})
        if dcfg.get("multi_gpu", False) and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            ids = dcfg.get("gpu_list") or list(range(torch.cuda.device_count()))
            self.model = torch.nn.DataParallel(self.model, device_ids=ids)
        print("PINN2D architecture:")
        print(self.model)
        print(f"Network inputs: {['x', 'y', 't', 'log g_il' if self.g_log else 'g_il', 'marker'][:self.n_in]}, "
              f"scale={self.in_scale.tolist()}, kappa={self.kapa:.4f}")
        for name, bd in zip(self.border_names, self.border_dists):
            print(f"Border feature: tanh(d/{self.border_length} mm), d = distance to the {name} "
                  f"({bd.n_segments} segments)")
        if self.n_ff > 0:
            print(f"Fourier features: {self.n_ff} frequencies, sigma_xy={ff.get('sigma_xy', 5.0)}, "
                  f"sigma_t={ff.get('sigma_t', 20.0)}")

    # ------------------------------------------------------------------
    # Network evaluation
    # ------------------------------------------------------------------
    def _net_inputs(self, X):
        """Select the network input columns, scale them to [-1, 1] and add Fourier features."""
        Xin = X[:, : self.n_in]
        if self.g_log:
            Xin = torch.cat([Xin[:, :3], torch.log(Xin[:, 3:4]), Xin[:, 4:]], dim=1)
        z = (Xin - self.in_center) * self.in_scale
        if self.n_ff > 0:
            proj = math.pi * z[:, :3] @ self.ff_B.T
            z = torch.cat([z, torch.cos(proj), torch.sin(proj)], dim=1)
        if len(self.border_dists):
            xy = X[:, :2]  # raw mm; differentiable, so physics derivatives include d(x, y)
            feats = [torch.tanh(bd(xy) / self.border_length)[:, None] for bd in self.border_dists]
            z = torch.cat([z] + feats, dim=1)
        return z

    def forward(self, X):
        return self.model(self._net_inputs(X))

    def predict(self, X):
        """Predicted membrane voltage (in mV)."""
        out = self.forward(X)
        return out[:, 0:1] * self.vm_norm + self.vm_rest

    def freeze_layers(self, up_to: int):
        model_to_freeze = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        for ct, module in enumerate(model_to_freeze):
            if ct < up_to:
                for param in module.parameters():
                    param.requires_grad = False

    @staticmethod
    def _is_scar(markers):
        return markers >= SCAR_MARKER_THRESHOLD

    @staticmethod
    def _split_mse(residual, scar_mask):
        """Mean squared residual over healthy and scar points (0 if a region is absent)."""
        sq = residual.square()
        healthy = ~scar_mask
        zero = sq.sum() * 0.0
        loss_h = sq[healthy].mean() if healthy.any() else zero
        loss_s = sq[scar_mask].mean() if scar_mask.any() else zero
        return loss_h, loss_s

    # ------------------------------------------------------------------
    # Losses
    # ------------------------------------------------------------------
    def data_loss(self, x_data, v_true, w_true):
        """
        MSE for (V, W) against data, split into healthy and scar points.
        v_true is in mV. Returns (v_healthy, w_healthy, v_scar, w_scar).
        """
        preds = self.forward(x_data)
        diff_v = preds[:, 0:1] - (v_true - self.vm_rest) / self.vm_norm
        diff_w = preds[:, 1:2] - w_true
        scar = self._is_scar(x_data[:, 4])
        v_h, v_s = self._split_mse(diff_v[:, 0], scar)
        w_h, w_s = self._split_mse(diff_w[:, 0], scar)
        return v_h, w_h, v_s, w_s

    def data_loss_total(self, terms):
        """Weighted data loss from data_loss() terms (v_h, w_h, v_s, w_s)."""
        v_h, w_h, v_s, w_s = terms
        return self.w_data * (v_h + v_s + self.w_data_w * (w_h + w_s))

    def eval_mae(self, x_data, v_true, w_true):
        """MAE for (V [mV], W)."""
        with torch.no_grad():
            out = self.forward(x_data)
            v_pred = out[:, 0:1] * self.vm_norm + self.vm_rest
            w_pred = out[:, 1:2]
            return torch.mean(torch.abs(v_pred - v_true)), torch.mean(torch.abs(w_pred - w_true))

    def eval_rel_l1(self, x_data, v_true, w_true):
        """Relative L1 of the normalised V and of W."""
        with torch.no_grad():
            out = self.forward(x_data)
            v_scaled = (v_true - self.vm_rest) / self.vm_norm
            rel_l1_v = torch.sum(torch.abs(out[:, 0:1] - v_scaled)) / torch.sum(torch.abs(v_scaled))
            rel_l1_w = torch.sum(torch.abs(out[:, 1:2] - w_true)) / torch.sum(torch.abs(w_true))
        return rel_l1_v, rel_l1_w

    def eval_rel_l1_vm(self, x_data, vm_true, chunk=65536):
        """Relative L1 of the membrane voltage in mV (paper Eq. 16)."""
        with torch.no_grad():
            num = torch.zeros((), device=vm_true.device)
            for s in range(0, x_data.shape[0], chunk):
                num += torch.sum(torch.abs(self.predict(x_data[s:s + chunk]) - vm_true[s:s + chunk]))
            return num / torch.sum(torch.abs(vm_true))

    def _sigma_m_from_fiber_region(self, ef_x, ef_y, g_il_in, region_marker):
        """
        Diffusion tensor D = kappa * Sigma_m at each point, (N, 2, 2).

        Sigma_x = g_l f f^T + g_t n n^T with fibre f = (ex, ey) and n = (-ey, ex),
        for x in {i, e}; Sigma_m = (Sigma_i + Sigma_e)^{-1} Sigma_i Sigma_e.
        Healthy: (g_il, g_it, g_el, g_et) = (2.8, 0.26, 2.2, 1.3)
        Scar:    (g_il_in, 0.002, 1.0, 1.0)
        """
        is_scar = self._is_scar(region_marker)

        def pick(scar_value, healthy_value):
            if not torch.is_tensor(scar_value):
                scar_value = torch.full_like(g_il_in, scar_value)
            return torch.where(is_scar, scar_value, torch.full_like(g_il_in, healthy_value)).unsqueeze(-1)

        g_il_loc = pick(g_il_in, self.h_gil)
        g_it_loc = pick(self.s_git, self.h_git)
        g_el_loc = pick(self.s_gel, self.h_gel)
        g_et_loc = pick(self.s_get, self.h_get)

        f = torch.cat([ef_x, ef_y], dim=1)
        n = torch.cat([-ef_y, ef_x], dim=1)
        ff = f.unsqueeze(2) * f.unsqueeze(1)
        nn_ = n.unsqueeze(2) * n.unsqueeze(1)

        Si = g_il_loc * ff + g_it_loc * nn_
        Se = g_el_loc * ff + g_et_loc * nn_
        Sigma_m = torch.linalg.solve(Si + Se, Si.bmm(Se))
        return self.kapa * Sigma_m

    def _flux(self, x_space, y_space, g_il, markers, v, fibernet):
        """Return (Jx, Jy) with J = D grad V."""
        dV_dx, dV_dy = torch.autograd.grad(
            v, (x_space, y_space), torch.ones_like(v), create_graph=True, retain_graph=True
        )
        fibers = fibernet(torch.cat([x_space, y_space], dim=1))
        D = self._sigma_m_from_fiber_region(fibers[:, 0:1], fibers[:, 1:2], g_il, markers)
        Jx = D[:, 0, 0:1] * dV_dx + D[:, 0, 1:2] * dV_dy
        Jy = D[:, 1, 0:1] * dV_dx + D[:, 1, 1:2] * dV_dy
        return Jx, Jy

    def pde2d_conductivities(self, x_collocation, fibernet, point_weights=None):
        """
        PDE + ODE residual losses of the Aliev-Panfilov model.
        Returns (pde_healthy, ode_healthy, pde_scar, ode_scar).
        """
        pde, ode = self.physics_residuals(x_collocation, fibernet)
        return self.physics_losses(pde, ode, x_collocation[:, 4], point_weights)

    def physics_losses(self, pde, ode, markers, point_weights=None):
        """Mean squared residuals split by region; optional per-point weights (N,)."""
        if point_weights is not None:
            root = point_weights.sqrt()
            pde, ode = pde * root, ode * root
        scar = self._is_scar(markers)
        pde_h, pde_s = self._split_mse(pde, scar)
        ode_h, ode_s = self._split_mse(ode, scar)
        return pde_h, ode_h, pde_s, ode_s

    def physics_residuals(self, x_collocation, fibernet):
        """Pointwise PDE and ODE residuals, each (N,)."""
        x_space = x_collocation[:, 0:1].detach().clone().requires_grad_(True)
        y_space = x_collocation[:, 1:2].detach().clone().requires_grad_(True)
        t_space = x_collocation[:, 2:3].detach().clone().requires_grad_(True)
        rest = x_collocation[:, 3:]
        g_il = x_collocation[:, 3:4]
        markers = x_collocation[:, 4:5]

        y_pred = self.forward(torch.cat([x_space, y_space, t_space, rest], dim=1))
        v = y_pred[:, 0:1]
        w = y_pred[:, 1:2]

        dV_dt = torch.autograd.grad(v, t_space, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
        dW_dt = torch.autograd.grad(w, t_space, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
        Jx, Jy = self._flux(x_space, y_space, g_il, markers, v, fibernet)
        dJx_dx = torch.autograd.grad(Jx, x_space, torch.ones_like(Jx), create_graph=True, retain_graph=True)[0]
        dJy_dy = torch.autograd.grad(Jy, y_space, torch.ones_like(Jy), create_graph=True, retain_graph=True)[0]

        PDE = -dV_dt + (dJx_dx + dJy_dy) - self.k * v * (v - self.a) * (v - 1.0) - w * v
        ODE = dW_dt - (self.eps + (self.mu1 * w) / (self.mu2 + v)) * (-w - self.k * v * (v - self.b - 1.0))
        return PDE[:, 0], ODE[:, 0]

    def bc_loss(self, x_boundary, normals, fibernet):
        """Neumann no-flux boundary condition: (D grad V) . n = 0."""
        xb = x_boundary[:, 0:1].detach().clone().requires_grad_(True)
        yb = x_boundary[:, 1:2].detach().clone().requires_grad_(True)
        rest = x_boundary[:, 2:]
        g_il = x_boundary[:, 3:4]
        markers = x_boundary[:, 4:5]

        v = self.forward(torch.cat([xb, yb, rest], dim=1))[:, 0:1]
        Jx, Jy = self._flux(xb, yb, g_il, markers, v, fibernet)
        flux_n = normals[:, 0:1] * Jx + normals[:, 1:2] * Jy
        return flux_n.pow(2).mean()

    def ic_loss(self, x_ic, v_ic_true, w_ic_true):
        """Initial condition: V and W at the first training frame. v_ic_true in mV."""
        out = self.forward(x_ic)
        v_ic_scaled = (v_ic_true - self.vm_rest) / self.vm_norm
        return torch.mean((out[:, 0:1] - v_ic_scaled) ** 2), torch.mean((out[:, 1:2] - w_ic_true) ** 2)

    # ------------------------------------------------------------------
    def _get_activation(self, act_str):
        if act_str == "tanh":
            return nn.Tanh()
        elif act_str == "silu":
            return nn.SiLU()
        elif act_str == "gelu":
            return nn.GELU()
        return nn.Tanh()

    def _choose_device(self):
        if torch.cuda.is_available():
            print("Using CUDA device")
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            print("Using MPS device")
            return torch.device("mps")
        print("Using CPU device")
        return torch.device("cpu")

    def _initialize_weights(self):
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
