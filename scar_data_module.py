from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Optional, Tuple, Type

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from case_data import CaseData, load_case_data, load_fields, resolve_case, case_dataset_path, resolve_cases

def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def unravel_flat_index(flat_idx: int, n_space: int, n_time: int) -> tuple[int, int, int]:
    block = n_space * n_time
    exp_idx = flat_idx // block
    rem = flat_idx % block
    t_idx = rem // n_space
    x_idx = rem % n_space
    return x_idx, t_idx, exp_idx


def unravel_flat_indices(flat_idx: np.ndarray, n_space: int, n_time: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat_idx = np.asarray(flat_idx, dtype=np.int64)
    block = n_space * n_time
    exp_idx = flat_idx // block
    rem = flat_idx % block
    t_idx = rem // n_space
    x_idx = rem % n_space
    return x_idx, t_idx, exp_idx


class ExcludingFlatIndexMap:
    """Map training indices to grid rows, skipping held-out rows."""
    def __init__(self, total_size: int, excluded_flat_indices: Optional[np.ndarray] = None):
        excluded = np.array([], dtype=np.int64)
        if excluded_flat_indices is not None and len(excluded_flat_indices) > 0:
            excluded = np.sort(np.asarray(excluded_flat_indices, dtype=np.int64))

        self.total_size = int(total_size)
        self.excluded = excluded
        self.adjusted = self.excluded - np.arange(self.excluded.size, dtype=np.int64)
        self.size = self.total_size - self.excluded.size

    def __len__(self) -> int:
        return self.size

    def to_flat(self, idx: int) -> int:
        offset = np.searchsorted(self.adjusted, idx, side="right")
        return idx + int(offset)

    def to_flat_array(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        return idx + np.searchsorted(self.adjusted, idx, side="right")


def build_feature_block(
    flat_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    g_values: np.ndarray,
    vmark: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_idx, t_idx, exp_idx = unravel_flat_indices(flat_idx, n_space=x.shape[0], n_time=t.shape[0])

    X = np.empty((flat_idx.shape[0], 5), dtype=np.float32)
    X[:, 0] = x[x_idx]
    X[:, 1] = y[x_idx]
    X[:, 2] = t[t_idx]
    X[:, 3] = g_values[exp_idx]
    X[:, 4] = vmark[x_idx]
    return X, x_idx, t_idx, exp_idx


def build_dense_batch(
    flat_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    g_values: np.ndarray,
    vmark: np.ndarray,
    vm: np.ndarray,
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, x_idx, t_idx, exp_idx = build_feature_block(flat_idx, x, y, t, g_values, vmark)
    V = vm[exp_idx, t_idx, x_idx].astype(np.float32, copy=False).reshape(-1, 1)
    Wb = W[exp_idx, t_idx, x_idx].astype(np.float32, copy=False).reshape(-1, 1)
    return X, V, Wb


def build_boundary_batch(
    flat_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    g_values: np.ndarray,
    vmark: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X, x_idx, _, _ = build_feature_block(flat_idx, x, y, t, g_values, vmark)
    X_normals = normals[x_idx].astype(np.float32, copy=False)
    return X, X_normals


N_TRAIN_EXPERIMENTS = 12
ACTIVE_THRESHOLD_MV = -60.0  # a vertex is depolarised above this voltage


def training_experiment_indices(n_sims: int) -> np.ndarray:
    """Exclude every fourth sweep value and take the first 12 remaining values."""
    indices = np.arange(n_sims)
    return indices[(indices + 1) % 4 != 0][:N_TRAIN_EXPERIMENTS]
    # indices = indices[4:]
    # return indices[(indices - 3) % 4 != 0]


# Held-out interpolation values of the "block" split (g_il in S/m).
BLOCK_SPLIT_INTERP = (0.035, 0.055, 0.075)
BLOCK_SPLIT_MIN_TRAIN = 0.02  # conduction block only occurs below this g_il (case_1: 0.010, 0.015)


def split_sim_indices(split: str, g_il: np.ndarray) -> np.ndarray:
    """Training simulations of a named train/test split.

    paper: the paper's 12 simulations (every fourth value held out for interpolation,
           the largest values for extrapolation).
    block: every g_il >= 0.02 except 0.035, 0.055, 0.075 (interpolation); the block cases
           g_il < 0.02 are extrapolation, so the data never shows conduction block.
    """
    g_il = np.asarray(g_il, dtype=np.float64)
    if split == "paper":
        return training_experiment_indices(len(g_il))
    if split == "block":
        held = np.isclose(g_il[:, None], np.asarray(BLOCK_SPLIT_INTERP)[None]).any(1)
        return np.nonzero((g_il >= BLOCK_SPLIT_MIN_TRAIN - 1e-9) & ~held)[0]
    raise ValueError(f"Unknown split {split!r}; use 'paper' or 'block'")


def sim_roles(train_idx, g_il) -> list[str]:
    """'train', 'interp' (inside the training g_il range) or 'extrap' for every simulation."""
    g_il = np.asarray(g_il, dtype=np.float64)
    g_train = g_il[np.asarray(train_idx)]
    lo, hi = g_train.min() - 1e-9, g_train.max() + 1e-9
    train = set(int(i) for i in train_idx)
    return ["train" if i in train else ("interp" if lo <= g <= hi else "extrap")
            for i, g in enumerate(g_il)]


def time_axis(n_times: int, dt_ms: float, t_norm: float, slice_t: int = 1) -> np.ndarray:
    """Time in model units (ms / t_norm)."""
    full = np.arange(n_times, dtype=np.float32) * float(dt_ms) / float(t_norm)
    return np.asarray(full[::slice_t], dtype=np.float32)


def feature_minmax(x, y, t, g_train, vmark) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of [x, y, t, g_il, marker]; g_il over the given values (data and physics).

    The PINN maps these bounds to [-1, 1]. Values outside them (extrapolation in g_il
    beyond every data and physics value) fall outside this range.
    """
    mins = np.array(
        [x.min(), y.min(), t.min(), g_train.min(), vmark.min()], dtype=np.float32
    )
    maxes = np.array(
        [x.max(), y.max(), t.max(), g_train.max(), vmark.max()], dtype=np.float32
    )
    return mins, maxes


class RandomBatchSampler(Sampler):
    """Yield random index batches.

    Without replacement, each epoch stores a permutation of all rows.
    With replacement, each batch is sampled independently.
    """

    def __init__(self, n_samples, batch_size, replacement=False, generator=None):
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.replacement = bool(replacement)
        self.generator = generator
        self.num_batches = max(1, -(-self.n_samples // self.batch_size))

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        if self.replacement:
            for _ in range(self.num_batches):
                yield torch.randint(
                    self.n_samples, (self.batch_size,), generator=self.generator
                ).numpy()
        else:
            order = torch.randperm(self.n_samples, generator=self.generator).numpy()
            for start in range(0, self.n_samples, self.batch_size):
                yield order[start:start + self.batch_size]


class RegionBatchSampler(Sampler):
    """Yield random flat-index batches in which a fixed fraction of points lies in the scar.

    With band_points, a fraction band_frac of each batch is drawn from them first
    (points near the scar border) and scar_frac applies to the rest.

    Rows are ordered (experiment, time, point). Points, times and experiments are drawn
    uniformly with replacement within each region.
    """

    def __init__(self, scar_points, healthy_points, n_space, n_time, n_exp,
                 batch_size, scar_frac, num_batches, generator=None,
                 band_points=None, band_frac=0.0):
        self.scar_points = torch.as_tensor(np.asarray(scar_points, dtype=np.int64))
        self.healthy_points = torch.as_tensor(np.asarray(healthy_points, dtype=np.int64))
        self.n_space, self.n_time, self.n_exp = int(n_space), int(n_time), int(n_exp)
        self.batch_size = int(batch_size)
        # Optional extra group: points near the scar border, a fixed fraction of each batch.
        self.band_points = (torch.as_tensor(np.asarray(band_points, dtype=np.int64))
                            if band_points is not None and len(band_points) else None)
        self.n_band = int(round(band_frac * self.batch_size)) if self.band_points is not None else 0
        self.n_scar = int(round(scar_frac * (self.batch_size - self.n_band)))
        self.num_batches = int(num_batches)
        self.generator = generator

    def __len__(self):
        return self.num_batches

    def _draw(self, points, n):
        g = self.generator
        x = points[torch.randint(len(points), (n,), generator=g)]
        t = torch.randint(self.n_time, (n,), generator=g)
        e = torch.randint(self.n_exp, (n,), generator=g)
        return (e * self.n_time + t) * self.n_space + x

    def __iter__(self):
        for _ in range(self.num_batches):
            parts = [self._draw(self.scar_points, self.n_scar),
                     self._draw(self.healthy_points, self.batch_size - self.n_band - self.n_scar)]
            if self.n_band:
                parts.append(self._draw(self.band_points, self.n_band))
            idx = torch.cat(parts)
            yield idx.numpy()


class LazyFeatureDataset(Dataset):
    """Build [x_mm, y_mm, t, g_il, marker] batches from flat grid indices.

    Rows are ordered by experiment, time, then point. Indexing accepts a
    list or array of indices and returns the corresponding batch.
    """

    def __init__(self, *, x, y, t, vmark, g_values, device=None):
        self.device = device
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.float32)
        self.t = np.ascontiguousarray(t, dtype=np.float32)
        self.vmark = np.ascontiguousarray(vmark, dtype=np.float32)
        self.g_values = np.ascontiguousarray(g_values, dtype=np.float32)

        self.n_space = self.x.shape[0]
        self.n_time = self.t.shape[0]
        self.n_exp = self.g_values.shape[0]
        self.total_size = self.n_space * self.n_time * self.n_exp

    def __len__(self):
        return self.total_size

    @staticmethod
    def _as_index_array(index) -> np.ndarray:
        if isinstance(index, slice):
            raise TypeError("slice indexing is not supported; pass a list of indices")
        return np.atleast_1d(np.asarray(index, dtype=np.int64))

    def _to_flat(self, index) -> np.ndarray:
        return self._as_index_array(index)

    def _features(self, index):
        flat = self._to_flat(index)
        X, x_idx, t_idx, exp_idx = build_feature_block(
            flat, self.x, self.y, self.t, self.g_values, self.vmark
        )
        return torch.from_numpy(X), x_idx, t_idx, exp_idx

    def __getitem__(self, index):
        X, _, _, _ = self._features(index)
        return {"X": X}


class CustomDataset(LazyFeatureDataset):
    """Vertex samples with Vm and W targets, excluding held-out rows."""

    def __init__(self, *, vm, W, excluded_flat_indices=None, **kwargs):
        super().__init__(**kwargs)
        self.vm = np.asarray(vm, dtype=np.float32)
        self.W = np.asarray(W, dtype=np.float32)
        self.index_map = ExcludingFlatIndexMap(self.total_size, excluded_flat_indices)

    def __len__(self):
        return len(self.index_map)

    def _to_flat(self, index) -> np.ndarray:
        return self.index_map.to_flat_array(self._as_index_array(index))

    def __getitem__(self, index):
        X, x_idx, t_idx, exp_idx = self._features(index)
        return {
            "X": X,
            "V": torch.from_numpy(
                self.vm[exp_idx, t_idx, x_idx].reshape(-1, 1).astype(np.float32, copy=False)
            ),
            "W": torch.from_numpy(
                self.W[exp_idx, t_idx, x_idx].reshape(-1, 1).astype(np.float32, copy=False)
            ),
        }


class CollocationDataset(LazyFeatureDataset):
    """PDE-residual samples on the triangle centroids."""


class BoundaryDataset(LazyFeatureDataset):
    """No-flux BC samples on the boundary edge centroids, with outward normals."""

    def __init__(self, *, normals, **kwargs):
        super().__init__(**kwargs)
        self.normals = np.ascontiguousarray(normals, dtype=np.float32)

    def __getitem__(self, index):
        X, x_idx, _, _ = self._features(index)
        return {"X": X, "X_normals": torch.from_numpy(self.normals[x_idx])}


@dataclass
class ScarPINNDataModule:
    config: dict
    case: Optional[str] = None
    dataset_class: Type[Dataset] = CustomDataset
    collocation_dataset_class: Type[Dataset] = CollocationDataset
    boundary_dataset_class: Type[Dataset] = BoundaryDataset
    device: torch.device = None
    current_phase: str = None

    # Outputs populated by setup_data()
    dataloader: Optional[DataLoader] = None
    collocation_dataloader: Optional[DataLoader] = None
    boundary_dataloader: Optional[DataLoader] = None
    X_test: Optional[torch.Tensor] = None
    V_test: Optional[torch.Tensor] = None
    W_test: Optional[torch.Tensor] = None

    X_boundary: Optional[torch.Tensor] = None
    X_normals: Optional[torch.Tensor] = None
    X_ic_train: Optional[torch.Tensor] = None
    V_ic_train: Optional[torch.Tensor] = None
    W_ic_train: Optional[torch.Tensor] = None


    mins: Optional[torch.Tensor] = None
    maxes: Optional[torch.Tensor] = None

    case_data: Optional[CaseData] = None

    def _make_loader(
        self, dataset, batch_size: int, num_workers: int, replacement: bool = False, sampler=None
    ) -> DataLoader:
        if sampler is None:
            sampler = RandomBatchSampler(len(dataset), batch_size, replacement=replacement)
        kwargs = dict(
            sampler=sampler,
            batch_size=None,          # sampler already yields batches
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        if num_workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=2)
        return DataLoader(dataset, **kwargs)

    def setup_data(self):
        print("Loading data")
        if self.device is None:
            self.device = detect_device()
        print("Using device:", self.device)

        self.t_norm = float(self.config["MODEL"].get("physics", {}).get("t_norm", 12.9))

        cfgD = self.config["DATA"]
        sampling = cfgD["sampling"]
        slice_t = int(sampling.get("slice_t", 1))
        self.num_domain = sampling["num_domain"]
        self.num_boundary = sampling["num_boundary"]
        self.num_init = sampling["num_init"]
        num_full_eval = int(sampling.get("num_full_eval", 50000))
        # Stride over mesh vertices for the supervised data (1 = all vertices).
        vertex_stride = int(sampling.get("data_vertex_stride", sampling.get("nx_test_slice", 1)) or 1)

        batch_size = cfgD["loader"]["batch_size"]
        self.batch_size_lbfgs = cfgD["loader"]["batch_size_lbfgs"]
        num_workers = int(cfgD["loader"].get("num_workers", 4))

        np.random.seed(int(self.config.get("PROJECT", {}).get("seed", 42)))

        self.case = resolve_case(self.config, self.case)
        dataset_path = case_dataset_path(self.case)
        data = load_case_data(self.case, dataset_path)
        self.case_data = data
        print(f"Dataset: {dataset_path}")
        print(f"Geometry: {data.summary()}")
        print(
            "Markers (value: count): "
            f"vertices {dict(zip(*np.unique(data.vertex_markers, return_counts=True)))}, "
            f"collocation {dict(zip(*np.unique(data.collocation_markers, return_counts=True)))}, "
            f"boundary {dict(zip(*np.unique(data.boundary_markers, return_counts=True)))}"
        )

        vertices = data.vertices          # (V, 2), already in mm
        vmark = data.vertex_markers
        g_il_values = data.g_il

        split = sampling.get("split")
        train_sims = sampling.get("train_sim_indices")
        if split:
            sampled_indices = split_sim_indices(str(split), g_il_values)
        elif train_sims is None:
            sampled_indices = training_experiment_indices(len(g_il_values))
        else:
            sampled_indices = np.sort(np.atleast_1d(np.asarray(train_sims, dtype=np.int64)))
        self.train_sim_indices = sampled_indices
        g_train = g_il_values[sampled_indices]
        roles = sim_roles(sampled_indices, g_il_values)
        for role in ("train", "interp", "extrap"):
            gs = [round(float(g), 4) for g, r in zip(g_il_values, roles) if r == role]
            print(f"g_il {role}: {gs}")

        # g_il of the physics points: the training values, all simulation values, or a
        # continuous range (log-uniform if log: true). The physics needs no solution data,
        # so "all" and "range" put physics at g_il the data never shows.
        colloc_g = sampling.get("collocation_g") or sampling.get("collocation_sims", "train")
        self.g_range = None
        if isinstance(colloc_g, dict):
            lo, hi = (float(v) for v in colloc_g["range"])
            self.g_range = (lo, hi, bool(colloc_g.get("log", True)))
            g_collocation = np.array([lo, hi], dtype=np.float32)  # placeholders; replaced per batch
            print(f"Physics g_il: continuous in [{lo}, {hi}]{' (log-uniform)' if self.g_range[2] else ''}")
        elif str(colloc_g) == "all":
            g_collocation = g_il_values
            print("Physics g_il: all simulation values")
        else:
            g_collocation = g_train
            print("Physics g_il: training values")

        # Field axes: experiment, time, vertex (all vertices).
        vm_all, W_all = load_fields(dataset_path, sampled_indices)

        # First frame: the first one where the stimulus has depolarised tissue.
        # The PDE has no stimulus current, so the wave must start from the initial condition.
        n_active = (vm_all[0] > ACTIVE_THRESHOLD_MV).sum(axis=1)
        print("Vertices above "
              f"{ACTIVE_THRESHOLD_MV:.0f} mV in frames 0-5: {n_active[:6].tolist()}")
        ic_frame = sampling.get("ic_frame", "auto")
        if ic_frame in (None, "auto"):
            active_frames = np.nonzero(n_active > 0)[0]
            ic_frame = int(active_frames[0]) if active_frames.size else 0
        ic_frame = int(ic_frame)
        self.ic_frame = ic_frame
        frames = np.arange(ic_frame, data.n_times, slice_t)
        t = (frames * data.dt_ms / self.t_norm).astype(np.float32)
        self.t_values = t
        print(f"Initial condition at frame {ic_frame} (t = {ic_frame * data.dt_ms:.0f} ms); "
              f"{len(frames)} frames used")

        vm_all = vm_all[:, frames, :]
        W_all = W_all[:, frames, :]

        # Supervised data on a subset of vertices.
        vidx = np.arange(0, vertices.shape[0], vertex_stride)
        x = vertices[vidx, 0]
        y = vertices[vidx, 1]
        vmark_data = vmark[vidx]
        vm_train = np.ascontiguousarray(vm_all[:, :, vidx])
        W_train = np.ascontiguousarray(W_all[:, :, vidx])
        print(
            f"Fields: vm {vm_all.shape}, supervised vertices {len(vidx)} (stride {vertex_stride}), "
            f"experiments {np.round(g_train, 4).tolist()}"
        )

        # Collocation points and tags come from triangle centroids.
        x_inner = data.collocation_points[:, 0]
        y_inner = data.collocation_points[:, 1]
        vmark_inner = data.collocation_markers

        # Boundary edges include the outer wall and interior holes.
        boundary_normals = data.boundary_normals
        vmark_boundary = data.boundary_markers
        x_boundary = data.boundary_points[:, 0]
        y_boundary = data.boundary_points[:, 1]

        # Hold out validation rows from the supervised data.
        total_dense = vm_train.shape[0] * vm_train.shape[1] * vm_train.shape[2]
        # At most 10 % of the supervised rows are held out, so sparse-data runs keep their data.
        num_test_samples = min(int(sampling.get("num_test_samples", 1024)), max(1, total_dense // 10))
        if total_dense < 2 or num_test_samples < 1:
            raise ValueError("Need at least one training row and one held-out row")
        idx_test = np.sort(np.random.choice(total_dense, num_test_samples, replace=False).astype(np.int64))
        X_np, V_np, W_np = build_dense_batch(
            idx_test, x=x, y=y, t=t, g_values=g_train, vmark=vmark_data, vm=vm_train, W=W_train
        )
        self.X_test = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        self.V_test = torch.tensor(V_np, dtype=torch.float32, device=self.device)
        self.W_test = torch.tensor(W_np, dtype=torch.float32, device=self.device)

        # Full-field evaluation set (all vertices); used for logging only, never for training.
        total_full = vm_all.shape[0] * vm_all.shape[1] * vm_all.shape[2]
        idx_full = np.random.choice(total_full, min(num_full_eval, total_full), replace=False)
        X_np, V_np, _ = build_dense_batch(
            idx_full, x=vertices[:, 0], y=vertices[:, 1], t=t, g_values=g_train,
            vmark=vmark, vm=vm_all, W=W_all,
        )
        self.X_eval_full = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        self.V_eval_full = torch.tensor(V_np, dtype=torch.float32, device=self.device)

        self.dataset = self.dataset_class(
            x=x, y=y, t=t, vmark=vmark_data, g_values=g_train,
            vm=vm_train, W=W_train, excluded_flat_indices=idx_test, device=self.device,
        )
        self.dataloader = self._make_loader(self.dataset, batch_size, num_workers)
        num_batches = len(self.dataloader)
        print(f"Training data: {len(self.dataset)} samples, {num_batches} batches of size {batch_size}, "
              f"{x.shape[0]} vertices, {t.shape[0]} time steps, {g_train.shape[0]} experiments")
        self.config["DATA"]["loader"]["num_batches"] = num_batches

        self.collocation_dataset = self.collocation_dataset_class(
            x=x_inner, y=y_inner, t=t, vmark=vmark_inner, g_values=g_collocation, device=self.device,
        )
        scar_frac = sampling.get("scar_collocation_frac")
        colloc_sampler = None
        border = sampling.get("border_collocation") or {}
        if border and scar_frac is None:
            scar_frac = float(np.mean(vmark_inner >= 2.5))  # band only: keep the rest uniform
        if scar_frac is not None:
            scar_pts = np.nonzero(vmark_inner >= 2.5)[0]
            healthy_pts = np.nonzero(vmark_inner < 2.5)[0]
            band_pts, band_frac = None, 0.0
            if border:
                band_pts, band_frac = self._border_band(data, float(border.get("band_mm", 0.5))), \
                    float(border.get("frac", 0.25))
            colloc_sampler = RegionBatchSampler(
                scar_pts, healthy_pts, n_space=len(x_inner), n_time=len(t), n_exp=len(g_collocation),
                batch_size=self.num_domain, scar_frac=float(scar_frac),
                num_batches=max(1, -(-len(self.collocation_dataset) // self.num_domain)),
                band_points=band_pts, band_frac=band_frac,
            )
            print(f"Collocation batches: {colloc_sampler.n_scar} of {self.num_domain} points in the scar "
                  f"(scar is {len(scar_pts) / len(x_inner):.1%} of the centroids)")
            if colloc_sampler.n_band:
                print(f"Border collocation: {colloc_sampler.n_band} points per batch from {len(band_pts)} "
                      f"centroids within {border.get('band_mm', 0.5)} mm of the scar/healthy interface")
        self.collocation_dataloader = self._make_loader(
            self.collocation_dataset, self.num_domain, num_workers, sampler=colloc_sampler)
        print(f"Collocation data: {len(self.collocation_dataset)} samples, batch size {self.num_domain}")

        boundary_batch_size = cfgD["loader"].get("boundary_batch_size", self.num_boundary)
        self.boundary_dataset = self.boundary_dataset_class(
            x=x_boundary, y=y_boundary, t=t, vmark=vmark_boundary, g_values=g_collocation,
            normals=boundary_normals, device=self.device,
        )
        self.boundary_dataloader = self._make_loader(self.boundary_dataset, boundary_batch_size, num_workers)
        print(f"Boundary data: {len(self.boundary_dataset)} samples, "
              f"{len(self.boundary_dataloader)} batches of size {boundary_batch_size}")

        # Retain the boundary arrays for resample().
        self._boundary_base = dict(
            x=x_boundary, y=y_boundary, t=t, g_values=g_collocation,
            vmark=vmark_boundary, normals=boundary_normals,
        )
        self.resample()

        # Initial condition: the full first frame on all vertices, for every training simulation.
        n_v = vertices.shape[0]
        idx_ic = np.arange(len(g_train) * n_v)  # rows: (experiment, vertex) at time index 0
        X_np, V_np, W_np = build_dense_batch(
            idx_ic, x=vertices[:, 0], y=vertices[:, 1], t=t[:1], g_values=g_train,
            vmark=vmark, vm=vm_all[:, :1, :], W=W_all[:, :1, :],
        )
        self.X_ic_all = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        self.V_ic_all = torch.tensor(V_np, dtype=torch.float32, device=self.device)
        self.W_ic_all = torch.tensor(W_np, dtype=torch.float32, device=self.device)
        self.ic_active_idx = torch.nonzero(self.V_ic_all[:, 0] > ACTIVE_THRESHOLD_MV).flatten()
        print(f"Initial condition: {len(idx_ic)} points, {len(self.ic_active_idx)} depolarised")
        self.sample_ic()

        # Extra physics points around the stimulus early on, where the wave has to take off.
        # Centred on the depolarised vertices of the initial frame; t is continuous.
        stim = sampling.get("stim_collocation") or {}
        self.num_stim = int(stim.get("n", 0) or 0)
        if self.num_stim > 0:
            active = vm_all[0, 0] > ACTIVE_THRESHOLD_MV
            center = vertices[active].mean(axis=0)
            radius = float(stim.get("radius_mm", 3.0))
            sel = np.linalg.norm(data.collocation_points - center, axis=1) <= radius
            self.stim_points = torch.tensor(
                np.column_stack([data.collocation_points[sel], data.collocation_markers[sel]]),
                dtype=torch.float32, device=self.device)
            window = float(stim.get("window_ms", 60.0)) / self.t_norm
            self.stim_t_range = (float(t[0]), float(t[0]) + window)
            self.stim_g = torch.tensor(g_collocation, dtype=torch.float32, device=self.device)
            print(f"Stimulus collocation: {self.num_stim} points per step from {int(sel.sum())} centroids "
                  f"within {radius} mm of ({center[0]:.2f}, {center[1]:.2f}) mm, "
                  f"first {stim.get('window_ms', 60.0)} ms")

        g_bounds = np.concatenate([g_train, g_collocation])
        mins_numpy, maxes_numpy = feature_minmax(vertices[:, 0], vertices[:, 1], t, g_bounds, vmark)
        self.mins = torch.tensor(mins_numpy, dtype=torch.float32, device=self.device)
        self.maxes = torch.tensor(maxes_numpy, dtype=torch.float32, device=self.device)

    def _border_band(self, data, band_mm):
        """Indices of the centroids within band_mm of the scar/healthy interface (either side)."""
        from scar_border import BorderDistance, load_scar_geometry_segments
        bd = BorderDistance(load_scar_geometry_segments(data.path)["interface"]).to(self.device)
        xy = torch.tensor(data.collocation_points, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            d = bd(xy).cpu().numpy()
        return np.nonzero(d <= band_mm)[0]

    def sample_ic(self):
        """IC batch: every depolarised vertex plus num_init random points of the first frame."""
        n = self.X_ic_all.shape[0]
        if self.num_init is None or int(self.num_init) >= n:
            idx = torch.arange(n, device=self.device)
        else:
            rand = torch.randint(n, (int(self.num_init),), device=self.device)
            idx = torch.cat([self.ic_active_idx, rand])
        self.X_ic_train = self.X_ic_all[idx]
        self.V_ic_train = self.V_ic_all[idx]
        self.W_ic_train = self.W_ic_all[idx]
        return self.X_ic_train, self.V_ic_train, self.W_ic_train

    def sample_stim_collocation(self):
        """Stimulus-region physics batch [x, y, t, g_il, marker], or None when disabled."""
        if getattr(self, "num_stim", 0) <= 0:
            return None
        n, dev = self.num_stim, self.device
        pts = self.stim_points[torch.randint(len(self.stim_points), (n,), device=dev)]
        t0, t1 = self.stim_t_range
        t = t0 + (t1 - t0) * torch.rand(n, 1, device=dev)
        g = self.stim_g[torch.randint(len(self.stim_g), (n,), device=dev)].unsqueeze(1)
        return torch.cat([pts[:, :2], t, g, pts[:, 2:3]], dim=1)

    def with_physics_g(self, X):
        """X with column 3 (g_il) redrawn from the continuous physics range; X if no range is set."""
        if self.g_range is None or X is None:
            return X
        lo, hi, log = self.g_range
        u = torch.rand(X.shape[0], device=X.device)
        g = lo * (hi / lo) ** u if log else lo + (hi - lo) * u
        X = X.clone()
        X[:, 3] = g
        return X

    def get_minmax_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.mins is not None and self.maxes is not None, "Call setup_data() first."
        return self.mins, self.maxes

    @torch.no_grad()
    def resample(self):
        """Draw a fresh boundary collocation batch for the BC loss."""
        base = getattr(self, "_boundary_base", None)
        if base is None:
            raise RuntimeError("Call setup_data() before resample().")

        total_boundary = (
            base["x"].shape[0] * base["t"].shape[0] * base["g_values"].shape[0]
        )
        idx_boundary = np.random.choice(total_boundary, self.num_boundary, replace=False)
        X_boundary_numpy, X_normals_numpy = build_boundary_batch(idx_boundary, **base)

        self.X_boundary = torch.tensor(
            X_boundary_numpy, dtype=torch.float32, device=self.device
        )
        self.X_normals = torch.tensor(
            X_normals_numpy, dtype=torch.float32, device=self.device
        )


def iter_case_data_modules(config, cases=None, *, device=None):
    """Yield one data module per case, each with its own configuration."""
    names = resolve_cases(config, cases=cases)
    paths = [case_dataset_path(name).resolve() for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError("Multiple cases must resolve to different HDF5 files")
    for case in names:
        selected = deepcopy(config)
        selected.setdefault("DATA", {})["case"] = case
        module = ScarPINNDataModule(selected, case=case, device=device)
        module.setup_data()
        yield module
