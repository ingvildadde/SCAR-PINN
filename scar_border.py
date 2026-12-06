"""Distance to the scar border (the interface between scar and healthy elements).

The membrane potential is continuous across the scar border, but its normal
derivative jumps: the flux Sigma grad V is continuous while Sigma changes by
about two orders of magnitude. A smooth network of (x, y, t) cannot represent
this kink. Feeding the network a function of the distance to the border, which
itself has a kink there, lets it bend sharply at the border while V stays
continuous (cusp-capturing PINN, Tseng et al. 2023).

The distance is exact (to the mesh's interface edges) and differentiable with
respect to (x, y), so the physics derivatives include the chain rule through it.
"""
import math

import h5py
import numpy as np
import torch
import torch.nn as nn

XY_MICRO_TO_MILLI = 1.0e-3
SCAR_MARKER_THRESHOLD = 2.5


def scar_interface_segments(vertices, topology, element_markers):
    """Mesh edges shared by one scar and one healthy triangle, as (S, 2, 2) end points."""
    tri = np.asarray(topology, dtype=np.int64)
    scar = np.asarray(element_markers) >= SCAR_MARKER_THRESHOLD
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges.sort(axis=1)
    edge_scar = np.tile(scar, 3)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    n_scar = np.bincount(inverse, weights=edge_scar, minlength=len(counts))
    interface = (counts == 2) & (n_scar == 1)
    first = np.zeros(len(counts), dtype=np.int64)
    first[inverse[::-1]] = np.arange(len(edges))[::-1]  # one occurrence of each unique edge
    seg = edges[first[interface]]
    return np.asarray(vertices)[seg]  # (S, 2, 2)


def _point_segment_d2(p, a, ab, ab2):
    """Squared distance of points p (..., 2) to segments a + s ab, s in [0, 1] (broadcast)."""
    ap = p - a
    s = ((ap * ab).sum(-1) / ab2).clamp(0.0, 1.0)
    return (ap - s[..., None] * ab).pow(2).sum(-1)


class BorderDistance(nn.Module):
    """d(x, y): Euclidean distance (mm) to the nearest of a set of segments.

    The nearest segment is found without gradients; the distance to that segment
    is then recomputed with gradients, which gives the exact gradient of the min
    almost everywhere. For speed, a uniform grid (cell size `cell_mm`) stores for
    each cell every segment that can be nearest to some point in the cell:
    with c the cell centre, r its half-diagonal and d* = min_j d(c, j), any point
    p in the cell has d(p, j) >= d(c, j) - r and min_j d(p, j) <= d* + r, so only
    segments with d(c, j) <= d* + 2r qualify. The search is exact inside the grid.
    """

    def __init__(self, segments, bounds=None, cell_mm=0.25, chunk=512):
        super().__init__()
        seg = torch.as_tensor(np.asarray(segments), dtype=torch.float32)
        a, ab = seg[:, 0].contiguous(), (seg[:, 1] - seg[:, 0]).contiguous()
        ab2 = ab.pow(2).sum(1).clamp_min(1e-12)
        # Buffers are not saved in the state dict: they are rebuilt from the mesh.
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("ab", ab, persistent=False)
        self.register_buffer("ab2", ab2, persistent=False)

        pts = seg.reshape(-1, 2)
        lo = pts.min(0).values if bounds is None else torch.as_tensor(bounds[0], dtype=torch.float32)
        hi = pts.max(0).values if bounds is None else torch.as_tensor(bounds[1], dtype=torch.float32)
        h = float(cell_mm)
        n = ((hi - lo) / h).ceil().long().clamp_min(1)
        self.register_buffer("lo", lo.clone(), persistent=False)
        self.register_buffer("n_cells", n, persistent=False)
        self.h = h
        self.register_buffer("cand", self._candidates(a, ab, ab2, lo, n, h, chunk), persistent=False)

    @staticmethod
    @torch.no_grad()
    def _candidates(a, ab, ab2, lo, n, h, chunk):
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        a, ab, ab2, lo = a.to(dev), ab.to(dev), ab2.to(dev), lo.to(dev)
        ix, iy = torch.meshgrid(torch.arange(int(n[0]), device=dev), torch.arange(int(n[1]), device=dev),
                                indexing="ij")
        centres = lo + (torch.stack([ix.flatten(), iy.flatten()], 1).float() + 0.5) * h
        reach = 2 * (h * math.sqrt(2) / 2)
        lists = []
        for i in range(0, len(centres), chunk):
            d = _point_segment_d2(centres[i:i + chunk, None], a[None], ab[None], ab2[None]).sqrt()
            within = d <= d.min(1, keepdim=True).values + reach          # (chunk, S)
            cnt = within.sum(1, keepdim=True)
            k = int(cnt.max())
            # Candidates sorted by distance; cells with fewer repeat their nearest segment.
            idx = torch.topk(d, k, dim=1, largest=False).indices
            pos = torch.arange(k, device=dev)[None]
            lists.append((torch.where(pos < cnt, idx, idx[:, :1]).to(torch.int32).cpu()))
        k = max(c.shape[1] for c in lists)
        cand = torch.cat([torch.cat([c, c[:, :1].expand(-1, k - c.shape[1])], 1) for c in lists])
        return cand

    @property
    def n_segments(self):
        return self.a.shape[0]

    @torch.no_grad()
    def nearest(self, xy):
        """Index of the nearest segment for each point, (N,)."""
        cell = ((xy - self.lo) / self.h).floor().long()
        cell = torch.minimum(cell.clamp_min(0), self.n_cells - 1)
        cand = self.cand[cell[:, 0] * self.n_cells[1] + cell[:, 1]].long()   # (N, k)
        d2 = _point_segment_d2(xy[:, None], self.a[cand], self.ab[cand], self.ab2[cand])
        return cand.gather(1, d2.argmin(1, keepdim=True))[:, 0]

    def forward(self, xy):
        """Distance (N,) of points xy (N, 2) in mm; differentiable in xy."""
        k = self.nearest(xy.detach())
        d2 = _point_segment_d2(xy, self.a[k], self.ab[k], self.ab2[k])
        # Small floor keeps the gradient finite exactly on a segment.
        return (d2 + 1e-12).sqrt()


def load_scar_geometry_segments(path):
    """Segments (mm) of the scar/healthy interface and of the interior holes of the mesh.

    Holes are all boundary components except the outer wall (the longest one).
    Returns {"interface": (S1, 2, 2), "holes": (S2, 2, 2), "bounds": (lo, hi)}, with bounds
    the mesh bounding box (padded by 0.5 mm) for BorderDistance's search grid.
    """
    with h5py.File(path, "r") as fh:
        vertices = fh["coordinates"][:, :2] * XY_MICRO_TO_MILLI
        topology = fh["topology"][:]
        element_markers = fh["element_markers"][:]
        boundary_edges = fh["boundary_edges"][:]
        components = fh["boundary_components"][:]
        lengths = fh["boundary_edge_lengths"][:]
    outer = np.argmax(np.bincount(components, weights=lengths))
    return dict(interface=scar_interface_segments(vertices, topology, element_markers),
                holes=vertices[boundary_edges[components != outer]],
                bounds=(vertices.min(0) - 0.5, vertices.max(0) + 0.5))
