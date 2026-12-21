"""Linearized real 3D difference EIT on a labeled tetrahedral CEM mesh."""

from __future__ import annotations

from functools import cached_property
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..eithost.cem import _assemble
from ..eithost.request import positive
from ._cylinder import cylinder
from .fields import Image


def _real(data, name):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real values")
    return np.array(a, dtype=np.float64, copy=True)


def _indices(data, width, limit, name):
    a = np.asarray(data)
    if (
        a.dtype.kind not in "iu"
        or a.ndim != 2
        or a.shape[1] != width
        or not len(a)
        or a.min() < 0
        or a.max() >= limit
    ):
        raise ValueError(
            f"{name} must have {width} columns of zero-based integer indices"
        )
    return a.astype(np.int32, copy=True)


def _parameter(value, length, name):
    a = _real(value, name)
    if a.ndim == 0:
        a = np.full(length, a.item(), dtype=float)
    if a.shape != (length,) or (a <= 0).any():
        raise ValueError(
            f"{name} must be positive and scalar or a vector of length {length}"
        )
    return a


def _validate_boundary(cells, patches):
    """Require each electrode triangle to be unique and on the exterior."""
    faces = np.vstack([np.delete(cells, i, axis=1) for i in range(4)])
    faces = np.sort(faces, axis=1)
    ordered = np.sort(patches, axis=1)
    if len(np.unique(ordered, axis=0)) != len(patches):
        raise ValueError("An electrode triangle may be assigned only once")
    _, index = np.unique(np.vstack((faces, ordered)), axis=0, return_inverse=True)
    count = np.bincount(index[: len(faces)], minlength=index.max() + 1)
    if count.max() > 2 or np.any(count[index[len(faces) :]] != 1):
        raise ValueError(
            "Electrodes need boundary faces of a manifold tetrahedral mesh"
        )


class Solver3D:
    """Tetrahedral CEM with real conductivity and channel pairs [I+, I-, V+, V-].

    Use a physical mesh and calibrated signed voltages from that same protocol.
    A single Gauss-Newton difference step uses the Jacobian at `background`.
    This is a separate forward/inverse experiment from the two-plane display.
    """

    def __init__(
        self,
        nodes: ArrayLike,
        tetrahedra: ArrayLike,
        electrode_faces: ArrayLike,
        electrode_ids: ArrayLike,
        channels: ArrayLike,
        *,
        contact_impedance: ArrayLike,
        current: float = 1.0,
        background: ArrayLike = 1.0,
    ):
        self.nodes = xyz = _real(nodes, "nodes")
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4:
            raise ValueError("nodes must have shape (N,3)")
        self.cells = cells = _indices(tetrahedra, 4, len(xyz), "tetrahedra")
        if len(np.unique(cells)) != len(xyz) or len(
            np.unique(np.sort(cells, axis=1), axis=0)
        ) != len(cells):
            raise ValueError(
                "Every node must be used and each tetrahedron must occur once"
            )
        self.electrode_faces = faces = _indices(
            electrode_faces, 3, len(xyz), "electrode_faces"
        )
        _validate_boundary(cells, faces)
        ids = np.asarray(electrode_ids)
        if ids.dtype.kind not in "iu" or ids.shape != (len(faces),):
            raise ValueError(
                "Supply one zero-based electrode ID for each electrode triangle"
            )
        unique = np.unique(ids)
        e = len(unique)
        if e < 2 or not np.array_equal(unique, np.arange(e)):
            raise ValueError("Electrode IDs must be consecutive from zero")
        self.electrode_ids = ids = ids.astype(np.int32, copy=True)
        self.channels = c = _indices(channels, 4, e, "channels")
        if np.any(c[:, 0] == c[:, 1]) or np.any(c[:, 2] == c[:, 3]):
            raise ValueError(
                "Drive and measurement pairs each need two distinct electrodes"
            )
        self.current = positive(current, "current")
        self.background = _parameter(background, len(cells), "background")
        self.contact_impedance = z = _parameter(
            contact_impedance, e, "contact_impedance"
        )
        corners = xyz[cells]
        edges = corners[:, 1:] - corners[:, :1]
        det = np.abs(np.linalg.det(edges))
        scale = np.linalg.norm(edges, axis=2).max(axis=1)
        if not np.isfinite(det).all() or np.any(det <= 1e-12 * scale**3):
            raise ValueError("Degenerate tetrahedron")
        self.volumes = det / 6
        inverse = np.linalg.inv(edges).swapaxes(1, 2)
        self._grad = np.concatenate(
            (-inverse.sum(axis=1, keepdims=True), inverse), axis=1
        )
        self._local = (self._grad @ self._grad.swapaxes(1, 2)) * self.volumes[
            :, None, None
        ]
        n = len(xyz)
        total = n + e + 1
        # P1 surface integral of (u - U_e)(v - V_e) / z_e on each electrode.
        a, b, d = xyz[faces].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1)
        mass = np.full((4, 4), -1 / 3)
        mass[:3, :3] = (np.eye(3) + 1) / 12
        mass[3, 3] = 1
        patch = np.column_stack((faces, n + ids))
        boundary = _assemble(patch, (area / z[ids])[:, None, None] * mass, total)
        # Gauge sum(U_e)=0. Solve only E-1 independent current patterns.
        elec = n + np.arange(e)
        last = np.full(e, total - 1)
        self._boundary = (
            boundary
            + coo_matrix(
                (np.ones(2 * e), (np.r_[elec, last], np.r_[last, elec])),
                shape=(total, total),
            ).tocsc()
        )
        self._rhs = np.zeros((total, e - 1))
        self._rhs[n : n + e - 1] = np.eye(e - 1)
        self._rhs[n + e - 1] = -1
        for x in (
            self.nodes,
            self.cells,
            self.channels,
            self.volumes,
            self.background,
            self.contact_impedance,
            faces,
            ids,
        ):
            x.flags.writeable = False

    @classmethod
    def cylinder(
        cls,
        *,
        electrodes_per_ring: int = 8,
        radius: float = 1.0,
        height: float = 2.0,
        contact_impedance: ArrayLike = 0.01,
        current: float = 1.0,
        background: ArrayLike = 1.0,
    ):
        """Synthetic two-ring example with adjacent and cross-ring current and voltage pairs."""
        return cls(
            *cylinder(electrodes_per_ring, radius, height),
            contact_impedance=contact_impedance,
            current=current,
            background=background,
        )

    @property
    def centers(self) -> np.ndarray:
        return self.nodes[self.cells].mean(axis=1)

    def _solve(self, sigma):
        n = len(self.nodes)
        matrix = _assemble(
            self.cells, self._local * sigma[:, None, None], len(self._rhs)
        )
        try:
            basis = splu(matrix + self._boundary).solve(self._rhs)
        except RuntimeError as exc:
            raise ValueError(
                "Singular 3D CEM. Check mesh connectivity and electrodes"
            ) from exc
        # The last electrode is the reference of this basis only.
        basis = np.column_stack((basis, np.zeros(len(basis))))
        if not np.isfinite(basis).all():
            raise ValueError("Non-finite CEM solution")
        i, j, k, neg = self.channels.T
        u = basis[n:-1]
        voltage = self.current * ((u[k, i] - u[k, j]) - (u[neg, i] - u[neg, j]))
        return voltage, basis[:n]

    def forward(self, conductivity: ArrayLike | None = None) -> np.ndarray:
        """Return the signed voltage for each configured channel."""
        if conductivity is None:
            return self._baseline[0].copy()
        return self._solve(_parameter(conductivity, len(self.cells), "conductivity"))[0]

    @cached_property
    def _baseline(self):
        return self._solve(self.background)

    @cached_property
    def _jacobian(self):
        # Reciprocity uses a unit adjoint current for each differential readout.
        g = np.einsum("tka,tke->eta", self._grad, self._baseline[1][self.cells])
        jac = np.empty((len(self.channels), len(self.cells)))
        for row, (i, j, k, neg) in enumerate(self.channels):
            jac[row] = (
                -self.current
                * self.volumes
                * np.einsum("ij,ij->i", g[i] - g[j], g[k] - g[neg])
            )
        return jac

    def jacobian(self) -> np.ndarray:
        """Return the signed CEM sensitivity matrix (channels, tetrahedra)."""
        return self._jacobian.copy()

    def reconstruct(
        self,
        reference: ArrayLike,
        target: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        alpha: float = 0.01,
    ) -> Image:
        """Weighted NOSER difference solve with ridge alpha times mean Gram diagonal."""
        ref = _real(reference, "reference")
        obs = _real(target, "target")
        m = len(self.channels)
        if ref.shape != (m,) or obs.shape != (m,):
            raise ValueError(f"Expected {m} signed voltages in protocol order")
        w = np.ones(m) if weights is None else _real(weights, "weights")
        if w.shape != (m,) or not np.any(w) or (w < 0).any() or (w > 1).any():
            raise ValueError(
                "Expected one weight in [0,1] per channel, with at least one active"
            )
        alpha = positive(alpha, "alpha")
        used = w > 0
        sqrtw = np.sqrt(w[used])
        a = self._jacobian[used] * sqrtw[:, None]
        norm2 = np.einsum("ij,ij->j", a, a)
        if not np.isfinite(norm2).all() or norm2.max() <= 0:
            raise ValueError("The active protocol has no usable sensitivity")
        proj = a.T / np.sqrt(np.maximum(norm2, 1e-6 * norm2.max()))[:, None]
        gram = a @ proj
        ridge = alpha * float(np.mean(gram.diagonal()))
        gram.flat[:: len(gram) + 1] += ridge
        diff = obs - ref
        delta = proj @ cho_solve(cho_factor(gram), sqrtw * diff[used])
        if not np.isfinite(delta).all():
            raise ValueError("Invalid volumetric reconstruction")
        result = self.background + delta
        return Image(
            self.nodes,
            self.cells,
            result,
            delta,
            result,
            diff,
            self._jacobian @ delta,
            None,
            dict(
                model="P1-DG0-tetrahedral-CEM",
                method="linearized_difference_noser",
                alpha=alpha,
                ridge=ridge,
                current=self.current,
                active_channels=int(used.sum()),
                electrodes=len(self.contact_impedance),
                display_only=False,
            ),
        )


def reconstruct_3d(
    solver: Solver3D, reference: ArrayLike, target: ArrayLike, **kwargs
) -> Image:
    """Explicit 3D inversion. A calibrated volumetric solver is required."""
    if not isinstance(solver, Solver3D):
        raise TypeError(
            "Provide a Solver3D matching the experiment and voltage protocol"
        )
    return solver.reconstruct(reference, target, **kwargs)
