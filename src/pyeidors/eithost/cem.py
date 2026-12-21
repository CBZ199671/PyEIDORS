"""P1 potentials and DG0 conductivity, using the public v1 CEM weak form."""

from __future__ import annotations

from functools import cached_property, lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..data.structures import PatternConfig
from ..electrodes import StimMeasPatternManager
from .mesh import Disk, disk

Z_CONTACT = 1e-6


def _assemble(indices, entries, n):
    shape = entries.shape
    r = np.broadcast_to(indices[:, :, None], shape)
    c = np.broadcast_to(indices[:, None, :], shape)
    return coo_matrix((entries.ravel(), (r.ravel(), c.ravel())), shape=(n, n)).tocsc()


class ForwardModel:
    """Sixteen adjacent solves also give all adjoint fields by reciprocity."""

    def __init__(self, mesh: Disk):
        self.mesh = mesh
        self.n = n = len(mesh.xy)
        tri = mesh.xy[mesh.cells]
        # Local basis gradients, independent of triangle orientation.
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if not np.all(np.isfinite(det) & (np.abs(det) > 1e-20)):
            raise ValueError("Invalid triangle in the forward model")
        self.area = 0.5 * np.abs(det)
        diff = np.roll(tri, -1, axis=1) - np.roll(tri, 1, axis=1)
        self.grad = diff[:, :, ::-1] * [1, -1] / det[:, None, None]
        self.local = (self.grad @ self.grad.swapaxes(1, 2)) * self.area[:, None, None]
        self.length = np.linalg.norm(
            mesh.xy[mesh.edges[:, 0]] - mesh.xy[mesh.edges[:, 1]], axis=1
        )
        self.facet = np.column_stack((mesh.edges, n + mesh.electrodes))
        # Integral of (u-U)(v-V) along a P1 edge, per unit length.
        self.mass = np.array([[2, 1, -3], [1, 2, -3], [-3, -3, 6]]) / 6
        self.boundary = self._boundary(np.full(16, mesh.contact_impedance))
        manager = StimMeasPatternManager(PatternConfig(n_elec=16))
        self.drive = np.repeat(np.arange(16), 13)
        self.measure = (self.drive + np.tile(np.arange(2, 15), 16)) % 16
        stim = manager.stim_matrix
        # V(k)-V(k+1) is the negative of the kth drive pattern.
        if not np.array_equal(
            stim, np.roll(np.eye(16), 1, axis=1) - np.eye(16)
        ) or not np.array_equal(np.vstack(manager.meas_matrices), -stim[self.measure]):
            raise ValueError("PatternConfig disagrees with EitHost 16 x 13 order")
        self.rhs = np.zeros((n + 17, 16))
        self.rhs[n : n + 16] = stim.T

    def _boundary(self, z):
        # The last row enforces sum(U_e) = 0 with a Lagrange multiplier.
        n = self.n + 17
        last = np.full(16, n - 1)
        elec = self.n + np.arange(16)
        gauge = coo_matrix(
            (np.ones(32), (np.r_[elec, last], np.r_[last, elec])), shape=(n, n)
        )
        entries = (self.length / z[self.mesh.electrodes])[:, None, None] * self.mass
        return _assemble(self.facet, entries, n) + gauge

    def solve(self, sigma=1.0, contact=None):
        """Return signed 208 voltages and all solved potentials."""
        sigma = np.broadcast_to(np.asarray(sigma), (len(self.mesh.cells),))
        if not np.isfinite(sigma).all() or np.any(sigma.real <= 0):
            raise ValueError("The forward model needs positive real conductivity")
        entries = sigma[:, None, None] * self.local
        matrix = _assemble(self.mesh.cells, entries, self.n + 17)
        boundary = self.boundary
        if contact is not None:
            z = np.broadcast_to(np.asarray(contact), (16,))
            if not np.all(np.isfinite(z) & (z.real > 0)):
                raise ValueError("Expected positive contact impedance")
            boundary = self._boundary(z)
        u = splu(matrix + boundary).solve(self.rhs)
        voltages = (
            u[self.n + self.measure, self.drive]
            - u[self.n + (self.measure + 1) % 16, self.drive]
        )
        return voltages, u

    @cached_property
    def baseline(self):
        v, u = self.solve()
        if not np.all(np.isfinite(v) & (np.abs(v) > 1e-12)):
            raise ValueError("Undefined magnitude linearization at the background")
        g = np.einsum("tid,tij->jtd", self.grad, u[self.mesh.cells])
        # dV/dsigma = -integral(grad u_drive . grad u_adjoint).
        jac = np.einsum("itd,itd->it", g[self.drive], g[self.measure]) * self.area
        # dV/dz_e = integral((u-U)(u_adj-U_adj)) / z_e**2.
        diff = u[self.mesh.edges] - u[self.n + self.mesh.electrodes, None, :]
        edge_terms = diff.swapaxes(1, 2) @ self.mass[:2, :2] @ diff
        contact = np.zeros((16, 16, 16))
        np.add.at(
            contact, self.mesh.electrodes, edge_terms * self.length[:, None, None]
        )
        contact = (
            -contact[:, self.drive, self.measure].T / self.mesh.contact_impedance**2
        )
        return v, jac, contact


@lru_cache(maxsize=3)
def model(size, paper=False):
    return ForwardModel(disk(size, paper))
