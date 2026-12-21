"""Weighted measurement-space reconstruction on the DG0 triangle graph."""

from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, get_lapack_funcs
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import splu

from .cem import model


def adjacency(nodes, cells, entity):
    """Euclidean edge lengths on the primal or shared-edge dual graph."""
    n, width = cells.shape
    a = cells.ravel()
    b = np.roll(cells, -1, axis=1).ravel()
    edges = np.sort(np.stack((a, b), axis=1), axis=1)
    unique, ids, counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Non-manifold mesh edge")
    if entity == "cell":
        points = nodes[cells].mean(axis=1)
        order = np.argsort(ids)
        offsets = np.cumsum(counts)[counts == 2]
        i, j = order[offsets - 2] // width, order[offsets - 1] // width
    else:
        points = nodes
        i, j = unique.T
    length = np.linalg.norm(points[i] - points[j], axis=1)
    if not len(length) or np.any(length <= 0) or not np.isfinite(length).all():
        raise ValueError("Invalid edge lengths")
    g = coo_matrix((length, (i, j)), shape=(len(points), len(points))).tocsr()
    return g + g.T


def _project(mesh, jac, route):
    norms = np.sum(jac * jac, axis=0)
    # Match NOSERRegularization's adaptive diagonal floor and exponent 0.5.
    diagonal = np.sqrt(np.maximum(norms, max(1e-100, norms.max() * 1e-6)))
    if route == "noser_rm":
        return jac.T / diagonal[:, None]
    graph = adjacency(mesh.nodes, mesh.cells, "cell")
    graph.data = np.median(graph.data) / graph.data
    lap = laplacian(graph, normed=False).tocsc()
    prior = lap if route == "laplace_rm" else lap.T @ lap
    # Match the trace to NOSER and stabilize the constant nullspace.
    prior = prior * (diagonal.sum() / prior.diagonal().sum()) + diags(0.01 * diagonal)
    return splu(prior.tocsc()).solve(jac.T)


class Operator:
    """The prior and unweighted Gram matrix are shared across weight changes."""

    def __init__(self, size, route, amplitude, single, paper=False):
        self.model = model(size, paper)
        voltage, jac, contact = self.model.baseline
        if amplitude:
            sign = np.sign(voltage)[:, None]
            jac, contact = sign * jac, sign * contact
        self.contact = contact
        self.dtype = np.float32 if single else np.float64
        self.jac = np.asarray(jac, dtype=self.dtype)
        self.weighted_prior = paper and route == "noser_rm"
        if self.weighted_prior:
            # A dual-device stream usually alternates two weight vectors.
            self.factors = OrderedDict()
            return
        self.project = np.ascontiguousarray(
            _project(self.model.mesh, jac, route), dtype=self.dtype
        )
        gram = self.jac @ self.project
        self.gram = 0.5 * (gram + gram.T)
        self._last_key = None

    def _weighted(self, key, alpha, w):
        """Use the weighted Jacobian for both NOSER and the data term.

        Store the DG0 projection and the small factorization together. Retaining
        four plans bounds memory even when diagnostic weights change every frame.
        """
        if key not in self.factors:
            a = w[:, None] * self.jac
            projection = np.ascontiguousarray(
                _project(self.model.mesh, a, "noser_rm"), dtype=self.dtype
            )
            system = a @ projection
            system = (system + system.T) * 0.5
            system.flat[::209] += alpha
            ev = np.linalg.eigvalsh(system)
            if not np.all(np.isfinite(ev)) or ev[0] <= 0:
                raise ValueError("Invalid weighted NOSER system")
            chol = cho_factor(system, check_finite=False)
            self.factors[key] = (projection, chol, float(ev[-1] / ev[0]))
            if len(self.factors) > 4:
                self.factors.popitem(last=False)
        self.factors.move_to_end(key)
        return self.factors[key]

    def reconstruct(self, frame):
        w = np.sqrt(frame.weights).astype(self.dtype)
        key = (frame.alpha, w.tobytes())
        if self.weighted_prior:
            project, factor, condition = self._weighted(key, frame.alpha, w)
            rhs = frame.measured.astype(frame.dtype) * w
            if np.iscomplexobj(rhs):
                both = project @ cho_solve(
                    factor, np.stack([rhs.real, rhs.imag], axis=1), check_finite=False
                )
                return both[:, 0] + 1j * both[:, 1], condition
            return project @ cho_solve(factor, rhs, check_finite=False), condition
        if key != self._last_key:
            # A zero weight removes a row exactly, with no division by w.
            system = (w[:, None] * self.gram) * w
            system.flat[::209] += frame.alpha
            if not np.isfinite(system).all():
                raise ValueError("Invalid weighted reconstruction system")
            factor = cho_factor(system, lower=False, check_finite=False)
            pocon = get_lapack_funcs("pocon", (system,))
            rcond, info = pocon(factor[0], np.linalg.norm(system, 1))
            if info or rcond <= 0:
                raise ValueError("Unable to estimate the weighted system condition")
            self._factor, self._condition = factor, 1.0 / rcond
            self._last_key = key
        d = frame.measured.astype(frame.dtype)
        rhs = w * d
        # The background is real, so both phasor components share one SPD factor.
        if np.iscomplexobj(d):
            rhs = np.column_stack((rhs.real, rhs.imag))
        coeff = cho_solve(self._factor, rhs, check_finite=False)
        if np.iscomplexobj(d):
            solution = self.project @ (w[:, None] * coeff)
            delta = solution[:, 0] + 1j * solution[:, 1]
        else:
            delta = self.project @ (w * coeff)
        return delta, self._condition


@lru_cache(maxsize=4)
def operator(size, route, amplitude, single, paper=False):
    return Operator(size, route, amplitude, single, paper)
