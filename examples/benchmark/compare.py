"""Reproduce the paired CPU comparison from the PyEIDORS 1.5 project root.

Run with bash examples/benchmark/run.sh. Use the classic image so both
the FEniCS implementation and the 1.5 solver share the same SciPy and BLAS.
The only measurement inputs are the two bundled cycle 549 frames.
"""

from time import perf_counter
import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
import dolfin as df
from pyeidors.forward.eit_forward_model import EITForwardModel
from pyeidors.inverse.jacobian.adjoint_jacobian import EidorsStyleAdjointJacobian
from pyeidors.data.structures import PatternConfig
from pyeidors.eithost.cem import ForwardModel
from pyeidors.eithost.mesh import disk
from pyeidors.api import Solver2D
import h5py

df.set_log_level(40)
print("versions", df.__version__, np.__version__, scipy.__version__)
d = disk(paper=True)
m = df.Mesh()
# Use the exact same coordinates, electrode facets and DG0 cell order.
e = df.MeshEditor()
e.open(m, "triangle", 2, 2)
e.init_vertices(len(d.xy))
for i, x in enumerate(d.xy):
    e.add_vertex(i, x)
e.init_cells(len(d.cells))
for i, c in enumerate(d.cells):
    e.add_cell(i, c.astype(np.uintp))
e.close()
m.init(1, 0)
mf = df.MeshFunction("size_t", m, 1, 0)
fac = {tuple(sorted(pair)): int(k) + 2 for pair, k in zip(d.edges, d.electrodes)}
for edge in df.facets(m):
    idx = tuple(sorted(edge.entities(0)))
    if idx in fac:
        mf[edge] = fac[idx]
m.boundaries_mf = mf
m.association_table = {"electrode_" + str(i + 1): i + 2 for i in range(16)}
np.testing.assert_equal(np.bincount(mf.array().astype("int64"))[2:], np.full(16, 5))
assert np.allclose(m.coordinates(), d.xy) and np.array_equal(
    np.sort(m.cells(), axis=1), np.sort(d.cells, axis=1)
)
print("mesh aligned", len(d.nodes), len(d.cells), "electrode facets", len(fac))
f = EITForwardModel(16, PatternConfig(n_elec=16), np.full(16, d.contact_impedance), m)
jac_f = EidorsStyleAdjointJacobian(f, use_torch=False, device="cpu")
sigma = df.Function(f.V_sigma)
perm = np.array([f.V_sigma.dofmap().cell_dofs(i)[0] for i in range(len(d.cells))])


def set_sigma(x):
    a = np.empty_like(x)
    a[perm] = x
    sigma.vector().set_local(a)
    sigma.vector().apply("insert")


native = ForwardModel(d)
x = np.ones(len(d.cells))
set_sigma(x)


def fv():
    return f.pattern_manager.apply_meas_pattern(f.forward_solve(sigma)[1])


def nv():
    return native.solve(x)[0]


def fj():
    return jac_f.calculate(sigma)[:, perm]


# Drop only the cached baseline for the rebuild test. This computes
# the contact derivative in addition to the voltage Jacobian.
def nj():
    native.__dict__.pop("baseline", None)
    return native.baseline[1]


def compare(k, a, b):
    print(
        k,
        "max_abs",
        np.max(abs(a - b)),
        "relative_L2",
        np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(a)),
    )


v1, v2 = fv(), nv()
compare("voltage_uniform", v1, v2)
print("first Jacobian evaluation, excluding JIT from subsequent timings")
j1, j2 = fj(), nj()
compare("jacobian", j1, j2)
assert np.allclose(j1, j2, rtol=1e-7, atol=1e-10)


def timer(fun, n=1):
    t = perf_counter()
    for _ in range(n):
        fun()
    return (perf_counter() - t) * 1000 / n


def pair(k, left, right, repeat, batch=1):
    a, b = [], []
    for i in range(repeat):
        if i % 2 == 0:
            a.append(timer(left, batch))
            b.append(timer(right, batch))
        else:
            b.append(timer(right, batch))
            a.append(timer(left, batch))
    print(
        k,
        "medians_ms old new",
        np.median(a),
        np.median(b),
        "reps",
        repeat,
        "batch",
        batch,
        "minmax",
        np.round((min(a), max(a), min(b), max(b)), 4),
    )


pair("forward_16drive", fv, nv, 9)
pair("rebuild_jacobian", fj, nj, 3)


# Both sources use the same weighted NOSER rule. The timed inner kernel
# reuses the prior and factorization, excluding the transport and filtering.
def plan(j, v, w):
    A = np.sign(v)[:, None] * j * np.sqrt(w)[:, None]
    norm2 = np.sum(A * A, axis=0)
    prior = np.sqrt(np.maximum(norm2, max(1e-100, norm2.max() * 1e-6)))
    p = np.ascontiguousarray(A.T / prior[:, None])
    h = A @ p
    h = (h + h.T) * 0.5
    h.flat[::209] += 0.01
    cf = cho_factor(h, check_finite=False)
    return lambda dv: p @ cho_solve(cf, np.sqrt(w) * dv, check_finite=False)


real = Solver2D()
with h5py.File("/measurements.h5", "r") as data:
    for label in ("lower", "upper"):
        g = data[label]
        assert int(g["block"][-1]) == 549
        ref, target, w = g["reference"][:], g["target"][-1], g["weights"][-1]
        y = target - ref
        first = plan(j1, v1, w)
        second = plan(j2, v2, w)
        d1, d2 = first(y), second(y)
        comparison = real.reconstruct(ref, target, weights=w)
        compare(label + "_raw_change", d1, comparison.change)
        np.testing.assert_allclose(d2, comparison.change, atol=1e-12, rtol=1e-9)
        if label == "lower":
            pair("inverse_fixed_NOSER_plan", lambda: first(y), lambda: second(y), 9, 20)
            x[:] = 1 + comparison.change
            set_sigma(x)
            compare("voltage_nonuniform", fv(), nv())
print("PASS")
