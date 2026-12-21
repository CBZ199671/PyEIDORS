"""Public Python API shared by real-time, batch and reproducibility runs."""

from dataclasses import dataclass

import numpy as np

from .. import __version__
from . import kalman
from .mesh import disk
from .operators import operator
from .request import Frame


@dataclass(frozen=True)
class Result:
    arrays: dict
    metadata: dict


class Reconstructor:
    """One serialized worker, with bounded per-reference Kalman sessions."""

    def __init__(self, *, paper=False):
        self.paper = paper
        self.sessions = {}

    def reconstruct(self, request):
        frame = Frame.parse(request, paper=self.paper)
        md = frame.metadata
        mesh = disk(frame.size, self.paper)
        mesh.check_binding(md.get("eithost_bound_mesh"))
        op = operator(
            frame.size,
            frame.route,
            frame.mode == "amplitude_only",
            frame.dtype == "complex64",
            self.paper,
        )
        raw, condition = op.reconstruct(frame)
        if not np.isfinite(raw).all():
            raise ValueError("Invalid static reconstruction")
        delta = raw
        arrays = {
            "node_coords": mesh.nodes,
            "cell_connectivity": mesh.cells,
            "measured": frame.measured.astype(frame.dtype),
            "weighted_system_condition_number": condition,
            "contact_jacobian_208x16": op.contact.astype(frame.dtype, copy=False),
        }
        sessions = self.sessions.copy()
        if md.get("dynamic_kalman_enabled", False):
            delta, diagnostics = kalman.update(
                sessions, frame, raw, op.jac, paper=self.paper
            )
            arrays.update(diagnostics)
            arrays["raw_conductivity"] = 1 + raw
        # The signed/complex linear prediction is in the same oriented raw
        # voltage space as the measured difference, even for a zero reference.
        arrays.update(
            conductivity=1 + delta, conductivity_change=delta, simulated=op.jac @ delta
        )
        if not np.isfinite(arrays["simulated"]).all():
            raise ValueError("Non-finite simulated voltage")
        metadata = {
            **mesh.index,
            "pyeidors_version": __version__,
            "model": "eithost_2650_P1_DG0_CEM" if self.paper else "v1_P1_DG0_CEM",
            "weighted_noser_prior": op.weighted_prior,
            "mesh": mesh.name,
            "mesh_size": frame.size,
            "model_radius_m": None if self.paper else mesh.radius,
            "model_radius": mesh.radius,
            "display_radius": 1.0,
            "contact_impedance": mesh.contact_impedance,
            "background_conductivity": 1.0,
            "reconstruction_scale_status": "model_relative",
            "reconstruction_scale_provenance": md.get(
                "reconstruction_scale_provenance"
            ),
            "set_label": md.get("set_label"),
            "block_number": frame.block,
            "simulation_inverse_route": frame.route,
            "lambda_eff": frame.alpha,
            "measurement_weight_policy": md.get("measurement_weight_policy"),
            "active_channels": int(np.count_nonzero(frame.weights)),
            "eit_value_mode": frame.mode,
            "rm_dtype": frame.dtype,
            "difference_mode": "raw",
            "difference_orientation": frame.orientation,
            "voltage_fit": "linearized_CEM",
            "compute_backend": "cpu_scipy_spd",
            "dynamic_kalman_session_id": md.get("dynamic_kalman_session_id"),
            "dynamic_kalman_fingerprint": md.get("dynamic_kalman_fingerprint"),
            "dynamic_kalman_innovation_candidate": md.get(
                "dynamic_kalman_innovation_candidate", False
            ),
            "dynamic_kalman_nis_threshold_per_dof": md.get(
                "dynamic_kalman_nis_threshold_per_dof"
            ),
        }
        self.sessions = sessions
        return Result(arrays, metadata)
