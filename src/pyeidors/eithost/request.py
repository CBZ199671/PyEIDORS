"""Validate EitHost's 16 x 13 adjacent-electrode difference measurements."""

from dataclasses import dataclass
import math

import numpy as np

from .mesh import DEFAULT_SIZE

PRESETS = {"noser_rm": 0.1, "laplace_rm": 0.1, "curvature_rm": 0.1}
_LAYOUT = {
    "n_elec": 16,
    "n_rings": 1,
    "mesh_dimension": 2,
    "stim_pattern": "{ad}",
    "meas_pattern": "{ad}",
    "rotate_meas": True,
    "use_meas_current": False,
    "use_meas_current_next": 0,
    "stim_first_positive": False,
    "stim_direction": "ccw",
    "meas_direction": "ccw",
    "drive_mode": "normalized",
    "drive_value": 1,
    "radius": 1.0,
    "geometry_scale_to_m": 1.0,
    "input_layout": "row_major_16x13_208",
    "input_mode": "adjacent_pair_voltage",
    "measurement_weight_count": 208,
    "difference_mode": "raw",
    "simulation_inverse_route_kind": "rm",
    "reconstruction_scale_status": "model_relative",
}


def vector(values, name):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (208,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain exactly 208 finite values")
    return a


def positive(x, name):
    if (
        isinstance(x, bool)
        or not isinstance(x, (float, int))
        or not math.isfinite(x)
        or x <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(x)


def _require(values, expected):
    for key, value in expected.items():
        if values.get(key, value) != value:
            raise ValueError(f"Expected {key}={value!r}, received {values[key]!r}")


@dataclass(frozen=True)
class Frame:
    metadata: dict
    block: int
    route: str
    mode: str
    dtype: str
    size: float
    alpha: float
    orientation: str
    weights: np.ndarray
    measured: np.ndarray

    @classmethod
    def parse(cls, request, *, paper=False):
        if not isinstance(request, dict) or not isinstance(
            request.get("metadata", {}), dict
        ):
            raise ValueError("Expected a reconstruction object with metadata")
        md = request.get("metadata", {})
        _require(
            request,
            {"method": "gn-difference", "max_iterations": 1, "mesh_dimension": 2},
        )
        _require(md, _LAYOUT)
        for name in (
            "lambda_eff_custom_enabled",
            "dynamic_kalman_enabled",
            "dynamic_kalman_reset",
            "dynamic_kalman_innovation_candidate",
        ):
            if name in md and not isinstance(md[name], bool):
                raise ValueError(f"{name} must be a boolean")
        route = md.get(
            "simulation_inverse_route", md.get("difference_preset", "noser_rm")
        )
        if route not in PRESETS:
            raise ValueError(f"Unsupported physics route: {route}")
        _require(
            md,
            {
                "rm_regularization": route.removesuffix("_rm"),
                "difference_preset": route,
            },
        )
        size = positive(
            md.get("mesh_size", request.get("mesh_refinement", DEFAULT_SIZE)),
            "mesh_size",
        )
        _require(request, {"mesh_refinement": size})
        alpha = 0.01 if paper and route == "noser_rm" else PRESETS[route]
        if md.get("lambda_eff_custom_enabled", True):
            alpha = positive(
                md.get(
                    "lambda_eff",
                    md.get(
                        "difference_lambda", request.get("regularization_alpha", alpha)
                    ),
                ),
                "lambda_eff",
            )
        orientation = md.get("difference_orientation", "target_minus_reference")
        if orientation not in ("target_minus_reference", "reference_minus_target"):
            raise ValueError(f"Unsupported difference_orientation: {orientation}")
        modes = {
            "amplitude_only": "real",
            "signed_real": "real",
            "complex_admittance": "complex",
        }
        mode = md.get(
            "eit_value_mode",
            "complex_admittance"
            if request.get("use_part") == "complex"
            else "amplitude_only",
        )
        if mode not in modes:
            raise ValueError(f"Unsupported eit_value_mode: {mode}")
        _require(request, {"use_part": modes[mode]})
        complex_input = modes[mode] == "complex"
        dtype = md.get("rm_dtype", "complex128" if complex_input else "float64")
        if dtype not in (
            ("complex64", "complex128") if complex_input else ("float64",)
        ):
            raise ValueError(f"Incompatible input and RM precision: {mode}, {dtype}")

        def read(name):
            record = request[name]
            value = vector(record["real"], f"{name}.real")
            if complex_input:
                value = value + 1j * vector(record["imag"], f"{name}.imag")
            elif "imag" in record and np.any(vector(record["imag"], f"{name}.imag")):
                raise ValueError(
                    "Scalar input must not discard a nonzero imaginary component"
                )
            return value

        weights = vector(
            md.get(
                "measurement_weights", request.get("measurement_weight", np.ones(208))
            ),
            "measurement weights",
        )
        if "measurement_weight" in request and not np.array_equal(
            weights, vector(request["measurement_weight"], "measurement_weight")
        ):
            raise ValueError(
                "Conflicting measurement weights at top level and in metadata"
            )
        if np.any((weights < 0) | (weights > 1)) or not np.any(weights):
            raise ValueError(
                "Weights must be in [0,1] with at least one active channel"
            )
        d = read("target_frame") - read("reference_frame")
        if orientation == "reference_minus_target":
            d = -d
        block = md.get("block_number", request["target_frame"].get("frame_index", 0))
        if type(block) is not int or block < 0:
            raise ValueError("Invalid block number")
        _require(request["target_frame"], {"frame_index": block})
        if not np.isfinite(d).all():
            raise ValueError("Non-finite voltage difference")
        return cls(md, block, route, mode, dtype, size, alpha, orientation, weights, d)
