"""Recompute the two published measurements through the actual worker codecs."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import os
import platform

import h5py
import numpy as np
import scipy

from pyeidors import __version__
from pyeidors.eithost.cem import model
from pyeidors.eithost.engine import Engine, REQUEST_SCHEMA
from pyeidors.eithost.mesh import DEFAULT_SIZE
from pyeidors.eithost.wire import encode
from archive_input import read_block, select_case, ticks, validate_pair
from export import write_outputs, write_single

HERE = Path(__file__).resolve().parent
PLANES = ("lower", "upper")


def inputs(case, plane, archive):
    info = case["planes"][plane]
    (ref, target, weights), stamp = read_block(case, plane, archive, HERE)
    request = {
        "reference_frame": {"real": ref.tolist(), "imag": [0.0] * 208},
        "target_frame": {
            "real": target.tolist(),
            "imag": [0.0] * 208,
            "frame_index": case["block"],
        },
        "measurement_weight": weights.tolist(),
        "regularization_alpha": 0.1,
        "use_part": "real",
        "method": "gn-difference",
        "mesh_dimension": 2,
        "mesh_refinement": DEFAULT_SIZE,
        "max_iterations": 1,
        "metadata": {
            "measurement_weights": weights.tolist(),
            "set_label": info["device"],
            "block_number": case["block"],
            "eit_value_mode": "amplitude_only",
            "simulation_inverse_route": "noser_rm",
            "difference_mode": "raw",
            "difference_orientation": "target_minus_reference",
            "measurement_weight_policy": "archived EitHost measurement weights",
            "lambda_eff_custom_enabled": True,
            "lambda_eff": 0.1,
            "dynamic_kalman_enabled": False,
        },
    }
    return request, stamp


def solve(engine, plane, request, output):
    payload = encode(request)
    result = engine.execute("reconstruct", payload)
    (output / f"{plane}.request.json").write_bytes(payload)
    (output / f"{plane}.result.h5").write_bytes(result)
    with h5py.File(BytesIO(result), "r") as f:
        delta, observed, fit = (
            f[k][:] for k in ("conductivity_change", "measured", "simulated")
        )
        field = f["conductivity"][:]
        index = json.loads(f.attrs["metadata_json"])
    control = dict(
        request,
        target_frame=dict(
            request["reference_frame"],
            frame_index=request["target_frame"]["frame_index"],
        ),
    )
    with h5py.File(BytesIO(engine.execute("reconstruct", encode(control))), "r") as f:
        zero = float(np.max(abs(f["conductivity_change"][:])))
    if zero > 1e-12:
        raise ValueError(f"{plane} zero-difference check failed")
    m = model(DEFAULT_SIZE)
    # Reassemble the CEM at the new conductivity for an independent fit check.
    predicted = np.abs(m.solve(field)[0]) - np.abs(m.baseline[0])
    w = np.sqrt(request["measurement_weight"])
    norm = np.linalg.norm(w * observed)
    ratio = np.linalg.norm(w * (observed - predicted)) / norm if norm > 0 else None
    relative = np.linalg.norm(observed - fit) / max(1e-12, np.linalg.norm(observed))
    # Same fallback as EitHost when no image-quality score or Kalman is present.
    quality = 1 / (1 + relative)
    summary = dict(
        min_delta=float(delta.min()),
        max_delta=float(delta.max()),
        nonlinear_weighted_residual_ratio=float(ratio) if ratio is not None else None,
        zero_control=zero,
        linear_residual_ratio=float(relative),
        layer_quality=float(quality),
        ordered_index_fingerprint=index["ordered_index_fingerprint"],
    )
    return field, delta, summary


def compose(engine, case, fields, quality, stamps, args):
    m = model(DEFAULT_SIZE, paper=engine.paper).mesh
    source_z = np.array([-args.height / 2, args.height / 2])
    display_z = np.linspace(*source_z, args.layers)
    skew = abs(ticks(stamps[1]) - ticks(stamps[0])) / 10_000
    req = BytesIO()
    with h5py.File(req, "w") as f:
        f.attrs["schema"] = REQUEST_SCHEMA
        f.attrs["parameter_entity"] = "cell"
        f.attrs["metadata_json"] = json.dumps(
            {
                "archive_doi": case.get("archive_doi"),
                "block_number": case["block"],
                "lower_run_id": case["planes"]["lower"]["run_id"],
                "upper_run_id": case["planes"]["upper"]["run_id"],
                "lower_acquired_at_utc": stamps[0],
                "upper_acquired_at_utc": stamps[1],
                "pair_skew_milliseconds": skew,
                "z_unit": "normalized_model_coordinate",
                "quality_policy": "image_quality_then_fit_and_dynamic_kalman_diagnostics_v1"
                if engine.paper
                else "one_over_one_plus_linear_relative_residual",
            }
        )
        f.attrs["config_json"] = json.dumps(
            {
                "axial_range_factor": args.axial_range_factor,
                "spatial_range_factor": 2.5,
                "neighborhood_size": args.neighbors,
                **({"interpolation_mode": "archive"} if args.archive_kriging else {}),
            }
        )
        f["node_coords"], f["cell_connectivity"] = m.nodes, m.cells
        f["source_z"], f["display_z"] = source_z, display_z
        f["layer_values"], f["layer_quality"] = fields, quality
    payload = req.getvalue()
    result = engine.execute("pseudo3d_kriging", payload)
    with h5py.File(BytesIO(result), "r") as f:
        mean, var = f["display_layer_values"][:], f["relative_variance"][:]
        meta = json.loads(f.attrs["metadata_json"])
    np.testing.assert_array_equal(mean[[0, -1]], fields)
    np.testing.assert_array_equal(var[[0, -1]], np.zeros_like(fields))
    if not (
        np.isfinite(mean).all()
        and np.isfinite(var).all()
        and np.all((var >= 0) & (var <= 1))
    ):
        raise ValueError("Invalid interpolated field or relative variance")
    if np.any(mean < fields.min()) or np.any(mean > fields.max()):
        raise ValueError("Overshoot outside measured range")
    (args.output / "pseudo3d.request.h5").write_bytes(payload)
    (args.output / "pseudo3d.result.h5").write_bytes(result)
    return mean - 1, var, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--archive", type=Path, help="Extracted EitHost Data directory containing runs/"
    )
    p.add_argument(
        "--block",
        type=int,
        help="Select a different absolute block within the supplied shard(s)",
    )
    p.add_argument(
        "--single", help="Relative derived shard path for one 2D reconstruction"
    )
    p.add_argument(
        "--lower", help="Lower time-division shard path relative to --archive"
    )
    p.add_argument(
        "--upper", help="Upper time-division shard path relative to --archive"
    )
    p.add_argument("--layers", type=int, choices=range(2, 10), default=5)
    p.add_argument("--height", type=float, default=2.0)
    p.add_argument("--axial-range-factor", type=float, default=1.0)
    p.add_argument("--neighbors", type=int, choices=(3, 8))
    p.add_argument(
        "--archive-kriging",
        action="store_true",
        help="Reproduce the historical eight-site interpolation on the paper mesh",
    )
    p.add_argument(
        "--paper",
        action="store_true",
        help="Use the paper mesh, complete history and captured verification fields",
    )
    p.add_argument("--plane", choices=PLANES)
    p.add_argument(
        "--no-reference",
        action="store_true",
        help="Disable comparison with archived images",
    )
    args = p.parse_args()
    if args.archive_kriging and (not args.paper or args.plane or args.neighbors == 3):
        p.error("--archive-kriging requires --paper with two planes and 8 neighbors")
    if args.neighbors is None:
        args.neighbors = 8 if args.archive_kriging else 3
    args.output.mkdir(parents=True, exist_ok=True)
    if args.paper:
        from paper import run

        return run(args, compose)
    if args.plane or args.no_reference:
        p.error("--plane and --no-reference require --paper")
    bundled = json.loads((HERE / "case/case.json").read_text(encoding="utf-8"))
    case = select_case(args, bundled)
    published = case is bundled
    planes = ("single",) if args.single else PLANES
    frames = [inputs(case, plane, args.archive) for plane in planes]
    if not args.single:
        validate_pair(case, published)
    engine = Engine()
    fields, changes, stamps, checks = [], [], [], {}
    for plane, (request, stamp) in zip(planes, frames):
        field, change, stats = solve(engine, plane, request, args.output)
        fields.append(field)
        changes.append(change)
        stamps.append(stamp)
        checks[plane] = stats
    mesh = model(DEFAULT_SIZE).mesh
    report = dict(
        pyeidors=__version__,
        runtime=os.getenv("PYEIDORS_RUNTIME_LABEL", "python-cpu"),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        h5py=h5py.__version__,
        case=case,
        input_source="archive" if args.archive else "bundled_excerpt",
        nodes=len(mesh.nodes),
        cells=len(mesh.cells),
        route="noser_rm",
        regularization_alpha=0.1,
        dynamic_kalman=False,
        planes=checks,
        reference_check=None,
    )
    if args.single:
        write_single(args.output, mesh, changes[0], report)
        status = f"one 2D field with {len(mesh.cells)} triangles"
    else:
        if (
            checks["lower"]["ordered_index_fingerprint"]
            != checks["upper"]["ordered_index_fingerprint"]
        ):
            raise ValueError("The two inverse meshes do not match")
        quality = [checks[name]["layer_quality"] for name in PLANES]
        mean, var, meta = compose(engine, case, np.stack(fields), quality, stamps, args)

        # No expected image is opened until both inverse solves and Kriging finish.
        if published:
            report["reference_check"] = "v1.1.0 fields, rtol=1e-6, atol=1e-9"
            with np.load(
                HERE / "case/v1_reference.npz", allow_pickle=False
            ) as expected:
                np.testing.assert_allclose(
                    mesh.xy, expected["nodes"], atol=1e-12, rtol=0
                )
                np.testing.assert_array_equal(mesh.cells, expected["triangles"])
                for name, delta in zip(PLANES, changes):
                    ref = expected[name + "_delta"]
                    np.testing.assert_allclose(delta, ref, atol=1e-9, rtol=1e-6)
                    err = checks[name]["max_abs_error_vs_v1"] = float(
                        np.max(abs(delta - ref))
                    )
                    print(f"{name}: max |delta - v1| = {err:.3g}")
        report.update(
            kriging=meta,
            mean_relative_variance=var.mean(axis=1).tolist(),
            exact_source_planes=True,
        )
        write_outputs(args.output, mesh, mean, var, report)
        status = f"{len(mean)} layers x {mean.shape[1]} cells, exact source planes, finite relative variance"
    (args.output / "report.json").write_bytes(
        json.dumps(report, allow_nan=False, indent=2).encode() + b"\n"
    )
    print(f"PASS: {status}.")


if __name__ == "__main__":
    main()
