"""Recompute the archived EitHost example with measured inputs only."""

from __future__ import annotations

from io import BytesIO
import json
import os
import platform

import h5py
import numpy as np
import scipy

from pyeidors import __version__
from pyeidors.api._quality import image_quality, layer_quality
from pyeidors.eithost import Reconstructor
from pyeidors.eithost.engine import Engine
from pyeidors.eithost.mesh import disk
from pyeidors.eithost.wire import encode
from archive_input import validate_pair
from export import write_outputs, write_single
from paper_case import FINAL, PLANES, paper_case, read_history, verification_fields


def requests(history, descriptor):
    for i, block in enumerate(history["block"]):
        yield {
            "reference_frame": {"real": history["reference"].tolist()},
            "target_frame": {
                "real": history["target"][i].tolist(),
                "frame_index": int(block),
            },
            "metadata": {
                "set_label": descriptor["device"],
                "block_number": int(block),
                "frequency_hz": 9999.275207519531,
                "mesh_size": 0.08,
                "measurement_weights": history["weights"][i].tolist(),
                "simulation_inverse_route": "noser_rm",
                "lambda_eff": 0.01,
                "lambda_eff_custom_enabled": True,
                "eit_value_mode": "amplitude_only",
                "difference_orientation": "target_minus_reference",
                "dynamic_kalman_enabled": True,
                "dynamic_kalman_mode": "fast_image",
                "dynamic_kalman_session_id": descriptor["run_id"],
                "dynamic_kalman_fingerprint": f"reference-{descriptor['reference_epoch']}",
                "dynamic_kalman_reset": i == 0,
                "dynamic_kalman_process_noise_relative_std": 0.05,
                "dynamic_kalman_measurement_noise_relative_std": 0.1,
                "dynamic_kalman_initial_relative_std": 0.5,
                "dynamic_kalman_upstream_latency_frames": 2,
            },
        }


def reconstruct_history(engine, history, info, path):
    # Use one continuous session per plane. Serialize just the last result
    # through the normal EitHost worker, without a second update of this frame.
    progress = os.getenv("PYEIDORS_PROGRESS") == "1"
    for i, req in enumerate(requests(history, info)):
        if progress and (i % 24 == 0 or i + 1 == len(history["block"])):
            print(
                f"@progress {info['device']} {i + 1} {len(history['block'])}",
                flush=True,
            )
        if i + 1 < len(history["block"]):
            engine.solver.reconstruct(req)
        else:
            payload = engine.execute("reconstruct", encode(req))
    with h5py.File(BytesIO(payload), "r") as f:
        values = {k: d[()] for k, d in f.items()}
    path.write_bytes(payload)
    count = int(values["dynamic_kalman_update_count"])
    if count != len(history["block"]):
        raise ValueError("Kalman session lost updates")
    score = image_quality(values)
    q = layer_quality(values, score)
    stats = dict(
        first_block=info["first_block"],
        updates=count,
        gain_mean=float(values["dynamic_kalman_gain_mean"]),
        nis_per_dof=float(values["dynamic_kalman_nis_per_dof"]),
        image_quality_score=score,
        layer_quality=q,
        min_delta=float(values["conductivity_change"].min()),
        max_delta=float(values["conductivity_change"].max()),
        condition_number=float(values["weighted_system_condition_number"]),
    )
    return values, stats


def compare(values, expected, tol=1e-9):
    np.testing.assert_allclose(values, expected, atol=tol, rtol=0, equal_nan=False)
    return float(np.max(np.abs(values - expected)))


def run(args, compose):
    if args.single or args.upper or args.lower:
        raise ValueError(
            "Use --plane for the paper inputs. Custom shards use the regular archive example or Python operators."
        )
    block = FINAL if args.block is None else args.block
    planes = (args.plane,) if args.plane else PLANES
    case = paper_case(block)
    case["planes"] = {name: case["planes"][name] for name in planes}
    histories = {name: read_history(case, name, args.archive) for name in planes}
    if not args.plane:
        validate_pair(case, False)
    engine = Engine(paper=True)
    engine.solver = Reconstructor(paper=True)
    mesh = disk(paper=True)
    report = dict(
        pyeidors=__version__,
        runtime=os.getenv("PYEIDORS_RUNTIME_LABEL", "python-cpu"),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        h5py=h5py.__version__,
        case=case,
        input_source="archive" if args.archive else "bundled_history",
        nodes=len(mesh.nodes),
        cells=len(mesh.cells),
        mesh=mesh.index,
        route="weighted_noser_rm",
        regularization_alpha=0.01,
        dynamic_kalman="fast_image",
        planes={},
        reference_check="disabled",
    )
    if (
        block == FINAL
        and not args.plane
        and (args.layers, args.height, args.axial_range_factor) == (5, 2.0, 1.0)
    ):
        # ColorScaleCenter and ColorScaleRange in the paired archive metadata.
        # These only affect the HTML preview, never the operator or its inputs.
        report["display_scale"] = dict(
            center=0.9992588118760328,
            range=0.009992588118760328,
            source="EitHost paired display at cycle 549",
        )
    frames = {}
    for name in planes:
        values, stats = reconstruct_history(
            engine,
            histories[name],
            case["planes"][name],
            args.output / f"{name}.result.h5",
        )
        frames[name] = values
        report["planes"][name] = stats
        print(
            f"{name} {stats['first_block']}..{block}, {stats['updates']} updates, gain {stats['gain_mean']:.9f}, quality {stats['image_quality_score']:.9f}"
        )
    if not args.plane:
        fields = np.stack([frames[n]["conductivity"] for n in planes])
        quality = [report["planes"][n]["layer_quality"] for n in planes]
        stamps = [case["planes"][n]["acquired_at_utc"] for n in planes]
        mean, var, meta = compose(engine, case, fields, quality, stamps, args)
        print(
            "Kriging",
            meta["interpolation_mode"],
            "sites",
            meta["neighborhood_size"],
            "peak |weight|",
            meta["max_abs_weight"],
            "clipped",
            meta["guarded_values"],
        )
        report.update(
            kriging=meta,
            exact_source_planes=True,
            mean_relative_variance=var.mean(axis=1).tolist(),
        )

    # Only now may stored conductivity fields enter the process, for comparison.
    if block == FINAL and not args.no_reference:
        pair = (
            args.archive_kriging
            and not args.plane
            and (
                args.layers,
                args.height,
                args.neighbors,
                args.axial_range_factor,
            )
            == (5, 2.0, 8, 1.0)
        )
        expected = verification_fields(args.archive, planes, pair)
        report["reference_check"] = (
            "archived 2D and 2.5D" if pair else "archived 2D only"
        )
        for name in planes:
            errors = {}
            for key in (
                "raw_conductivity",
                "conductivity",
                "weighted_system_condition_number",
                "image_quality_score",
            ):
                actual = (
                    report["planes"][name][key]
                    if key == "image_quality_score"
                    else frames[name][key]
                )
                errors[key] = compare(actual, expected[name + "/" + key])
            report["planes"][name]["max_abs_error"] = errors
            print(
                f"{name} max error vs EitHost raw {errors['raw_conductivity']:.3g}, filtered {errors['conductivity']:.3g}"
            )
        if pair:
            np.testing.assert_array_equal(meta["display_z"], expected["display_z"])
            report["max_abs_error_volume"] = compare(mean + 1, expected["values"])
            report["max_abs_error_relative_variance"] = compare(
                var, expected["variance"], 1e-8
            )
            print(
                f"5-layer field max error {report['max_abs_error_volume']:.3g}, relative variance {report['max_abs_error_relative_variance']:.3g}"
            )
    if args.plane:
        write_single(
            args.output, mesh, frames[args.plane]["conductivity_change"], report
        )
    else:
        write_outputs(args.output, mesh, mean, var, report)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"PASS: 2,650 cells, reference check {report['reference_check']}.")
