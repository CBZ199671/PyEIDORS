"""Recompute the measured planes and display, with no EitHost or Docker process."""

from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np

from pyeidors.api import Solver2D, reconstruct_pseudo3d

CASE = Path(__file__).resolve().parents[1] / "eithost/case"


def solve(*, interpolation_mode="stable"):
    solver = Solver2D(method="noser", alpha=0.01)
    planes = []
    with h5py.File(CASE / "paper_inputs.h5", "r") as data:
        for label in ("lower", "upper"):
            g = data[label]
            image = solver.reconstruct_sequence(
                g["reference"][:],
                g["target"][:],
                weights=g["weights"][:],
                blocks=g["block"][:],
                stream=label,
            )
            planes.append(image)
            print(label, image.metadata["dynamic_kalman_update_count"], "updates")
    volume = reconstruct_pseudo3d(
        *planes, layers=5, interpolation_mode=interpolation_mode
    )
    return planes, volume


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/api-measurements"))
    parser.add_argument(
        "--verify", action="store_true", help="Compare fields after computation"
    )
    parser.add_argument(
        "--archive-kriging",
        action="store_true",
        help="Export the historical eight-site interpolation instead of the stable display",
    )
    args = parser.parse_args()
    mode = "archive" if args.archive_kriging else "stable"
    planes, volume = solve(interpolation_mode=mode)
    print("Exporting", mode, "Kriging,", volume.metadata["neighborhood_size"], "sites")
    np.testing.assert_array_equal(
        volume.values[[0, -1]], [plane.conductivity for plane in planes]
    )
    np.testing.assert_array_equal(volume.relative_variance[[0, -1]], 0)
    for name, field in zip(("lower", "upper"), planes):
        field.save(args.output / (name + ".svg"))
        field.save(args.output / (name + ".h5"))
    for extension in ("svg", "h5", "vtu"):
        volume.save(args.output / ("layers." + extension))
    if args.verify:
        # The paper's intermediate planes used a different covariance.
        # Recompute them separately. Never copy reference cells into the export.
        historical = (
            volume
            if args.archive_kriging
            else reconstruct_pseudo3d(*planes, interpolation_mode="archive")
        )
        with h5py.File(CASE / "paper_reference.h5", "r") as reference:
            for prefix, image in zip(("lower/", "upper/"), planes):
                for key in ("raw_conductivity", "conductivity"):
                    expected = reference[prefix + key][:]
                    actual = getattr(image, key)
                    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                    print(prefix + key, "max error", np.abs(actual - expected).max())
            for key, actual in (
                ("values", historical.values),
                ("variance", historical.relative_variance),
                ("display_z", historical.z),
            ):
                expected = reference[key][:]
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                print(key, "max error", np.abs(actual - expected).max())
        print(
            "PASS: both measured 2D fields and the separate historical five-layer check"
        )
    print("Output", args.output.resolve())


if __name__ == "__main__":
    main()
