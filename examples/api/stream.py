"""Small streaming example. Replace the three input arrays with demodulated data."""

from pathlib import Path

import h5py
import numpy as np

from pyeidors.api import Solver2D

CASE = Path(__file__).resolve().parents[1] / "eithost/case/paper_inputs.h5"


def main():
    with h5py.File(CASE, "r") as data:
        group = data["lower"]
        reference = group["reference"][:]
        targets = group["target"][:6]
        weights = group["weights"][:6]
        blocks = group["block"][:6]

    solver = Solver2D(kalman="fast_image", process_noise=0.05)
    for block, target, weight in zip(blocks, targets, weights):
        image = solver.reconstruct(
            reference, target, weights=weight, stream="lower", block=int(block)
        )
        print(int(block), image.metadata["dynamic_kalman_update_count"])

    # A different reference or a new run needs its own state.
    solver.reset("lower")
    batch = solver.reconstruct_sequence(
        reference, targets, weights=weights, blocks=blocks, stream="lower"
    )
    np.testing.assert_allclose(image.change, batch.change, rtol=0, atol=1e-10)
    image.save("results/api-stream/last.h5")
    print("PASS: streamed and batched images agree after six updates")


if __name__ == "__main__":
    main()
