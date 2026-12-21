"""Synthetic full 3D CEM example. The two measured planes are not used here."""

from pathlib import Path
import numpy as np
from pyeidors.api import Solver3D


def main():
    model = Solver3D.cylinder(electrodes_per_ring=8)
    xyz = model.centers
    # Real-valued spherical perturbation in the model's coordinate units.
    target_sigma = 1.0 + 0.1 * (
        np.linalg.norm(xyz - [0.48, 0.18, -0.39], axis=1) < 0.32
    )
    reference = model.forward()
    target = model.forward(target_sigma)
    image = model.reconstruct(reference, target, alpha=0.01)
    out = Path("results/api-3d")
    image.save(out / "reconstruction.vtu")
    image.save(out / "reconstruction.h5")
    np.savez(
        out / "model.npz",
        nodes=model.nodes,
        tetrahedra=model.cells,
        electrode_faces=model.electrode_faces,
        electrode_ids=model.electrode_ids,
        channels=model.channels,
        contact_impedance=model.contact_impedance,
        current=model.current,
        background=model.background,
    )
    residual = np.linalg.norm(image.measured - image.simulated) / np.linalg.norm(
        image.measured
    )
    print(len(model.channels), "channels", len(model.cells), "tetrahedra")
    print("Relative voltage residual", residual)
    print("Peak location", xyz[np.argmax(image.change)])
    print("Output", out.resolve())


if __name__ == "__main__":
    main()
