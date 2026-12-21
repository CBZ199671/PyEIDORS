"""Minimal synthetic 2D example and JSON for another language to consume."""

from pathlib import Path
import json
import numpy as np
from pyeidors.api import Solver2D, reconstruct_2d, reconstruct_pseudo3d


def main():
    out = Path("results/api-synthetic")
    s = Solver2D()
    points = s.nodes[s.cells].mean(axis=1)
    reference = s.forward()
    images = []
    for label, center in [("lower", (-0.27, 0.12)), ("upper", (0.18, -0.1))]:
        conductivity = 1.0 + 0.12 * (np.linalg.norm(points - center, axis=1) < 0.23)
        target = s.forward(conductivity)
        image = reconstruct_2d(reference, target)
        image.save(out / f"{label}.svg")
        images.append(image)
        request = {
            "kind": "2d",
            "reference": reference.tolist(),
            "target": target.tolist(),
        }
        (out / f"{label}.json").write_text(json.dumps(request), encoding="utf-8")
    volume = reconstruct_pseudo3d(*images, layers=5, field="change")
    volume.save(out / "layers.svg")
    volume.save(out / "layers.vtu")
    print("2D", images[0].change.shape, "pseudo-3D", volume.values.shape)
    print("Output", out.resolve())


if __name__ == "__main__":
    main()
