"""Local JSON adapter for non-Python programs. No service or port required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import Image, Solver2D, Solver3D, reconstruct_pseudo3d, interpolate_pseudo3d


def _plane(solver, data, stream):
    if ("target" in data) == ("targets" in data):
        raise ValueError("Select one target or a history of targets")
    if "targets" in data:
        return solver.reconstruct_sequence(
            data["reference"],
            data["targets"],
            weights=data.get("weights"),
            blocks=data.get("blocks"),
            stream=stream,
        )
    return solver.reconstruct(
        data["reference"],
        data["target"],
        weights=data.get("weights"),
        block=data.get("block"),
    )


def solve(request):
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    kind = request["kind"]
    options = request.get("options", {})
    if kind == "3d":
        return Solver3D(**request["model"]).reconstruct(
            request["reference"],
            request["target"],
            weights=request.get("weights"),
            **options,
        )
    if kind == "interpolate":
        return interpolate_pseudo3d(
            request["nodes"], request["cells"], request["values"], **options
        )
    solver = Solver2D(**options)
    if kind == "2d":
        return _plane(solver, request, "plane")
    if kind == "pseudo3d":
        return reconstruct_pseudo3d(
            _plane(solver, request["lower"], "lower"),
            _plane(solver, request["upper"], "upper"),
            **request.get("display", {}),
        )
    raise ValueError("kind must be 2d, pseudo3d, interpolate or 3d")


def _encode(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported result type: {type(value)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default="-", help="UTF-8 request JSON. Default is stdin"
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Write .h5, .vtu or .svg. Default is JSON on stdout",
    )
    args = parser.parse_args()
    try:
        data = (
            sys.stdin.buffer.read()
            if args.input == "-"
            else Path(args.input).read_bytes()
        )
        result = solve(json.loads(data))
        if args.output == "-":
            print(
                json.dumps(
                    vars(result),
                    allow_nan=False,
                    default=_encode,
                    separators=(",", ":"),
                )
            )
        else:
            path = result.save(args.output)
            n = len(result.cells)
            print(
                json.dumps(
                    dict(
                        output=str(path),
                        cells=n,
                        layers=1 if isinstance(result, Image) else len(result.z),
                    )
                )
            )
    except (
        TypeError,
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
