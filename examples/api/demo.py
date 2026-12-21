"""Run the public examples in a new directory and build a local interactive report."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import webbrowser

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def run(output, *args, stdin=None):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", *args],
        cwd=output,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
        input=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise SystemExit(f"Demo failed: {args[0]} (exit {result.returncode})")


def make_report(folder):
    results = folder / "results"
    with h5py.File(results / "api-3d/reconstruction.h5", "r") as data:
        nodes = data["node_coords"][:]
        cells = data["cell_connectivity"][:]
        change = data["conductivity_change"][:]
        measured = data["measured"][:]
        residual = np.linalg.norm(measured - data["simulated"][:]) / np.linalg.norm(
            measured
        )
    if not np.isfinite(residual) or residual > 0.02:
        raise RuntimeError("Unexpected voltage residual in the synthetic 3D example")
    with h5py.File(results / "api-cli.h5", "r") as data:
        if data["conductivity_change"].shape != (2650,):
            raise RuntimeError("Unexpected shape from the JSON CLI")
    with h5py.File(results / "api-measurements/layers.h5", "r") as data:
        shape = data["display_layer_values"].shape
        if shape != (5, 2650):
            raise RuntimeError("Expected a five-plane display")
    stats = {
        "measured_display_shape": list(shape),
        "measured_archive_atol": 1e-9,
        "display_interpolation": "stable",
        "archive_interpolation_checked_separately": True,
        "stream_updates": 6,
        "synthetic_3d_channels": int(measured.size),
        "synthetic_3d_cells": len(cells),
        "synthetic_3d_relative_voltage_residual": float(residual),
    }
    (folder / "summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Only synthetic geometry goes into the interactive section. Exact arrays stay in HDF5.
    from pyeidors.api import project_cells_to_nodes

    nodal = project_cells_to_nodes(nodes, cells, change)
    mesh = [nodes.round(9).tolist(), cells.tolist(), change.tolist(), nodal.tolist()]
    template = (HERE / "report.html").read_text(encoding="utf-8")
    page = template.replace(
        "/*MESH*/null", json.dumps(mesh, separators=(",", ":"), allow_nan=False)
    )
    page = page.replace("{{RESIDUAL}}", f"{residual:.3%}")
    page = page.replace("{{CELLS}}", str(len(cells))).replace(
        "{{CHANNELS}}", str(measured.size)
    )
    destination = folder / "index.html"
    destination.write_text(page, encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New folder. Must not already exist."
    )
    parser.add_argument("--open", action="store_true", help="Open the finished report")
    args = parser.parse_args()
    root = (
        args.output
        or Path("results") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    ).resolve()
    root.mkdir(parents=True, exist_ok=False)
    print("Output", root, flush=True)
    for n, (script, options) in enumerate(
        [
            ("measurements.py", ["--verify"]),
            ("stream.py", []),
            ("simulated_2d.py", []),
            ("volume_3d.py", []),
        ],
        start=1,
    ):
        print(f"@demo {n} {script}", flush=True)
        run(root, str(HERE / script), *options)
    print("@demo 5 JSON", flush=True)
    request = (root / "results/api-synthetic/lower.json").read_text(encoding="utf-8")
    run(root, "-m", "pyeidors.api", "--output", "results/api-cli.h5", stdin=request)
    report = make_report(root)
    print("PASS", report)
    if args.open:
        webbrowser.open(report.as_uri())


if __name__ == "__main__":
    main()
