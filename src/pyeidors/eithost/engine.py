"""Uncompressed PureHDF-compatible files for individual, offline and 2.5-D calls."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from time import perf_counter

import h5py
import numpy as np

from . import wire

REQUEST_SCHEMA = "pyeidors_pseudo3d_kriging_request_h5_v1"
VOLUME_SCHEMA = "pyeidors_pseudo3d_kriging_result_h5_v1"
FRAME_SCHEMA = "eit_app_reconstruction_result_h5_v1"
SEQUENCE_SCHEMA = "eit_app_reconstruction_sequence_result_h5_v1"


def _attribute(group, key):
    value = group.attrs[key]
    return value.decode("utf8") if isinstance(value, bytes) else str(value)


def _object(group, key):
    value = json.loads(_attribute(group, key))
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a JSON object")
    return value


def _write_frame(group, result, elapsed):
    group.attrs["schema"] = FRAME_SCHEMA
    group.attrs["metadata_json"] = wire.encode(result.metadata).decode()
    group.attrs["elapsed_seconds"] = elapsed
    for key, value in result.arrays.items():
        if isinstance(value, int):
            value = np.int32(value)
        group.create_dataset(key, data=value)


def _volume(engine, payload, out):
    from .kriging import Interpolator

    with h5py.File(BytesIO(payload), "r") as f:
        if _attribute(f, "schema") != REQUEST_SCHEMA:
            raise ValueError("Unsupported Kriging request schema")
        config = _object(f, "config_json")
        if config.keys() - {
            "axial_range_factor",
            "spatial_range_factor",
            "neighborhood_size",
            "interpolation_mode",
        }:
            raise ValueError("Unsupported interpolation settings")
        # The calibrated 2D mesh and temporal filter do not select the
        # legacy interpolation kernel. Old clients send no mode.
        mode = config.pop("interpolation_mode", "stable")
        if engine.interpolator is None or engine.interpolation_mode != mode:
            engine.interpolator = Interpolator.from_mode(mode)
            engine.interpolation_mode = mode
        arrays = {}
        for name in (
            "node_coords",
            "cell_connectivity",
            "layer_values",
            "source_z",
            "display_z",
            "layer_quality",
        ):
            if not isinstance(f.get(name, getlink=True), h5py.HardLink):
                raise ValueError(f"Missing or indirect dataset: {name}")
            ds = f[name]
            if ds.ndim not in (1, 2) or ds.size > 500_000 or ds.dtype.kind not in "fiu":
                raise ValueError(f"Invalid numeric dataset: {name}")
            arrays[name] = ds[...]
        result = engine.interpolator.interpolate(
            **arrays,
            **config,
            parameter_entity=_attribute(f, "parameter_entity"),
            metadata=_object(f, "metadata_json"),
        )
    out.attrs["schema"] = VOLUME_SCHEMA
    out.attrs["metadata_json"] = wire.encode(result.metadata).decode()
    out["display_layer_values"] = result.display_layer_values
    out["relative_variance"] = result.relative_variance


class Engine:
    capabilities = staticmethod(wire.capabilities)

    def __init__(self, *, paper=False):
        self.paper = paper
        self.solver = None
        self.interpolator = None
        self.interpolation_mode = None

    def execute(self, command, payload):
        # A dedicated pseudo worker never loads a CEM model or a temporal state.
        stream = BytesIO()
        if command == "pseudo3d_kriging":
            with h5py.File(stream, "w") as out:
                _volume(self, payload, out)
            return stream.getvalue()
        if command not in ("reconstruct", "reconstruct_sequence"):
            raise ValueError(f"Unsupported reconstruction command {command}")
        if self.solver is None:
            from .inverse import Reconstructor

            self.solver = Reconstructor(paper=self.paper)
        request = json.loads(payload)
        batch = command == "reconstruct_sequence"
        frames = request["requests"] if batch else [request]
        if not isinstance(frames, list) or not 1 <= len(frames) <= 64:
            raise ValueError("An offline sequence requires 1 to 64 requests")
        # Optional WSL relay attachment. The same verified artifact is shared by
        # all batch frames; never open a Windows path inside a Docker container.
        attached = {
            k: base64.b64decode(v, validate=True)
            for k, v in request.pop("_attached_meshes", {}).items()
        }
        previous = self.solver.sessions
        try:
            with h5py.File(stream, "w") as out:
                if batch:
                    out.attrs["schema"] = SEQUENCE_SCHEMA
                    out.attrs["frame_count"] = len(frames)
                for index, frame in enumerate(frames):
                    bound = frame.get("metadata", {}).get("eithost_bound_mesh")
                    if bound and bound.get("path") in attached:
                        bound["path"] = attached[bound["path"]]
                    start = perf_counter()
                    result = self.solver.reconstruct(frame)
                    group = out.create_group(f"frames/{index:06d}") if batch else out
                    _write_frame(group, result, perf_counter() - start)
            if stream.tell() > wire.LIMIT or stream.getbuffer().nbytes > wire.LIMIT:
                raise ValueError("Reconstruction sequence is larger than 256 MiB")
            return stream.getvalue()
        except Exception:
            # A rejected sequence must be safe to retry from the same reference.
            self.solver.sessions = previous
            raise

    def doctor(self, profile):
        import scipy

        complex_input = "complex" in profile
        precision = (
            ("complex64" if "64" in profile else "complex128")
            if complex_input
            else "float64"
        )
        zeros = [0.0] * 208
        request = dict(
            reference_frame=dict(real=zeros, imag=zeros),
            target_frame=dict(real=zeros, imag=zeros),
            use_part="complex" if complex_input else "real",
            metadata={"rm_dtype": precision},
        )
        data = self.execute("reconstruct", wire.encode(request))
        with h5py.File(BytesIO(data), "r") as f:
            if np.any(f["conductivity"][:] != 1) or f["conductivity"].dtype != np.dtype(
                precision
            ):
                raise RuntimeError("Zero control or output precision failed")
            return dict(
                **self.capabilities(),
                status="ok",
                profile=profile,
                numpy=np.__version__,
                scipy=scipy.__version__,
                h5py=h5py.__version__,
                model=json.loads(f.attrs["metadata_json"])["model"],
                nodes=len(f["node_coords"]),
                cells=len(f["cell_connectivity"]),
                zero_control=True,
            )

    def close(self):
        pass
