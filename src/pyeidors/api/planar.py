"""16-electrode adjacent measurements, static and streaming reconstruction."""

from __future__ import annotations

from numbers import Integral
from typing import Iterator

import numpy as np
from numpy.typing import ArrayLike

from ..eithost.cem import model
from ..eithost.inverse import Reconstructor
from ..eithost.mesh import disk
from ..eithost.operators import operator
from ..eithost.request import positive
from ._quality import image_quality, layer_quality
from .fields import Image


def _channels(data, name, *, complex_ok=False):
    array = np.asarray(data)
    if array.shape == (16, 13):
        array = array.reshape(208)
    if (
        array.shape != (208,)
        or array.dtype.kind not in "iufc"
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be a finite (208,) or (16,13) numeric array")
    if np.iscomplexobj(array) and not complex_ok:
        raise ValueError(
            f"{name} is complex. Use mode='complex' or pass an explicit real component"
        )
    return np.asarray(array, dtype=np.complex128 if complex_ok else np.float64)


def _packet(a):
    result = {"real": a.real}
    if np.iscomplexobj(a):
        result["imag"] = a.imag
    return result


class Solver2D:
    """One serialized 2D solver. The default selects the ordered 2,650-cell model.

    Use mode='amplitude' for supplied magnitudes, 'signed' for signed voltages,
    or 'complex' for complex admittivity. Inputs must already be demodulated,
    in the corresponding normalized excitation scale. Do not pass raw ADC data.
    """

    def __init__(
        self,
        *,
        mesh: str = "eithost",
        mesh_size: float = 0.08,
        method: str = "noser",
        alpha: float | None = None,
        mode: str = "amplitude",
        precision: str | None = None,
        orientation: str = "target_minus_reference",
        kalman: str = "fast_image",
        process_noise: float | None = None,
        measurement_noise: float = 0.1,
    ):
        if mesh not in ("eithost", "v1"):
            raise ValueError("mesh must be 'eithost' or 'v1'")
        if method not in ("noser", "laplace", "curvature"):
            raise ValueError("method must be 'noser', 'laplace' or 'curvature'")
        modes = {
            "amplitude": "amplitude_only",
            "signed": "signed_real",
            "complex": "complex_admittance",
        }
        if mode not in modes:
            raise ValueError("mode must be 'amplitude', 'signed' or 'complex'")
        if orientation not in ("target_minus_reference", "reference_minus_target"):
            raise ValueError("Invalid voltage difference orientation")
        if kalman not in ("fast_image", "measurement", "auto"):
            raise ValueError("Choose 'fast_image', 'measurement' or 'auto' Kalman mode")
        self._paper = mesh == "eithost"
        self._size = positive(mesh_size, "mesh_size")
        self._mesh = disk(self._size, self._paper)
        self._solver = Reconstructor(paper=self._paper)
        self._refs: dict[str, np.ndarray] = {}
        self._complex = mode == "complex"
        precision = precision or ("complex128" if self._complex else "float64")
        if precision not in (
            ("complex64", "complex128") if self._complex else ("float64",)
        ):
            raise ValueError(
                "Use float64 for real voltages, complex64 or complex128 for phasors"
            )
        self._options = dict(
            mesh_size=self._size,
            simulation_inverse_route=method + "_rm",
            eit_value_mode=modes[mode],
            rm_dtype=precision,
            difference_orientation=orientation,
            dynamic_kalman_mode=kalman,
            dynamic_kalman_measurement_noise_relative_std=positive(
                measurement_noise, "measurement_noise"
            ),
        )
        if alpha is not None:
            self._options["lambda_eff"] = positive(alpha, "alpha")
        if process_noise is not None:
            self._options["dynamic_kalman_process_noise_relative_std"] = positive(
                process_noise, "process_noise"
            )

    @property
    def nodes(self) -> np.ndarray:
        """Normalized display coordinates (N,2)."""
        return self._mesh.nodes

    @property
    def cells(self) -> np.ndarray:
        return self._mesh.cells

    @property
    def channels(self) -> np.ndarray:
        """Rows of 0-based [drive+, drive-, measure+, measure-] electrode IDs."""
        m = model(self._size, self._paper)
        return np.column_stack(
            ((m.drive + 1) % 16, m.drive, m.measure, (m.measure + 1) % 16)
        )

    def forward(
        self, conductivity: ArrayLike = 1.0, *, contact: ArrayLike | None = None
    ) -> np.ndarray:
        """CEM forward voltage for a scalar conductivity or one value per triangle."""
        if not self._complex and (
            np.iscomplexobj(conductivity) or np.iscomplexobj(contact)
        ):
            raise ValueError("Use mode='complex' for complex conductivity or impedance")
        v, _ = model(self._size, self._paper).solve(conductivity, contact)
        return np.abs(v) if self._options["eit_value_mode"] == "amplitude_only" else v

    def jacobian(self, *, contact: bool = False) -> np.ndarray:
        """Derivative at unit conductivity, shape (208, cells) or (208,16) for contact."""
        op = operator(
            self._size,
            self._options["simulation_inverse_route"],
            self._options["eit_value_mode"] == "amplitude_only",
            self._options["rm_dtype"] == "complex64",
            self._paper,
        )
        return (op.contact if contact else op.jac).copy()

    def reset(self, stream: str | None = None) -> None:
        """Clear one series or all temporal state. Geometry and factorizations are kept."""
        if stream is None:
            self._refs.clear()
            self._solver.sessions.clear()
        else:
            self._refs.pop(stream, None)
            self._solver.sessions.pop((stream, stream), None)

    def reconstruct(
        self,
        reference: ArrayLike,
        target: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        stream: str | None = None,
        block: int | None = None,
        reset: bool = False,
    ) -> Image:
        """Reconstruct one frame. Supply a stream name to enable causal Kalman updates.

        Use independent stream names for different planes. Block numbers increase
        strictly within a stream. Start a new reference with reset=True.
        """
        ref = _channels(reference, "reference", complex_ok=self._complex)
        obs = _channels(target, "target", complex_ok=self._complex)
        metadata = self._options.copy()
        if weights is not None:
            metadata["measurement_weights"] = _channels(weights, "weights")
        if stream is not None:
            if not isinstance(stream, str) or not stream.strip():
                raise ValueError("A stream must have a non-empty name")
            prev = self._solver.sessions.get((stream, stream))
            if prev is None and len(self._solver.sessions) >= 32:
                raise ValueError(
                    "32 active streams. Reset an unused stream before creating another"
                )
            if (
                not reset
                and prev is not None
                and not np.array_equal(self._refs[stream], ref)
            ):
                raise ValueError(
                    "Reference changed within a stream. Pass reset=True or use a new stream"
                )
            if block is None:
                block = 0 if reset or prev is None else prev.block + 1
            metadata.update(
                set_label=stream,
                dynamic_kalman_enabled=True,
                dynamic_kalman_session_id=stream,
                dynamic_kalman_fingerprint="api-reference",
                dynamic_kalman_reset=reset,
            )
        elif reset:
            raise ValueError("reset=True requires a stream name")
        if block is not None:
            if isinstance(block, bool) or not isinstance(block, Integral) or block < 0:
                raise ValueError("block must be a nonnegative integer")
            metadata["block_number"] = int(block)
        result = self._solver.reconstruct(
            dict(
                reference_frame=_packet(ref),
                target_frame=_packet(obs),
                metadata=metadata,
            )
        )
        if stream is not None:
            self._refs[stream] = ref.copy()
        arrays = result.arrays
        info = result.metadata.copy()
        info.update(
            {
                key: value
                for key, value in arrays.items()
                if key.startswith("dynamic_kalman_")
            }
        )
        quality = None
        if not self._complex:
            if self._paper and self._options["eit_value_mode"] == "amplitude_only":
                score = image_quality(arrays)
                quality = layer_quality(arrays, score)
                info["image_quality_score"] = score
            else:
                error = np.linalg.norm(arrays["simulated"] - arrays["measured"])
                quality = float(
                    1 / (1 + error / max(np.linalg.norm(arrays["measured"]), 1e-12))
                )
        return Image(
            self.nodes,
            self.cells,
            arrays["conductivity"],
            arrays["conductivity_change"].copy(),
            arrays.get("raw_conductivity", arrays["conductivity"]),
            arrays["measured"],
            arrays["simulated"],
            quality,
            info,
        )

    def iter_sequence(
        self,
        reference: ArrayLike,
        targets: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        blocks: ArrayLike | None = None,
        stream: str = "default",
        reset: bool = True,
    ) -> Iterator[Image]:
        """Yield each update of an (F,208) or (F,16,13) sequence, committing frame by frame."""
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("Use a named stream for sequence reconstruction")
        frames = np.asarray(targets)
        if (
            frames.ndim not in (2, 3)
            or frames.shape[1:] not in ((208,), (16, 13))
            or not len(frames)
        ):
            raise ValueError("targets must be a nonempty (F,208) or (F,16,13) array")
        w = None if weights is None else np.asarray(weights)
        constant = w is None or w.shape in ((208,), (16, 13))
        if not constant and w.shape not in ((len(frames), 208), (len(frames), 16, 13)):
            raise ValueError("weights must be a channel vector or one vector per frame")
        numbers = None if blocks is None else np.asarray(blocks)
        if numbers is not None and (
            numbers.shape != (len(frames),)
            or numbers.dtype.kind not in "iu"
            or numbers[0] < 0
            or np.any(numbers[1:] <= numbers[:-1])
        ):
            raise ValueError(
                "blocks must contain a strictly increasing integer per frame"
            )
        for i, target in enumerate(frames):
            yield self.reconstruct(
                reference,
                target,
                weights=w if constant else w[i],
                stream=stream,
                block=None if numbers is None else int(numbers[i]),
                reset=reset and i == 0,
            )

    def reconstruct_sequence(
        self, reference: ArrayLike, targets: ArrayLike, **kwargs
    ) -> Image:
        """Return the final filtered frame. On failure restore the previous state."""
        sessions = self._solver.sessions.copy()
        refs = self._refs.copy()
        try:
            for image in self.iter_sequence(reference, targets, **kwargs):
                pass
            return image
        except Exception:
            self._solver.sessions = sessions
            self._refs = refs
            raise


def reconstruct_2d(
    reference: ArrayLike,
    target: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    **options,
) -> Image:
    """One static 2D difference image. Extra keywords configure Solver2D."""
    return Solver2D(**options).reconstruct(reference, target, weights=weights)


def forward_2d(
    conductivity: ArrayLike = 1.0, *, contact: ArrayLike | None = None, **options
) -> np.ndarray:
    """Forward model using the same 208-channel order as reconstruct_2d."""
    return Solver2D(**options).forward(conductivity, contact=contact)
