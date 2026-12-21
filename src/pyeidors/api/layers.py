"""Two-plane display operator. No assumed axial voltages."""

from __future__ import annotations

from numbers import Integral
import numpy as np
from numpy.typing import ArrayLike

from ..eithost.kriging import Interpolator
from .fields import Image, LayeredImage


class Pseudo3D:
    """Cache geometry and plans. Stable defaults match EitHost (3 sites).

    Use neighbors=8 for stabilized wider patches. interpolation_mode="archive"
    reproduces the original 8-site reference, including its numerical artifacts.
    """

    def __init__(
        self,
        *,
        neighbors: int | None = None,
        interpolation_mode: str = "stable",
        axial_range: float = 1.0,
        spatial_range: float = 2.5,
    ):
        self._backend = Interpolator.from_mode(interpolation_mode)
        self.neighbors = neighbors
        self.axial_range = axial_range
        self.spatial_range = spatial_range

    def interpolate(
        self,
        nodes: ArrayLike,
        cells: ArrayLike,
        values: ArrayLike,
        *,
        source_z: ArrayLike = (-1.0, 1.0),
        layers: int = 5,
        display_z: ArrayLike | None = None,
        quality: ArrayLike = (1.0, 1.0),
    ) -> LayeredImage:
        """Interpolate two real cell fields, shape (2, n_triangles).

        Pass `display_z` for irregular slices in place of the uniform layer count.
        Coordinates and heights must use consistent units. Quality is in [0,1].
        """
        if any(
            np.iscomplexobj(a)
            for a in (nodes, cells, values, source_z, display_z, quality)
        ):
            raise ValueError(
                "Use a real component or magnitude for pseudo-3D interpolation"
            )
        xy, tri = np.asarray(nodes, dtype=float), np.asarray(cells)
        if xy.ndim != 2 or xy.shape[1] != 2 or tri.ndim != 2 or tri.shape[1] != 3:
            raise ValueError("Expected 2D node coordinates and triangular cells")
        z = np.asarray(source_z, dtype=float)
        if z.shape != (2,):
            raise ValueError("source_z must contain the lower and upper heights")
        if display_z is None:
            if not isinstance(layers, Integral) or not 2 <= layers <= 129:
                raise ValueError("layers must be an integer in [2,129]")
            out = np.linspace(*z, int(layers))
        else:
            out = np.asarray(display_z, dtype=float)
        volume = self._backend.interpolate(
            xy,
            tri,
            values,
            z,
            out,
            quality,
            axial_range_factor=self.axial_range,
            spatial_range_factor=self.spatial_range,
            neighborhood_size=self.neighbors,
        )
        return LayeredImage(
            xy.copy(),
            tri.astype(np.int32, copy=True),
            out.copy(),
            volume.display_layer_values,
            volume.relative_variance,
            {**volume.metadata, "quantity": "input_field"},
        )

    def reconstruct(
        self,
        lower: Image,
        upper: Image,
        *,
        field: str = "conductivity",
        quality: ArrayLike | None = None,
        **kwargs,
    ) -> LayeredImage:
        """Combine two registered 2D results. Use field='change' for delta sigma."""
        if field not in ("conductivity", "change"):
            raise ValueError("field must be 'conductivity' or 'change'")
        if not isinstance(lower, Image) or not isinstance(upper, Image):
            raise TypeError("Expected two Image objects. Use interpolate() for arrays")
        if (
            lower.dimension != 2
            or upper.dimension != 2
            or not np.array_equal(lower.cells, upper.cells)
            or not np.array_equal(lower.nodes, upper.nodes)
            or any(
                lower.metadata.get(name) != upper.metadata.get(name)
                for name in (
                    "model",
                    "eit_value_mode",
                    "background_conductivity",
                    "difference_orientation",
                )
            )
        ):
            raise ValueError(
                "The two images must share the same ordered 2D mesh, mode, orientation and background"
            )
        if quality is None:
            if lower.quality is None or upper.quality is None:
                raise ValueError(
                    "Provide two real fields and quality values with interpolate()"
                )
            quality = (lower.quality, upper.quality)
        values = np.stack([getattr(img, field) for img in (lower, upper)])
        result = self.interpolate(
            lower.nodes, lower.cells, values, quality=quality, **kwargs
        )
        result.metadata.update(
            quantity=field,
            source_blocks=[i.metadata.get("block_number") for i in (lower, upper)],
        )
        return result


def reconstruct_pseudo3d(
    lower: Image,
    upper: Image,
    *,
    neighbors: int | None = None,
    interpolation_mode: str = "stable",
    axial_range: float = 1.0,
    spatial_range: float = 2.5,
    **kwargs,
) -> LayeredImage:
    """Make a display from two reconstructed planes. Reuse Pseudo3D for streaming."""
    return Pseudo3D(
        neighbors=neighbors,
        interpolation_mode=interpolation_mode,
        axial_range=axial_range,
        spatial_range=spatial_range,
    ).reconstruct(lower, upper, **kwargs)


def interpolate_pseudo3d(
    nodes: ArrayLike,
    cells: ArrayLike,
    values: ArrayLike,
    *,
    neighbors: int | None = None,
    interpolation_mode: str = "stable",
    axial_range: float = 1.0,
    spatial_range: float = 2.5,
    **kwargs,
) -> LayeredImage:
    """Make a display from real cell arrays of shape (2, n_triangles)."""
    return Pseudo3D(
        neighbors=neighbors,
        interpolation_mode=interpolation_mode,
        axial_range=axial_range,
        spatial_range=spatial_range,
    ).interpolate(nodes, cells, values, **kwargs)
