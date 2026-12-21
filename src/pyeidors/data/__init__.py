"""PyEIDORS data structures and optional FEniCS phantom generation."""

from .structures import PatternConfig, EITData, EITImage, MeshConfig, ElectrodePosition

__all__ = [
    "PatternConfig",
    "EITData",
    "EITImage",
    "MeshConfig",
    "ElectrodePosition",
    "create_synthetic_data",
    "create_custom_phantom",
    "MeasurementDataset",
]


def __getattr__(name):
    if name == "MeasurementDataset":
        from .measurement_dataset import MeasurementDataset

        return MeasurementDataset
    if name in {"create_synthetic_data", "create_custom_phantom"}:
        from . import synthetic_data

        return getattr(synthetic_data, name)
    raise AttributeError(name)
