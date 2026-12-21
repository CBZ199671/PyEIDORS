"""PyEIDORS. Load the classic FEniCS stack only when it is requested."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core_system import EITSystem

__version__ = "1.5.0"
__author__ = "BingZhou Chen"
_API_NAMES = (
    "Solver2D",
    "Solver3D",
    "Pseudo3D",
    "Image",
    "LayeredImage",
    "forward_2d",
    "reconstruct_2d",
    "reconstruct_pseudo3d",
    "interpolate_pseudo3d",
    "reconstruct_3d",
)
__all__ = ["EITSystem", "check_environment", "__version__", *_API_NAMES]


def __getattr__(name):
    if name in _API_NAMES:
        value = getattr(import_module(".api", __name__), name)
        globals()[name] = value
        return value
    if name == "EITSystem":
        from .core_system import EITSystem

        globals()[name] = EITSystem
        return EITSystem
    raise AttributeError(name)


def check_environment():
    """Check optional classic dependencies without coupling workers to CUDA."""
    info = {"cuda_available": False}
    for name in ("fenics", "torch", "cuqi"):
        try:
            module = import_module(name)
        except ImportError:
            info[f"{name}_available"] = False
            continue
        info[f"{name}_available"] = True
        if name == "torch":
            info["torch_version"] = module.__version__
            info["cuda_available"] = module.cuda.is_available()
            info["cuda_device_count"] = (
                module.cuda.device_count() if info["cuda_available"] else 0
            )
    return info
