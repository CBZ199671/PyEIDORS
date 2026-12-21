"""Public EitHost operators. The Docker relay itself needs only the standard library."""

__all__ = ["Reconstructor", "Interpolator"]


def __getattr__(name):
    if name == "Reconstructor":
        from .inverse import Reconstructor

        return Reconstructor
    if name == "Interpolator":
        from .kriging import Interpolator

        return Interpolator
    raise AttributeError(name)
