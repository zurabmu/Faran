try:
    from beartype import beartype  # pyright: ignore[reportMissingImports]

    typechecker = beartype
except ImportError:
    typechecker = None

from typing import Protocol, runtime_checkable

from numpy.typing import NDArray
from jaxtyping import jaxtyped as jaxtyping_jaxtyped

import numpy as np

type Array = NDArray
type DataType = np.dtype


@runtime_checkable
class ArrayConvertible(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Array:
        """Returns the object as an array, with the data type `dtype` unless `dtype` is `None`."""
        ...


@runtime_checkable
class HasShape(Protocol):
    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array."""
        ...


jaxtyped = jaxtyping_jaxtyped(typechecker=typechecker)
"""Decorates a function or a dataclass with `jaxtyping.jaxtyped`. The shapes and types are
checked with beartype when beartype is installed, and are not checked otherwise."""
