from typing import Sequence

from faran.types import Array, NumPyIlqrStepSizeSelection

from numtypes import Shape
from jaxtyping import Float

import numtypes
from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran.types import JaxIlqrStepSizeSelection
    from jaxtyping import Array as JaxArray, Bool
    import jax.numpy as jnp

type Values = (
    Sequence[float] | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]
)


class numpy:
    @staticmethod
    def scalar(value: float) -> float:
        return value

    @staticmethod
    def array(values: Values, *, shape: Shape) -> Float[Array, "..."]:
        return numtypes.array(values, shape=shape)

    @staticmethod
    def boolean(value: bool) -> bool:
        return value

    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> NumPyIlqrStepSizeSelection:
        return NumPyIlqrStepSizeSelection(step_size=step_size, accepted=accepted)


class jax:
    @staticmethod
    def scalar(value: float) -> "Float[JaxArray, '']":
        return jnp.asarray(value)

    @staticmethod
    def array(values: Values, *, shape: Shape) -> "Float[JaxArray, '...']":
        return jnp.asarray(numtypes.array(values, shape=shape))

    @staticmethod
    def boolean(value: bool) -> "Bool[JaxArray, '']":
        return jnp.asarray(value)

    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> "JaxIlqrStepSizeSelection":
        return JaxIlqrStepSizeSelection(
            step_size=jnp.asarray(step_size), accepted=jnp.asarray(accepted)
        )
