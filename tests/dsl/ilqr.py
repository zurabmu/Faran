from typing import Callable, Sequence

from faran.types import Array, NumPyIlqrDerivatives, NumPyIlqrStepSizeSelection

from jaxtyping import Float

import numpy as np
from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran.types import JaxIlqrDerivatives, JaxIlqrStepSizeSelection
    from jaxtyping import Array as JaxArray, Bool
    from jax import debug
    import jax.numpy as jnp

type Values = (
    Sequence[float] | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]
)


class numpy:
    @staticmethod
    def scalar(value: float) -> float:
        return value

    @staticmethod
    def array(values: Values) -> Float[Array, "..."]:
        return np.asarray(values, dtype=float)

    @staticmethod
    def boolean(value: bool) -> bool:
        return value

    @staticmethod
    def derivatives(**values: Values) -> NumPyIlqrDerivatives:
        return NumPyIlqrDerivatives(
            **{name: numpy.array(value) for name, value in values.items()}
        )

    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> NumPyIlqrStepSizeSelection:
        return NumPyIlqrStepSizeSelection(step_size=step_size, accepted=accepted)

    @staticmethod
    def call_during_step[T](function: Callable[[T], None], value: T) -> None:
        function(value)


class jax:
    @staticmethod
    def scalar(value: float) -> "Float[JaxArray, '']":
        return jnp.asarray(value)

    @staticmethod
    def array(values: Values) -> "Float[JaxArray, '...']":
        return jnp.asarray(values, dtype=float)

    @staticmethod
    def boolean(value: bool) -> "Bool[JaxArray, '']":
        return jnp.asarray(value)

    @staticmethod
    def derivatives(**values: Values) -> "JaxIlqrDerivatives":
        return JaxIlqrDerivatives(
            **{name: jax.array(value) for name, value in values.items()}
        )

    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> "JaxIlqrStepSizeSelection":
        return JaxIlqrStepSizeSelection(
            step_size=jnp.asarray(step_size), accepted=jnp.asarray(accepted)
        )

    @staticmethod
    def call_during_step[T](function: Callable[[T], None], value: T) -> None:
        # NOTE: The JAX planner step is compiled and calls some components inside
        # loops, where only a callback can run Python code while the step runs.
        debug.callback(function, value)
