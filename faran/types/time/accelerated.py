from typing import overload
from dataclasses import dataclass

from faran.types.array import Array
from faran.types.pytrees import pytree
from faran.types.time.common import Time

from jaxtyping import Array as JaxArray, Float, Int, Scalar

import jax.numpy as jnp


@pytree
@dataclass(frozen=True)
class JaxTime(Time):
    """Time steps for JAX components. All members also work inside compiled functions."""

    _step_size: float = pytree.static_field()

    @staticmethod
    def create(*, step_size: float) -> "JaxTime":
        """Creates time steps of the duration `step_size`, in s, which must be positive."""
        assert step_size > 0.0, (
            f"The time step size must be positive, found {step_size}."
        )

        return JaxTime(step_size)

    @property
    def step_size(self) -> float:
        return self._step_size

    @property
    def step_size_array(self) -> Scalar:
        """The duration of a time step as a JAX scalar, in s."""
        return jnp.asarray(self._step_size)

    @overload
    def at(self, steps: int) -> float: ...

    @overload
    def at(self, steps: Int[Array, "*S"]) -> Float[Array, "*S"]: ...

    @overload
    def at(self, steps: Int[JaxArray, "*S"]) -> Float[JaxArray, "*S"]:
        """Returns the time from step 0 to each step in `steps`, in s, as a JAX array
        of the shape of `steps`."""
        ...

    def at(
        self, steps: int | Int[Array, "*S"] | Int[JaxArray, "*S"]
    ) -> float | Float[Array, "*S"] | Float[JaxArray, "*S"]:
        return steps * self._step_size
