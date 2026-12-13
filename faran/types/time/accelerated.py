from typing import overload
from dataclasses import dataclass

from faran.types.array import Array
from faran.types.pytrees import pytree
from faran.types.time.common import Time

from jaxtyping import Array as JaxArray, Float, Int, Scalar

import jax
import jax.numpy as jnp


@pytree
@dataclass(frozen=True)
class JaxTime(Time):
    """The time configuration of JAX components."""

    _step_size: Scalar

    @staticmethod
    def create(*, step_size: float) -> "JaxTime":
        """Creates a time configuration. `step_size` is the duration of a time
        step, in s, and must be positive."""
        assert step_size > 0.0, (
            f"The time step size must be positive, found {step_size}."
        )

        return JaxTime(jnp.asarray(step_size))

    @property
    def step_size(self) -> float:
        return float(self._step_size)

    @property
    def step_size_scalar(self) -> Scalar:
        """The duration of a time step as a JAX scalar, in s."""
        return self._step_size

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
        if isinstance(steps, jax.Array):
            return steps * self._step_size

        return steps * self.step_size
