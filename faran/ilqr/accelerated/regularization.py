from typing import Final, NamedTuple

from jaxtyping import Array as JaxArray, Bool, Float

import jax.numpy as jnp

MINIMUM: Final = 1e-6
MAXIMUM: Final = 1e10
FACTOR: Final = 2.0


class Regularization(NamedTuple):
    value: Float[JaxArray, ""]
    change: Float[JaxArray, ""]

    @staticmethod
    def none() -> "Regularization":
        return Regularization(value=jnp.asarray(0.0), change=jnp.asarray(1.0))

    def increased(self) -> "Regularization":
        change = jnp.maximum(FACTOR, self.change * FACTOR)

        return Regularization(
            value=jnp.maximum(MINIMUM, self.value * change), change=change
        )

    def decreased(self) -> "Regularization":
        change = jnp.minimum(1.0 / FACTOR, self.change / FACTOR)
        value = self.value * change

        return Regularization(
            value=jnp.where(value > MINIMUM, value, 0.0), change=change
        )

    @property
    def exceeded(self) -> Bool[JaxArray, ""]:
        return self.value > MAXIMUM
