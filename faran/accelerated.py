from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp


class differentiable:
    @staticmethod
    def sqrt(value: Float[JaxArray, "*S"]) -> Float[JaxArray, "*S"]:
        positive = value > 0.0

        # JAX differentiates both branches of jnp.where, so zero is replaced with 1
        # before the square root is computed.
        return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)
