from dataclasses import dataclass, replace

from faran.types import pytree, IlqrRegularization

from jaxtyping import Array as JaxArray, Bool, Float

import jax.numpy as jnp


@pytree
@dataclass(frozen=True)
class JaxAdaptiveRegularization(IlqrRegularization):
    """A regularization μ that starts at zero. Each increase multiplies μ by a factor
    that grows with every consecutive increase. Decreases divide μ in the same way,
    and a decrease below the minimum sets μ to zero."""

    _value: Float[JaxArray, ""]
    _change: Float[JaxArray, ""]
    minimum: float = pytree.static_field()
    maximum: float = pytree.static_field()
    factor: float = pytree.static_field()

    @staticmethod
    def create(
        *, minimum: float = 1e-6, maximum: float = 1e10, factor: float = 2.0
    ) -> "JaxAdaptiveRegularization":
        """Creates a regularization schedule that starts at zero.

        Args:
            minimum: The value of μ after an increase from zero. A decrease below the
                minimum sets μ to zero.
            maximum: The upper bound of μ.
            factor: The smallest factor by which an increase or a decrease changes μ.
                The factor must be greater than 1.
        """
        assert 0.0 < minimum < maximum, (
            f"The minimum must be positive and below the maximum, found the minimum "
            f"{minimum} and the maximum {maximum}."
        )
        assert factor > 1.0, f"The factor must be greater than 1, found {factor}."

        return JaxAdaptiveRegularization(
            _value=jnp.asarray(0.0),
            _change=jnp.asarray(1.0),
            minimum=minimum,
            maximum=maximum,
            factor=factor,
        )

    def increased(self) -> "JaxAdaptiveRegularization":
        change = jnp.maximum(self.factor, self._change * self.factor)

        return replace(
            self,
            _value=jnp.maximum(self.minimum, self._value * change),
            _change=change,
        )

    def decreased(self) -> "JaxAdaptiveRegularization":
        change = jnp.minimum(1.0 / self.factor, self._change / self.factor)
        value = self._value * change

        return replace(
            self, _value=jnp.where(value > self.minimum, value, 0.0), _change=change
        )

    @property
    def value(self) -> Float[JaxArray, ""]:
        return self._value

    @property
    def exceeded(self) -> Bool[JaxArray, ""]:
        return self._value > self.maximum
