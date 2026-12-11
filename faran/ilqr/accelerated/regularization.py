from dataclasses import dataclass, replace

from faran.types import pytree, JaxIlqrRegularization
from faran.ilqr.common import assert_valid_regularization_schedule

from jaxtyping import Array as JaxArray, Bool, Float

import jax
import jax.numpy as jnp


@pytree
@dataclass(frozen=True)
class JaxAdaptiveRegularization(JaxIlqrRegularization):
    """The regularization schedule of Tassa, Erez and Todorov (2012). μ starts at
    zero. Consecutive increases multiply μ by growing factors, and consecutive
    decreases divide μ by growing factors."""

    _value: Float[JaxArray, ""]
    _change: Float[JaxArray, ""]
    minimum: float = pytree.static_field()
    maximum: float = pytree.static_field()
    factor: float = pytree.static_field()

    @staticmethod
    def create(
        *, minimum: float = 1e-6, maximum: float = 1e10, factor: float = 2.0
    ) -> "JaxAdaptiveRegularization":
        """Creates the regularization schedule.

        Args:
            minimum: The value of μ after an increase from zero. A decrease below the
                minimum sets μ to zero.
            maximum: The upper bound of μ.
            factor: The smallest factor by which an increase or a decrease changes μ.
                The factor must be greater than 1.
        """
        assert_valid_regularization_schedule(
            minimum=minimum, maximum=maximum, factor=factor
        )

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

    def after_line_search(
        self,
        *,
        accepted: Bool[JaxArray, ""],
        actual_reduction: Float[JaxArray, ""],
        expected_reduction: Float[JaxArray, ""],
    ) -> "JaxAdaptiveRegularization":
        return jax.tree.map(
            lambda decreased, increased: jnp.where(accepted, decreased, increased),
            self._decreased(),
            self.increased(),
        )

    def _decreased(self) -> "JaxAdaptiveRegularization":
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
