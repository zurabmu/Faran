from faran.types import NumPyIlqrStepSizeSelection

from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran.types import JaxIlqrStepSizeSelection
    import jax.numpy as jnp


class numpy:
    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> NumPyIlqrStepSizeSelection:
        return NumPyIlqrStepSizeSelection(step_size=step_size, accepted=accepted)


class jax:
    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> "JaxIlqrStepSizeSelection":
        return JaxIlqrStepSizeSelection(
            step_size=jnp.asarray(step_size), accepted=jnp.asarray(accepted)
        )
