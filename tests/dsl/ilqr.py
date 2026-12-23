from faran.types import NumPyIlqrStepSizeSelection

from needy import needs
from tests.dsl.optional import probe

with needs.modules(probe.jax):
    from faran.types import JaxIlqrStepSizeSelection
    import jax.numpy as jnp


class numpy:
    @staticmethod
    def rejected_step_size() -> NumPyIlqrStepSizeSelection:
        return NumPyIlqrStepSizeSelection(step_size=1.0, accepted=False)


class jax:
    @staticmethod
    def rejected_step_size() -> "JaxIlqrStepSizeSelection":
        return JaxIlqrStepSizeSelection(
            step_size=jnp.asarray(1.0), accepted=jnp.asarray(False)
        )
