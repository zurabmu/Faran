from typing import Callable, Sequence
from functools import partial

from faran.types import Array, NumPyIlqrDerivatives, NumPyIlqrStepSizeSelection

from jaxtyping import Float

import numpy as np
from needy import needs
from tests.dsl.optional import probe
from tests.dsl.stubs import BackendArray, IlqrDerivativesOfShape

with needs.modules(probe.jax):
    from faran.types import JaxIlqrDerivatives, JaxIlqrStepSizeSelection
    from jaxtyping import Array as JaxArray, Bool
    from jax import debug
    import jax.numpy as jnp


class numpy:
    @staticmethod
    def scalar(value: float) -> float:
        return value

    @staticmethod
    def array(
        values: Sequence[float] | Sequence[Sequence[float]],
    ) -> Float[Array, "..."]:
        return np.asarray(values, dtype=float)

    @staticmethod
    def derivatives(
        *, cost_inputs_inputs: float
    ) -> IlqrDerivativesOfShape[NumPyIlqrDerivatives]:
        return partial(
            derivatives_of,
            NumPyIlqrDerivatives,
            zeros=np.zeros,
            identity=np.eye,
            cost_inputs_inputs=cost_inputs_inputs,
        )

    @staticmethod
    def boolean(value: bool) -> bool:
        return value

    @staticmethod
    def step_size_selection(
        *, step_size: float, accepted: bool
    ) -> NumPyIlqrStepSizeSelection:
        return NumPyIlqrStepSizeSelection(step_size=step_size, accepted=accepted)

    @staticmethod
    def record(function: Callable[[], None]) -> None:
        function()


class jax:
    @staticmethod
    def scalar(value: float) -> "Float[JaxArray, '']":
        return jnp.asarray(value)

    @staticmethod
    def array(
        values: Sequence[float] | Sequence[Sequence[float]],
    ) -> "Float[JaxArray, '...']":
        return jnp.asarray(values, dtype=float)

    @staticmethod
    def derivatives(
        *, cost_inputs_inputs: float
    ) -> "IlqrDerivativesOfShape[JaxIlqrDerivatives]":
        return partial(
            derivatives_of,
            JaxIlqrDerivatives,
            zeros=jnp.zeros,
            identity=jnp.eye,
            cost_inputs_inputs=cost_inputs_inputs,
        )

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

    @staticmethod
    def record(function: Callable[[], None]) -> None:
        # NOTE: The JAX planner step is compiled, and a compiled function runs Python
        # code on each call only through a callback.
        debug.callback(function)


def derivatives_of[DerivativesT, ArrayT: BackendArray](
    create: Callable[..., DerivativesT],
    *,
    zeros: Callable[[tuple[int, ...]], ArrayT],
    identity: Callable[[int], ArrayT],
    horizon: int,
    state_dimension: int,
    input_dimension: int,
    cost_inputs_inputs: float,
) -> DerivativesT:
    return create(
        transition_states=zeros((horizon, state_dimension, state_dimension)),
        transition_inputs=zeros((horizon, state_dimension, input_dimension)),
        cost_states=zeros((horizon, state_dimension)),
        cost_inputs=zeros((horizon, input_dimension)),
        cost_states_states=zeros((horizon, state_dimension, state_dimension)),
        cost_inputs_inputs=zeros((horizon, 1, 1))
        + cost_inputs_inputs * identity(input_dimension),
    )
