from dataclasses import dataclass

from faran.types import (
    JaxStateBatch,
    JaxControlInputBatch,
    JaxCosts,
    JaxCostFunction,
    JaxTransitionModel,
    JaxStateBatchCreator,
    JaxControlInputBatchCreator,
    JaxIlqrDerivatives,
    JaxIlqrDerivativeProvider,
)
from faran.ilqr.accelerated.problem import Problem, StatesAndInputs

from jaxtyping import Array as JaxArray, Float, Int, Scalar

import jax
import jax.numpy as jnp


@dataclass(kw_only=True, frozen=True)
class JaxAutomaticDifferentiation[
    StateBatchT: JaxStateBatch,
    InputBatchT: JaxControlInputBatch,
](JaxIlqrDerivativeProvider):
    """Computes the derivatives of the transition function of a model and of a cost
    function with automatic differentiation in JAX. The derivatives with respect to a
    control input that the model clips are zero."""

    model: JaxTransitionModel[StateBatchT, InputBatchT]
    cost_function: JaxCostFunction[InputBatchT, StateBatchT, JaxCosts]
    to_states: JaxStateBatchCreator[StateBatchT]
    to_inputs: JaxControlInputBatchCreator[InputBatchT]

    @staticmethod
    def create[SB: JaxStateBatch, IB: JaxControlInputBatch](
        *,
        model: JaxTransitionModel[SB, IB],
        cost_function: JaxCostFunction[IB, SB, JaxCosts],
        to_states: JaxStateBatchCreator[SB],
        to_inputs: JaxControlInputBatchCreator[IB],
    ) -> "JaxAutomaticDifferentiation[SB, IB]":
        """Creates a provider of the derivatives of `model` and `cost_function`.

        Args:
            to_states: Creates the state batches that the model and the cost function
                take.
            to_inputs: Creates the control input batches that the model and the cost
                function take.
        """
        return JaxAutomaticDifferentiation(
            model=model,
            cost_function=cost_function,
            to_states=to_states,
            to_inputs=to_inputs,
        )

    def __call__(
        self,
        *,
        initial_state: Float[JaxArray, " D_x"],
        states: Float[JaxArray, "T D_x"],
        inputs: Float[JaxArray, "T D_u"],
    ) -> JaxIlqrDerivatives:
        problem = Problem(
            transition=self.model.transition(horizon=inputs.shape[0]),
            cost_function=self.cost_function,
            to_states=self.to_states,
            to_inputs=self.to_inputs,
        )
        transition_states, transition_inputs = transition_jacobians(
            problem,
            previous_states=jnp.concatenate([initial_state[None], states[:-1]]),
            inputs=inputs,
        )
        cost_states, cost_inputs, cost_states_states, cost_inputs_inputs = (
            cost_derivatives(problem, states=states, inputs=inputs)
        )

        return JaxIlqrDerivatives(
            transition_states=transition_states,
            transition_inputs=transition_inputs,
            cost_states=cost_states,
            cost_inputs=cost_inputs,
            cost_states_states=cost_states_states,
            cost_inputs_inputs=cost_inputs_inputs,
        )


def transition_jacobians(
    problem: Problem,
    *,
    previous_states: Float[JaxArray, "T D_x"],
    inputs: Float[JaxArray, "T D_u"],
) -> tuple[Float[JaxArray, "T D_x D_x"], Float[JaxArray, "T D_x D_u"]]:
    def jacobians(
        state: Float[JaxArray, " D_x"],
        input: Float[JaxArray, " D_u"],
        time_step: Int[JaxArray, ""],
    ) -> tuple[Float[JaxArray, "D_x D_x"], Float[JaxArray, "D_x D_u"]]:
        def advanced(
            state: Float[JaxArray, " D_x"], input: Float[JaxArray, " D_u"]
        ) -> Float[JaxArray, " D_x"]:
            return problem.advanced(
                state[:, None], input[:, None], time_step=time_step
            )[:, 0]

        return jax.jacfwd(advanced, argnums=(0, 1))(state, input)

    return jax.vmap(jacobians)(previous_states, inputs, jnp.arange(inputs.shape[0]))


def cost_derivatives(
    problem: Problem,
    *,
    states: Float[JaxArray, "T D_x"],
    inputs: Float[JaxArray, "T D_u"],
) -> tuple[
    Float[JaxArray, "T D_x"],
    Float[JaxArray, "T D_u"],
    Float[JaxArray, "T D_x D_x"],
    Float[JaxArray, "T D_u D_u"],
]:
    def total_cost(
        states: Float[JaxArray, "T D_x"], inputs: Float[JaxArray, "T D_u"]
    ) -> Scalar:
        return problem.costs(
            StatesAndInputs(states[..., None], inputs[..., None])
        ).sum()

    steps = jnp.arange(inputs.shape[0])
    cost_states, cost_inputs = jax.grad(total_cost, argnums=(0, 1))(states, inputs)
    (cost_states_states, _), (_, cost_inputs_inputs) = jax.hessian(
        total_cost, argnums=(0, 1)
    )(states, inputs)

    return (
        cost_states,
        cost_inputs,
        cost_states_states[steps, :, steps, :],
        cost_inputs_inputs[steps, :, steps, :],
    )
