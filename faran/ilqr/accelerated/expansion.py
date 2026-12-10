from typing import NamedTuple

from faran.ilqr.accelerated.problem import Problem, Rollouts, Trajectory

from jaxtyping import Array as JaxArray, Float, Int, Scalar

import jax
import jax.numpy as jnp


class CostExpansion(NamedTuple):
    x: Float[JaxArray, "T D_x"]
    u: Float[JaxArray, "T D_u"]
    xx: Float[JaxArray, "T D_x D_x"]
    uu: Float[JaxArray, "T D_u D_u"]
    ux: Float[JaxArray, "T D_u D_x"]
    final_x: Float[JaxArray, " D_x"]
    final_xx: Float[JaxArray, "D_x D_x"]


class TransitionExpansion(NamedTuple):
    x: Float[JaxArray, "T D_x D_x"]
    u: Float[JaxArray, "T D_x D_u"]


class Expansion(NamedTuple):
    cost: CostExpansion
    transition: TransitionExpansion


def expansion_around(problem: Problem, trajectory: Trajectory) -> Expansion:
    return Expansion(
        cost=cost_expansion_around(problem, trajectory),
        transition=transition_expansion_around(problem, trajectory),
    )


def cost_expansion_around(problem: Problem, trajectory: Trajectory) -> CostExpansion:
    def total_cost(
        states: Float[JaxArray, "T D_x"], inputs: Float[JaxArray, "T D_u"]
    ) -> Scalar:
        return problem.costs(Rollouts(states[..., None], inputs[..., None])).sum()

    # NOTE: The cost of time step t depends on the input u_t and the state x_{t+1}, so
    # row t of the state derivatives belongs to stage t + 1, and the last row belongs
    # to the final state. Derivatives between different time steps are dropped.
    states, inputs = trajectory.states[1:], trajectory.inputs
    gradient_x, gradient_u = jax.grad(total_cost, argnums=(0, 1))(states, inputs)
    (hessian_xx, _), (hessian_ux, hessian_uu) = jax.hessian(total_cost, argnums=(0, 1))(
        states, inputs
    )
    steps = jnp.arange(inputs.shape[0])
    same_step_xx = hessian_xx[steps, :, steps, :]

    return CostExpansion(
        x=after_initial_state(gradient_x[:-1]),
        u=gradient_u,
        xx=after_initial_state(same_step_xx[:-1]),
        uu=hessian_uu[steps, :, steps, :],
        ux=after_initial_state(hessian_ux[steps[1:], :, steps[:-1], :]),
        final_x=gradient_x[-1],
        final_xx=same_step_xx[-1],
    )


def transition_expansion_around(
    problem: Problem, trajectory: Trajectory
) -> TransitionExpansion:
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

    inputs = trajectory.inputs

    return TransitionExpansion(
        *jax.vmap(jacobians)(
            trajectory.states[:-1], inputs, jnp.arange(inputs.shape[0])
        )
    )


def after_initial_state(derivatives: JaxArray) -> JaxArray:
    # NOTE: The initial state is given, so the derivatives of stage 0 with respect to
    # the state are zero.
    return jnp.concatenate([jnp.zeros_like(derivatives[:1]), derivatives])
