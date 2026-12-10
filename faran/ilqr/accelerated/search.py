from typing import NamedTuple

from faran.types import IlqrLineSearch
from faran.ilqr.accelerated.backward import Policy
from faran.ilqr.accelerated.problem import Problem, Rollouts, Trajectory

from jaxtyping import Array as JaxArray, Bool, Float, Int

import jax.numpy as jnp


class Candidate(NamedTuple):
    trajectory: Trajectory
    accepted: Bool[JaxArray, ""]


def line_search(
    problem: Problem,
    nominal: Trajectory,
    policy: Policy,
    *,
    search: IlqrLineSearch,
) -> Candidate:
    step_sizes = search.step_sizes
    rollouts = closed_loop_rollouts(problem, nominal, policy, step_sizes=step_sizes)
    costs = problem.costs(rollouts)
    selection = search.select(
        actual_reductions=nominal.cost - costs.sum(axis=0),
        expected_reductions=-policy.expected_change(step_sizes),
    )
    selected = selection.index

    return Candidate(
        trajectory=Trajectory(
            states=jnp.concatenate(
                [nominal.states[:1], rollouts.states[..., selected]], axis=0
            ),
            inputs=rollouts.inputs[..., selected],
            costs=costs[:, selected],
        ),
        accepted=~policy.failed & selection.accepted,
    )


def closed_loop_rollouts(
    problem: Problem,
    nominal: Trajectory,
    policy: Policy,
    *,
    step_sizes: Float[JaxArray, " A"],
) -> Rollouts:
    def control(
        states: Float[JaxArray, "D_x A"], time_step: Int[JaxArray, ""]
    ) -> Float[JaxArray, "D_u A"]:
        deviations = states - nominal.states[time_step][:, None]

        return (
            nominal.inputs[time_step][:, None]
            + step_sizes[None, :] * policy.feedforward[time_step][:, None]
            + policy.gains[time_step] @ deviations
        )

    return problem.rollouts(
        nominal.states[0],
        control=control,
        horizon=nominal.inputs.shape[0],
        rollout_count=step_sizes.shape[0],
    )
