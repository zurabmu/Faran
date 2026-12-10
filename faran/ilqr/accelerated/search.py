from typing import Final, NamedTuple

from faran.ilqr.accelerated.backward import Policy
from faran.ilqr.accelerated.problem import Problem, Rollouts, Trajectory

from jaxtyping import Array as JaxArray, Bool, Float, Int

import jax.numpy as jnp
import numpy as np

STEP_SIZES: Final = np.logspace(0.0, -3.0, 11)


class Candidate(NamedTuple):
    trajectory: Trajectory
    accepted: Bool[JaxArray, ""]


def line_search(problem: Problem, nominal: Trajectory, policy: Policy) -> Candidate:
    step_sizes = jnp.asarray(STEP_SIZES)
    rollouts = closed_loop_rollouts(problem, nominal, policy, step_sizes=step_sizes)
    costs = problem.costs(rollouts)
    totals = costs.sum(axis=0)
    # NOTE: A rollout with a cost of NaN, such as a rollout that diverged, is never
    # the best rollout.
    best = jnp.argmin(jnp.where(jnp.isnan(totals), jnp.inf, totals))

    return Candidate(
        trajectory=Trajectory(
            states=jnp.concatenate(
                [nominal.states[:1], rollouts.states[..., best]], axis=0
            ),
            inputs=rollouts.inputs[..., best],
            costs=costs[:, best],
        ),
        accepted=~policy.failed
        & (
            reduction_ratio(
                actual=nominal.cost - totals[best],
                expected=-policy.expected_change(step_sizes[best]),
            )
            > 0.0
        ),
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


def reduction_ratio(
    *, actual: Float[JaxArray, ""], expected: Float[JaxArray, ""]
) -> Float[JaxArray, ""]:
    # NOTE: A step that is expected to reduce nothing is judged by the sign of the
    # actual reduction alone.
    return jnp.where(expected > 0.0, actual / expected, jnp.sign(actual))
