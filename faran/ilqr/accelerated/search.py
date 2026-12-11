from dataclasses import dataclass

from faran.types import JaxIlqrSearchDirection
from faran.ilqr.accelerated.backward import Policy
from faran.ilqr.accelerated.problem import Problem, Rollouts, Trajectory

from jaxtyping import Array as JaxArray, Float, Int

import jax.numpy as jnp


@dataclass(frozen=True)
class Direction(JaxIlqrSearchDirection):
    problem: Problem
    nominal: Trajectory
    policy: Policy

    @property
    def nominal_cost(self) -> Float[JaxArray, ""]:
        return self.nominal.cost

    def costs(self, step_sizes: Float[JaxArray, " A"]) -> Float[JaxArray, " A"]:
        return self.problem.costs(self.rollouts(step_sizes)).sum(axis=0)

    def expected_reductions(
        self, step_sizes: Float[JaxArray, " A"]
    ) -> Float[JaxArray, " A"]:
        return -self.policy.expected_change(step_sizes)

    def trajectory(self, step_size: Float[JaxArray, ""]) -> Trajectory:
        rollouts = self.rollouts(step_size[None])

        return Trajectory(
            states=jnp.concatenate(
                [self.nominal.states[:1], rollouts.states[..., 0]], axis=0
            ),
            inputs=rollouts.inputs[..., 0],
            costs=self.problem.costs(rollouts)[:, 0],
        )

    def rollouts(self, step_sizes: Float[JaxArray, " A"]) -> Rollouts:
        nominal, policy = self.nominal, self.policy

        def control(
            states: Float[JaxArray, "D_x A"], time_step: Int[JaxArray, ""]
        ) -> Float[JaxArray, "D_u A"]:
            deviations = states - nominal.states[time_step][:, None]

            return (
                nominal.inputs[time_step][:, None]
                + step_sizes[None, :] * policy.feedforward[time_step][:, None]
                + policy.gains[time_step] @ deviations
            )

        return self.problem.rollouts(
            nominal.states[0],
            control=control,
            horizon=nominal.inputs.shape[0],
            rollout_count=step_sizes.shape[0],
        )
