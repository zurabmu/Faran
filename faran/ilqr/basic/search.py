from dataclasses import dataclass

from faran.types import Array, NumPyIlqrSearchDirection
from faran.ilqr.basic.backward import Policy
from faran.ilqr.basic.problem import Problem, Rollouts, Trajectory

from jaxtyping import Float

import numpy as np


@dataclass(frozen=True)
class Direction(NumPyIlqrSearchDirection):
    problem: Problem
    nominal: Trajectory
    policy: Policy

    @property
    def nominal_cost(self) -> float:
        return self.nominal.cost

    def costs(self, step_sizes: Float[Array, " A"]) -> Float[Array, " A"]:
        return self.problem.costs(self.rollouts(step_sizes)).sum(axis=0)

    def expected_reductions(self, step_sizes: Float[Array, " A"]) -> Float[Array, " A"]:
        return -self.policy.expected_change(step_sizes)

    def trajectory(self, step_size: float) -> Trajectory:
        rollouts = self.rollouts(np.array([step_size]))

        return Trajectory(
            states=np.concatenate(
                [self.nominal.states[:1], rollouts.states[..., 0]], axis=0
            ),
            inputs=rollouts.inputs[..., 0],
            costs=self.problem.costs(rollouts)[:, 0],
        )

    def rollouts(self, step_sizes: Float[Array, " A"]) -> Rollouts:
        nominal, policy = self.nominal, self.policy

        def control(
            states: Float[Array, "D_x A"], time_step: int
        ) -> Float[Array, "D_u A"]:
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
