from dataclasses import dataclass

from faran.types import JaxIlqrSearchDirection
from faran.ilqr.accelerated.backward import Policy
from faran.ilqr.accelerated.problem import Problem, StatesAndInputs, Trajectory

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
        return self.problem.costs(self.simulated(step_sizes)).sum(axis=0)

    def expected_reductions(
        self, step_sizes: Float[JaxArray, " A"]
    ) -> Float[JaxArray, " A"]:
        return -self.policy.expected_change(step_sizes)

    def trajectory(self, step_size: Float[JaxArray, ""]) -> Trajectory:
        simulated = self.simulated(step_size[None])

        return Trajectory(
            states=jnp.concatenate(
                [self.nominal.states[:1], simulated.states[..., 0]], axis=0
            ),
            inputs=simulated.inputs[..., 0],
            costs=self.problem.costs(simulated)[:, 0],
        )

    def simulated(self, step_sizes: Float[JaxArray, " A"]) -> StatesAndInputs:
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

        return self.problem.simulated(
            nominal.states[0],
            control=control,
            horizon=nominal.inputs.shape[0],
            trajectory_count=step_sizes.shape[0],
        )
