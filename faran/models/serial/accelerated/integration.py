from typing import NamedTuple, Protocol
from dataclasses import dataclass

from jaxtyping import Array as JaxArray, Float

import jax


class Integration(NamedTuple):
    """Positions and velocities integrated over a horizon, with the values the
    integration scheme evaluated in each time step.

    Attributes:
        positions: Positions at each evaluation.
        velocities: Velocities at each evaluation.
        accelerations: Accelerations at each evaluation.
        step_positions: Positions after each time step.
        step_velocities: Velocities after each time step.
    """

    positions: Float[JaxArray, "T S D M"]
    velocities: Float[JaxArray, "T S D M"]
    accelerations: Float[JaxArray, "T S D M"]
    step_positions: Float[JaxArray, "T D M"]
    step_velocities: Float[JaxArray, "T D M"]


class JaxSerialAccelerations[StepT, EvaluationT](Protocol):
    def __call__(
        self,
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        step: StepT,
        evaluation: EvaluationT,
    ) -> Float[JaxArray, "D M"]:
        """Returns the accelerations, given the values of the time step and of the
        evaluation."""
        ...


class JaxSerialIntegrationScheme(Protocol):
    """Must be hashable, since compiled functions take it as a static argument."""

    @property
    def time_step_size(self) -> float:
        """In seconds."""
        ...

    def integrate[StepT, EvaluationT](
        self,
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        *,
        steps: StepT,
        evaluations: EvaluationT,
        accelerations: JaxSerialAccelerations[StepT, EvaluationT],
    ) -> Integration:
        """Integrates the positions and velocities over the horizon.

        Args:
            steps: Values of each time step, with a leading axis of length T.
            evaluations: Values of each evaluation, with leading axes of shape (T, S).
                Pass an empty tuple when the accelerations need none.
        """
        ...

    def step_mean(self, values: Float[JaxArray, " T S *R"]) -> Float[JaxArray, " T *R"]:
        """Returns the mean of values over the evaluations of each time step."""
        ...


@dataclass(kw_only=True, frozen=True)
class JaxSerialSemiImplicitEuler(JaxSerialIntegrationScheme):
    """Semi-implicit Euler with equal substeps. Each substep updates the velocities
    first and the positions with the updated velocities."""

    _time_step_size: float
    substep_count: int

    @staticmethod
    def create(
        *, time_step_size: float, substep_count: int = 1
    ) -> "JaxSerialSemiImplicitEuler":
        """Creates a semi-implicit Euler scheme.

        Args:
            time_step_size: In seconds.
            substep_count: Number of substeps per time step.
        """
        assert substep_count > 0, (
            f"The substep count must be positive, found {substep_count}."
        )

        return JaxSerialSemiImplicitEuler(
            _time_step_size=time_step_size, substep_count=substep_count
        )

    def integrate[StepT, EvaluationT](
        self,
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        *,
        steps: StepT,
        evaluations: EvaluationT,
        accelerations: JaxSerialAccelerations[StepT, EvaluationT],
    ) -> Integration:
        def time_step(
            carry: tuple[JaxArray, JaxArray], values: tuple[StepT, EvaluationT]
        ) -> tuple[
            tuple[JaxArray, JaxArray],
            tuple[tuple[JaxArray, JaxArray, JaxArray], tuple[JaxArray, JaxArray]],
        ]:
            step, step_evaluations = values

            def substep(
                carry: tuple[JaxArray, JaxArray], evaluation: EvaluationT
            ) -> tuple[tuple[JaxArray, JaxArray], tuple[JaxArray, JaxArray, JaxArray]]:
                substep_accelerations = accelerations(*carry, step, evaluation)

                return self._substep(*carry, substep_accelerations), (
                    *carry,
                    substep_accelerations,
                )

            end, evaluated = jax.lax.scan(
                substep, carry, step_evaluations, length=self.substep_count
            )

            return end, (evaluated, end)

        _, (evaluated, step_ends) = jax.lax.scan(
            time_step, (positions, velocities), (steps, evaluations)
        )

        return Integration(*evaluated, *step_ends)

    def step_mean(self, values: Float[JaxArray, " T S *R"]) -> Float[JaxArray, " T *R"]:
        return values.mean(axis=1)

    @property
    def time_step_size(self) -> float:
        return self._time_step_size

    def _substep(
        self,
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        accelerations: Float[JaxArray, "D M"],
    ) -> tuple[Float[JaxArray, "D M"], Float[JaxArray, "D M"]]:
        substep_size = self._time_step_size / self.substep_count
        next_velocities = velocities + substep_size * accelerations

        return positions + substep_size * next_velocities, next_velocities
