from typing import NamedTuple, Protocol
from dataclasses import dataclass

from faran.types import Array

from jaxtyping import Float

import numpy as np


class Integration(NamedTuple):
    positions: Float[Array, "T S D M"]
    velocities: Float[Array, "T S D M"]
    accelerations: Float[Array, "T S D M"]
    step_positions: Float[Array, "T D M"]
    step_velocities: Float[Array, "T D M"]


class NumPySerialAccelerations(Protocol):
    def __call__(
        self,
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        *,
        time_step: int,
        evaluation: int,
    ) -> Float[Array, "D M"]:
        """Returns the accelerations at the given positions and velocities, for the given
        evaluation of the given time step."""
        ...


class NumPySerialIntegrationScheme(Protocol):
    """Integrates positions and velocities over the time steps of the horizon.

    Within each time step, the scheme calls the acceleration function one or more times,
    and each call is an evaluation of the time step. The scheme determines how many
    evaluations a time step has, and at which positions and velocities the acceleration
    function is called.
    """

    @property
    def time_step_size(self) -> float:
        """The duration of a time step, in seconds."""
        ...

    def integrate(
        self,
        *,
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        horizon: int,
        accelerations: NumPySerialAccelerations,
    ) -> Integration:
        """Integrates the positions and velocities over the horizon."""
        ...

    def step_mean(self, values: Float[Array, " T S *R"]) -> Float[Array, " T *R"]:
        """Returns the mean of values over the evaluations of each time step."""
        ...


@dataclass(kw_only=True, frozen=True)
class NumPySerialSemiImplicitEuler(NumPySerialIntegrationScheme):
    """Integrates with the semi-implicit Euler method in substeps of equal duration.

    Each substep updates the velocities first, and then the positions with the updated
    velocities.
    """

    _time_step_size: float
    substep_count: int

    @staticmethod
    def create(
        *, time_step_size: float, substep_count: int = 1
    ) -> "NumPySerialSemiImplicitEuler":
        """Creates a semi-implicit Euler scheme.

        Args:
            time_step_size: Duration of a time step, in seconds.
            substep_count: Number of substeps per time step.
        """
        assert substep_count > 0, (
            f"The substep count must be positive, found {substep_count}."
        )

        return NumPySerialSemiImplicitEuler(
            _time_step_size=time_step_size, substep_count=substep_count
        )

    def integrate(
        self,
        *,
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        horizon: int,
        accelerations: NumPySerialAccelerations,
    ) -> Integration:
        steps = []

        for time_step in range(horizon):
            step = self._step(
                positions, velocities, time_step=time_step, accelerations=accelerations
            )
            positions, velocities = step.step_positions, step.step_velocities
            steps.append(step)

        return Integration(*(np.stack(values) for values in zip(*steps, strict=True)))

    def step_mean(self, values: Float[Array, " T S *R"]) -> Float[Array, " T *R"]:
        return values.mean(axis=1)

    @property
    def time_step_size(self) -> float:
        return self._time_step_size

    def _step(
        self,
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        *,
        time_step: int,
        accelerations: NumPySerialAccelerations,
    ) -> Integration:
        evaluations = []

        for substep in range(self.substep_count):
            substep_accelerations = accelerations(
                positions, velocities, time_step=time_step, evaluation=substep
            )
            evaluations.append((positions, velocities, substep_accelerations))
            positions, velocities = self._substep(
                positions, velocities, substep_accelerations
            )

        evaluated_positions, evaluated_velocities, evaluated_accelerations = (
            np.stack(values) for values in zip(*evaluations, strict=True)
        )

        return Integration(
            positions=evaluated_positions,
            velocities=evaluated_velocities,
            accelerations=evaluated_accelerations,
            step_positions=positions,
            step_velocities=velocities,
        )

    def _substep(
        self,
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        accelerations: Float[Array, "D M"],
    ) -> tuple[Float[Array, "D M"], Float[Array, "D M"]]:
        substep_size = self._time_step_size / self.substep_count
        next_velocities = velocities + substep_size * accelerations

        return positions + substep_size * next_velocities, next_velocities
