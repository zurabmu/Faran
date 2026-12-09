from typing import Protocol, runtime_checkable
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyGaussianBelief,
    NumPyNoiseCovariances,
    NumPyNoiseModelProvider,
)
from faran.filters.noise import IdentityNoiseModelProvider
from faran.filters.kf import numpy_kalman_filter

from jaxtyping import Float

import numpy as np


@runtime_checkable
class StateTransitionFunction(Protocol):
    def __call__(self, state: Float[Array, "D_x K"]) -> Float[Array, "D_x K"]:
        """Returns the state of each obstacle at the next time step."""
        ...

    def jacobian(self, state: Float[Array, "D_x K"]) -> Float[Array, "D_x D_x K"]:
        """Returns the Jacobian of the state transition at `state` for each obstacle."""
        ...


@dataclass(frozen=True)
class NumPyExtendedKalmanFilter:
    """An extended Kalman filter for nonlinear systems with linear observations."""

    noise_model: NumPyNoiseModelProvider

    @staticmethod
    def create(
        *, noise_model: NumPyNoiseModelProvider | None = None
    ) -> "NumPyExtendedKalmanFilter":
        """Creates an extended Kalman filter.

        Args:
            noise_model: The provider of the noise model that adapts the noise covariances.
                When omitted, the noise covariances are not adapted.
        """
        return NumPyExtendedKalmanFilter(
            noise_model=IdentityNoiseModelProvider()
            if noise_model is None
            else noise_model
        )

    def filter(
        self,
        observations: Float[Array, "T D_z K"],
        *,
        initial_state_covariance: Float[Array, "D_x D_x"],
        state_transition: StateTransitionFunction,
        process_noise_covariance: Float[Array, "D_x D_x"],
        observation_noise_covariance: Float[Array, "D_z D_z"],
        observation_matrix: Float[Array, "D_z D_x"],
    ) -> NumPyGaussianBelief:
        """Runs the extended Kalman filter over the observations and returns the belief
        after the last observation.

        Args:
            observations: The observation of each obstacle at each time step, with NaN for
                missing observations.
            initial_state_covariance: The covariance of the state of an obstacle when the
                obstacle is first observed.
            state_transition: The function that maps a state to the state at the next time
                step.
            process_noise_covariance: The covariance R of the process noise.
            observation_noise_covariance: The covariance Q of the observation noise.
            observation_matrix: The matrix H that maps a state to an observation.
        """
        belief = self.initial_belief_from(
            observations, initial_state_covariance=initial_state_covariance
        )
        noise = NumPyNoiseCovariances(
            process_noise_covariance, observation_noise_covariance
        )
        adapt = self.noise_model(
            obstacle_count=observations.shape[2],
            observation_matrix=observation_matrix,
            noise=noise,
        )
        noise_state = adapt.state

        for observation in observations:
            belief = self.predict(
                belief=belief,
                state_transition=state_transition,
                process_noise_covariance=noise.process_noise_covariance,
            )

            noise, noise_state = adapt(
                noise=noise,
                prediction=belief,
                observation=observation,
                state=noise_state,
            )

            belief = self.update(
                observation=observation,
                prediction=belief,
                observation_matrix=observation_matrix,
                observation_noise_covariance=noise.observation_noise_covariance,
                initial_state_covariance=initial_state_covariance,
            )

        return belief

    def predict(
        self,
        *,
        belief: NumPyGaussianBelief,
        state_transition: StateTransitionFunction,
        process_noise_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        """Predicts the belief at the next time step.

        Args:
            belief: The belief at the current time step.
            state_transition: The function that maps a state to the state at the next time
                step.
            process_noise_covariance: The covariance R of the process noise.
        """
        R = process_noise_covariance
        mu, sigma = belief

        F = state_transition.jacobian(mu)

        F_t = F.transpose(2, 0, 1)
        sigma_t = sigma.transpose(2, 0, 1)
        predicted_covariance = (F_t @ sigma_t @ F_t.transpose(0, 2, 1)).transpose(
            1, 2, 0
        ) + R[..., np.newaxis]

        return NumPyGaussianBelief(
            mean=state_transition(mu), covariance=predicted_covariance
        )

    def update(
        self,
        observation: Float[Array, "D_z K"],
        *,
        prediction: NumPyGaussianBelief,
        observation_matrix: Float[Array, "D_z D_x"],
        observation_noise_covariance: Float[Array, "D_z D_z"],
        initial_state_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        """Updates a predicted belief with an observation.

        Args:
            observation: The observation of each obstacle, with NaN for missing
                observations.
            prediction: The belief that `predict` returned.
            observation_matrix: The matrix H that maps a state to an observation.
            observation_noise_covariance: The covariance Q of the observation noise.
            initial_state_covariance: The covariance of the state of an obstacle when the
                obstacle is first observed.
        """
        return numpy_kalman_filter.update(
            observation=observation,
            prediction=prediction,
            observation_matrix=observation_matrix,
            observation_noise_covariance=observation_noise_covariance,
            initial_state_covariance=initial_state_covariance,
        )

    def initial_belief_from(
        self,
        observations: Float[Array, "T D_z K"],
        *,
        initial_state_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        """Creates the belief before the first observation, with a NaN mean and covariance
        for every obstacle. `update` initializes the belief of an obstacle from the first
        observation of the obstacle.

        Args:
            observations: The observations, from which the number of obstacles is taken.
            initial_state_covariance: The covariance of the state of an obstacle when the
                obstacle is first observed, from which the state dimension is taken.
        """
        return numpy_kalman_filter.initial_belief_from(
            observations, initial_state_covariance=initial_state_covariance
        )
