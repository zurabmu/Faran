from typing import NamedTuple
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyGaussianBelief,
    NumPyNoiseCovariances,
    NumPyNoiseModelProvider,
    NumPyNoiseCovarianceDescription,
)
from faran.filters.noise import IdentityNoiseModelProvider

from jaxtyping import Float

import numpy as np


class ObstaclePartitioning(NamedTuple):
    should_update: Float[Array, " K"]
    should_initialize: Float[Array, " K"]


@dataclass(frozen=True)
class NumPyKalmanFilter:
    """A Kalman filter for linear systems."""

    noise_model: NumPyNoiseModelProvider

    @staticmethod
    def create(
        *, noise_model: NumPyNoiseModelProvider | None = None
    ) -> "NumPyKalmanFilter":
        """Creates a Kalman filter for linear systems.

        Args:
            noise_model: The provider of the noise model that adapts the noise covariances.
                When omitted, the noise covariances are not adapted.
        """
        return NumPyKalmanFilter(
            noise_model=IdentityNoiseModelProvider()
            if noise_model is None
            else noise_model
        )

    def filter(
        self,
        observations: Float[Array, "T D_z K"],
        *,
        initial_state_covariance: Float[Array, "D_x D_x"],
        state_transition_matrix: Float[Array, "D_x D_x"],
        process_noise_covariance: Float[Array, "D_x D_x"],
        observation_noise_covariance: Float[Array, "D_z D_z"],
        observation_matrix: Float[Array, "D_z D_x"],
    ) -> NumPyGaussianBelief:
        """Runs the Kalman filter over the observations and returns the belief after the
        last observation.

        Args:
            observations: The observation of each obstacle at each time step, with NaN for
                missing observations.
            initial_state_covariance: The covariance of the state of an obstacle when the
                obstacle is first observed.
            state_transition_matrix: The matrix A that maps a state to the state at the next
                time step.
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
                state_transition_matrix=state_transition_matrix,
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
        state_transition_matrix: Float[Array, "D_x D_x"],
        process_noise_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        """Predicts the belief at the next time step.

        Args:
            belief: The belief at the current time step.
            state_transition_matrix: The matrix A that maps a state to the state at the next
                time step.
            process_noise_covariance: The covariance R of the process noise.
        """
        return numpy_kalman_filter.predict(
            belief=belief,
            state_transition_matrix=state_transition_matrix,
            process_noise_covariance=process_noise_covariance,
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
            observation,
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


class numpy_kalman_filter:
    @staticmethod
    def predict(
        *,
        belief: NumPyGaussianBelief,
        state_transition_matrix: Float[Array, "D_x D_x"],
        process_noise_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        A = state_transition_matrix
        R = process_noise_covariance
        mu, sigma = belief

        sigma_t = sigma.transpose(2, 0, 1)
        predicted_covariance = (A @ sigma_t @ A.T).transpose(1, 2, 0) + R[
            ..., np.newaxis
        ]

        return NumPyGaussianBelief(mean=A @ mu, covariance=predicted_covariance)

    @staticmethod
    def update(
        observation: Float[Array, "D_z K"],
        *,
        prediction: NumPyGaussianBelief,
        observation_matrix: Float[Array, "D_z D_x"],
        observation_noise_covariance: Float[Array, "D_z D_z"],
        initial_state_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        H = observation_matrix
        Q = observation_noise_covariance

        def partition(
            *, observation: Float[Array, "D_z K"], mean: Float[Array, "D_x K"]
        ) -> ObstaclePartitioning:
            observation_valid = ~np.any(np.isnan(observation), axis=0)
            prediction_valid = ~np.any(np.isnan(mean), axis=0)

            return ObstaclePartitioning(
                should_update=observation_valid & prediction_valid,
                should_initialize=observation_valid & ~prediction_valid,
            )

        def substitute_missing_values(
            *,
            observation: Float[Array, "D_z K"],
            mean: Float[Array, "D_x K"],
            covariance: Float[Array, "D_x D_x K"],
        ) -> tuple[
            Float[Array, "D_z K"], Float[Array, "D_x K"], Float[Array, "D_x D_x K"]
        ]:
            # NOTE: Missing values are replaced temporarily to prevent errors in the update.
            covariance_is_nan = np.any(np.isnan(covariance), axis=(0, 1))

            return (
                np.where(np.isnan(observation), 0.0, observation),
                np.where(np.isnan(mean), 0.0, mean),
                np.where(
                    covariance_is_nan[np.newaxis, np.newaxis, :],
                    initial_state_covariance[..., np.newaxis],
                    covariance,
                ),
            )

        def update(
            *,
            observation: Float[Array, "D_z K"],
            mean: Float[Array, "D_x K"],
            covariance: Float[Array, "D_x D_x K"],
        ) -> NumPyGaussianBelief:
            D_x = prediction.mean.shape[0]

            sigma_t = covariance.transpose(2, 0, 1)
            S_t = H @ sigma_t @ H.T + Q
            K_t = np.linalg.solve(S_t, H @ sigma_t).transpose(0, 2, 1)

            innovation = observation - H @ mean
            updated_mean = mean + (K_t @ innovation.T[:, :, np.newaxis]).squeeze(-1).T

            IKH = np.eye(D_x) - K_t @ H
            joseph_term = IKH @ sigma_t @ IKH.transpose(0, 2, 1)
            kalman_noise_term = K_t @ Q @ K_t.transpose(0, 2, 1)
            updated_covariance = (joseph_term + kalman_noise_term).transpose(1, 2, 0)

            return NumPyGaussianBelief(mean=updated_mean, covariance=updated_covariance)

        def initialize_from(observation: Float[Array, "D_z K"]) -> NumPyGaussianBelief:
            K = observation.shape[1]

            # NOTE: The pseudo-inverse sets the state components that are not observed to zero.
            return NumPyGaussianBelief(
                mean=np.linalg.pinv(H) @ observation,
                covariance=np.repeat(
                    initial_state_covariance[..., np.newaxis], K, axis=2
                ),
            )

        def blend(
            partitioning: ObstaclePartitioning,
            *,
            initial: NumPyGaussianBelief,
            prediction: NumPyGaussianBelief,
            update: NumPyGaussianBelief,
        ) -> NumPyGaussianBelief:
            return NumPyGaussianBelief(
                mean=np.where(
                    partitioning.should_update,
                    update.mean,
                    np.where(
                        partitioning.should_initialize, initial.mean, prediction.mean
                    ),
                ),
                covariance=np.where(
                    partitioning.should_update,
                    update.covariance,
                    np.where(
                        partitioning.should_initialize,
                        initial.covariance,
                        prediction.covariance,
                    ),
                ),
            )

        partitioning = partition(observation=observation, mean=prediction.mean)

        if np.all(partitioning.should_update):
            return update(
                observation=observation,
                mean=prediction.mean,
                covariance=prediction.covariance,
            )

        observation, mean, covariance = substitute_missing_values(
            observation=observation,
            mean=prediction.mean,
            covariance=prediction.covariance,
        )

        updated = update(observation=observation, mean=mean, covariance=covariance)

        if np.any(partitioning.should_initialize):
            initial = initialize_from(observation)
        else:
            initial = prediction

        return blend(
            partitioning, initial=initial, prediction=prediction, update=updated
        )

    @staticmethod
    def initial_belief_from(
        observations: Float[Array, "T D_z K"],
        *,
        initial_state_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        D_x = initial_state_covariance.shape[0]
        K = observations.shape[2]

        mean = np.full((D_x, K), np.nan)
        covariance = np.full((D_x, D_x, K), np.nan)

        return NumPyGaussianBelief(mean=mean, covariance=covariance)

    @staticmethod
    def standardize_noise_covariance(
        covariance: NumPyNoiseCovarianceDescription, *, dimension: int | None = None
    ) -> Float[Array, "D_c D_c"]:
        if isinstance(covariance, (int, float)):
            assert dimension is not None, (
                "Dimension must be provided for scalar covariance."
            )
            return covariance * np.eye(dimension)

        match covariance.ndim:
            case 2:
                return covariance
            case 1:
                return np.diag(covariance)
            case _:
                assert False, f"Invalid covariance shape: {covariance.shape}"
