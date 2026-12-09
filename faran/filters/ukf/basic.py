from typing import Protocol, NamedTuple, runtime_checkable, cast

from faran.types import (
    Array,
    NumPyGaussianBelief,
    NumPyNoiseCovariances,
    NumPyNoiseModelProvider,
)
from faran.filters.noise import IdentityNoiseModelProvider
from faran.filters.kf import numpy_kalman_filter

from jaxtyping import Float, Int

import numpy as np


@runtime_checkable
class StateTransitionFunction(Protocol):
    def __call__(self, state: Float[Array, "D_x K"]) -> Float[Array, "D_x K"]:
        """Returns the state of each obstacle at the next time step."""
        ...


class NumPyUnscentedKalmanFilter(NamedTuple):
    """An unscented Kalman filter for nonlinear systems with linear observations."""

    alpha: float
    beta: float
    noise_model: NumPyNoiseModelProvider

    @staticmethod
    def create(
        *,
        alpha: float = 1.0,
        beta: float = 2.0,
        noise_model: NumPyNoiseModelProvider | None = None,
    ) -> "NumPyUnscentedKalmanFilter":
        """Creates an unscented Kalman filter.

        Args:
            alpha: The factor by which the distances of the sigma points from the mean are
                scaled.
            beta: A term that is added to the weight of the central sigma point in the
                covariance. The default is optimal for a Gaussian distribution of the state.
            noise_model: The provider of the noise model that adapts the noise covariances.
                When omitted, the noise covariances are not adapted.
        """
        return NumPyUnscentedKalmanFilter(
            alpha=alpha,
            beta=beta,
            noise_model=IdentityNoiseModelProvider()
            if noise_model is None
            else noise_model,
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
        """Runs the unscented Kalman filter over the observations and returns the belief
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

        return cast(NumPyGaussianBelief, belief)

    def predict(
        self,
        *,
        belief: NumPyGaussianBelief,
        state_transition: StateTransitionFunction,
        process_noise_covariance: Float[Array, "D_x D_x"],
    ) -> NumPyGaussianBelief:
        """Predicts the belief at the next time step with the unscented transform.

        Args:
            belief: The belief at the current time step.
            state_transition: The function that maps a state to the state at the next time
                step.
            process_noise_covariance: The covariance R of the process noise.
        """
        R = process_noise_covariance
        mu, sigma = belief

        n, obstacle_count = mu.shape
        lambda_ = self.scaling_parameter_for(n)
        sigma_point_count = 2 * n + 1

        mean_weights, covariance_weights = self._compute_weights(n, lambda_)

        def propagate(
            sigma_points: Float[Array, "K N_SigmaPoints D_x"],
        ) -> Float[Array, "K N_SigmaPoints D_x"]:
            all_points = sigma_points.reshape(-1, n).T
            propagated_flat = state_transition(all_points)  # type: ignore
            return propagated_flat.T.reshape(-1, sigma_point_count, n)  # type: ignore

        def reconstruct_belief(
            propagated: Float[Array, "K N_SigmaPoints D_x"],
        ) -> tuple[Float[Array, "K D_x"], Float[Array, "K D_x D_x"]]:
            means = np.sum(
                mean_weights[np.newaxis, :, np.newaxis] * propagated,
                axis=1,
            )

            deviations = propagated - means[:, np.newaxis, :]
            covariances = (
                np.einsum("s,ksi,ksj->kij", covariance_weights, deviations, deviations)
                + R
            )

            return means, covariances

        def scatter_to_full(
            *,
            means: Float[Array, "K_valid D_x"],
            covariances: Float[Array, "K_valid D_x D_x"],
            valid_indices: Int[Array, " K_valid"],
        ) -> NumPyGaussianBelief:
            predicted_mean = np.full_like(mu, np.nan)
            predicted_covariance = np.full_like(sigma, np.nan)
            predicted_mean[:, valid_indices] = means.T  # type: ignore
            predicted_covariance[:, :, valid_indices] = covariances.transpose(1, 2, 0)  # type: ignore
            return NumPyGaussianBelief(
                mean=predicted_mean, covariance=predicted_covariance
            )

        valid_indices = np.where(~np.any(np.isnan(sigma), axis=(0, 1)))[0]

        if len(valid_indices) == 0:
            return NumPyGaussianBelief(
                mean=np.full_like(mu, np.nan),
                covariance=np.full_like(sigma, np.nan),
            )

        sigma_points = self._generate_sigma_points_batch(
            means=mu[:, valid_indices],
            covariances=sigma[:, :, valid_indices],
            lambda_=lambda_,
        )
        propagated = propagate(sigma_points)
        means, covariances = reconstruct_belief(propagated)

        return scatter_to_full(
            means=means, covariances=covariances, valid_indices=valid_indices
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

    def scaling_parameter_for(self, state_dimension: int) -> float:
        """Returns the scaling parameter λ of the unscented transform for the given state
        dimension.
        """
        return (self.alpha**2 - 1) * state_dimension

    def _compute_weights(
        self, state_dimension: int, lambda_: float
    ) -> tuple[Float[Array, " N_SigmaPoints"], Float[Array, " N_SigmaPoints"]]:
        n = state_dimension
        sigma_point_count = 2 * n + 1

        mean_weights = np.zeros(sigma_point_count)
        covariance_weights = np.zeros(sigma_point_count)

        mean_weights[0] = lambda_ / (n + lambda_)
        covariance_weights[0] = lambda_ / (n + lambda_) + (
            1 - self.alpha**2 + self.beta
        )

        remaining_weight = 1 / (2 * (n + lambda_))
        mean_weights[1:] = remaining_weight
        covariance_weights[1:] = remaining_weight

        return mean_weights, covariance_weights

    def _generate_sigma_points_batch(
        self,
        *,
        means: Float[Array, "D_x K"],
        covariances: Float[Array, "D_x D_x K"],
        lambda_: float,
    ) -> Float[Array, "K N_SigmaPoints D_x"]:
        n, obstacle_count = means.shape
        sigma_point_count = 2 * n + 1

        batched_covariance = covariances.transpose(2, 0, 1)
        scaled = (n + lambda_) * batched_covariance

        # NOTE: The scaled covariance is made symmetric and positive definite, so that the
        # Cholesky decomposition succeeds.
        scaled = (scaled + scaled.transpose(0, 2, 1)) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(scaled)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        scaled = eigenvectors @ (
            eigenvalues[..., np.newaxis] * eigenvectors.transpose(0, 2, 1)
        )

        sqrt_covariance = np.linalg.cholesky(scaled)
        means_t = means.T

        # NOTE: The columns of the Cholesky factor are the offsets of the sigma points from
        # the mean. The transpose turns each column into a row.
        sqrt_covariance_columns = sqrt_covariance.transpose(0, 2, 1)

        sigma_points = np.empty((obstacle_count, sigma_point_count, n))
        sigma_points[:, 0, :] = means_t
        sigma_points[:, 1 : n + 1, :] = (
            means_t[:, np.newaxis, :] + sqrt_covariance_columns
        )
        sigma_points[:, n + 1 :, :] = (
            means_t[:, np.newaxis, :] - sqrt_covariance_columns
        )

        return sigma_points
