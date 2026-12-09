from typing import Protocol, runtime_checkable

from faran.types import (
    jaxtyped,
    JaxGaussianBelief,
    JaxNoiseCovariances,
    JaxNoiseModelProvider,
)
from faran.filters.noise import IdentityNoiseModelProvider
from faran.filters.kf import jax_kalman_filter

from jaxtyping import Array as JaxArray, Float

import equinox as eqx
import jax
import jax.numpy as jnp


@runtime_checkable
class StateTransitionFunction(Protocol):
    def __call__(self, state: Float[JaxArray, "D_x K"]) -> Float[JaxArray, "D_x K"]:
        """Returns the state of each obstacle at the next time step."""
        ...


class JaxUnscentedKalmanFilter(eqx.Module):
    """An unscented Kalman filter for nonlinear systems with linear observations."""

    alpha: float = eqx.field(static=True)
    beta: float = eqx.field(static=True)
    noise_model: JaxNoiseModelProvider

    @staticmethod
    def create(
        *,
        alpha: float = 1.0,
        beta: float = 2.0,
        noise_model: JaxNoiseModelProvider | None = None,
    ) -> "JaxUnscentedKalmanFilter":
        """Creates an unscented Kalman filter.

        Args:
            alpha: The factor by which the distances of the sigma points from the mean are
                scaled.
            beta: A term that is added to the weight of the central sigma point in the
                covariance. The default is optimal for a Gaussian distribution of the state.
            noise_model: The provider of the noise model that adapts the noise covariances.
                When omitted, the noise covariances are not adapted.
        """
        return JaxUnscentedKalmanFilter(
            alpha=alpha,
            beta=beta,
            noise_model=IdentityNoiseModelProvider()
            if noise_model is None
            else noise_model,
        )

    @eqx.filter_jit
    @jaxtyped
    def filter(
        self,
        observations: Float[JaxArray, "T D_z K"],
        *,
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
        state_transition: StateTransitionFunction,
        process_noise_covariance: Float[JaxArray, "D_x D_x"],
        observation_noise_covariance: Float[JaxArray, "D_z D_z"],
        observation_matrix: Float[JaxArray, "D_z D_x"],
    ) -> JaxGaussianBelief:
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
        noise = JaxNoiseCovariances(
            process_noise_covariance, observation_noise_covariance
        )
        adapt = self.noise_model(
            obstacle_count=observations.shape[2],
            observation_matrix=observation_matrix,
            noise=noise,
        )
        noise_state = adapt.state

        def step(carry, observation):
            belief, noise, noise_state = carry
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
                observation,
                prediction=belief,
                observation_matrix=observation_matrix,
                observation_noise_covariance=noise.observation_noise_covariance,
                initial_state_covariance=initial_state_covariance,
            )
            return (belief, noise, noise_state), None

        (belief, _, _), _ = jax.lax.scan(
            step, (belief, noise, noise_state), observations
        )
        return belief

    @eqx.filter_jit
    @jaxtyped
    def predict(
        self,
        *,
        belief: JaxGaussianBelief,
        state_transition: StateTransitionFunction,
        process_noise_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        """Predicts the belief at the next time step with the unscented transform.

        Args:
            belief: The belief at the current time step.
            state_transition: The function that maps a state to the state at the next time
                step.
            process_noise_covariance: The covariance R of the process noise.
        """
        R = process_noise_covariance
        mu, sigma = belief

        state_dimension = mu.shape[0]
        lambda_ = self.scaling_parameter_for(state_dimension)

        mean_weights, covariance_weights = self._compute_weights(state_dimension)

        def should_skip(
            *,
            mean: Float[JaxArray, "D_x K"],
            covariance: Float[JaxArray, "D_x D_x K"],
        ) -> Float[JaxArray, " K"]:
            return jnp.any(jnp.isnan(covariance), axis=(0, 1)) | jnp.any(
                jnp.isnan(mean), axis=0
            )

        def substitute_missing_values(
            *,
            mean: Float[JaxArray, "D_x K"],
            covariance: Float[JaxArray, "D_x D_x K"],
        ) -> tuple[Float[JaxArray, "D_x K"], Float[JaxArray, "D_x D_x K"]]:
            covariance_is_nan = should_skip(mean=mean, covariance=covariance)

            return (
                jnp.where(jnp.isnan(mean), 0.0, mean),
                jnp.where(
                    covariance_is_nan[jnp.newaxis, jnp.newaxis, :],
                    jnp.eye(state_dimension)[..., jnp.newaxis] * 1e-4,
                    covariance,
                ),
            )

        def predict_single(
            mu_k: JaxArray, sigma_k: JaxArray
        ) -> tuple[JaxArray, JaxArray]:
            sigma_points = self._generate_sigma_points(
                mu_k, sigma_k, state_dimension, lambda_
            )

            def propagate_sigma_point(sigma_point: JaxArray) -> JaxArray:
                return state_transition(sigma_point[:, jnp.newaxis]).flatten()

            propagated_sigma_points = jax.vmap(propagate_sigma_point)(sigma_points)

            predicted_mean_k = jnp.sum(
                mean_weights[:, jnp.newaxis] * propagated_sigma_points, axis=0
            )

            deviations = propagated_sigma_points - predicted_mean_k
            predicted_covariance_k = (
                jnp.einsum("i,ij,ik->jk", covariance_weights, deviations, deviations)
                + R
            )

            return predicted_mean_k, predicted_covariance_k

        def restore_missing(
            *,
            skip_mask: Float[JaxArray, " K"],
            predicted_mean: Float[JaxArray, "D_x K"],
            predicted_covariance: Float[JaxArray, "D_x D_x K"],
        ) -> JaxGaussianBelief:
            return JaxGaussianBelief(
                mean=jnp.where(skip_mask, jnp.nan, predicted_mean),
                covariance=jnp.where(
                    skip_mask[jnp.newaxis, jnp.newaxis, :],
                    jnp.nan,
                    predicted_covariance,
                ),
            )

        skip_mask = should_skip(mean=mu, covariance=sigma)
        safe_mu, safe_sigma = substitute_missing_values(mean=mu, covariance=sigma)

        predicted_means, predicted_covariances = jax.vmap(
            predict_single, in_axes=(1, 2), out_axes=(1, 2)
        )(safe_mu, safe_sigma)

        return restore_missing(
            skip_mask=skip_mask,
            predicted_mean=predicted_means,
            predicted_covariance=predicted_covariances,
        )

    @eqx.filter_jit
    @jaxtyped
    def update(
        self,
        observation: Float[JaxArray, "D_z K"],
        *,
        prediction: JaxGaussianBelief,
        observation_matrix: Float[JaxArray, "D_z D_x"],
        observation_noise_covariance: Float[JaxArray, "D_z D_z"],
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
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
        return jax_kalman_filter.update(
            observation=observation,
            prediction=prediction,
            observation_matrix=observation_matrix,
            observation_noise_covariance=observation_noise_covariance,
            initial_state_covariance=initial_state_covariance,
        )

    @eqx.filter_jit
    @jaxtyped
    def initial_belief_from(
        self,
        observations: Float[JaxArray, "T D_z K"],
        *,
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        """Creates the belief before the first observation, with a NaN mean and covariance
        for every obstacle. `update` initializes the belief of an obstacle from the first
        observation of the obstacle.

        Args:
            observations: The observations, from which the number of obstacles is taken.
            initial_state_covariance: The covariance of the state of an obstacle when the
                obstacle is first observed, from which the state dimension is taken.
        """
        return jax_kalman_filter.initial_belief_from(
            observations, initial_state_covariance=initial_state_covariance
        )

    def scaling_parameter_for(self, state_dimension: int) -> float:
        """Returns the scaling parameter λ of the unscented transform for the given state
        dimension.
        """
        return (self.alpha**2 - 1) * state_dimension

    def _compute_weights(self, state_dimension: int) -> tuple[JaxArray, JaxArray]:
        n = state_dimension
        sigma_point_count = 2 * n + 1
        lambda_ = self.scaling_parameter_for(state_dimension)
        alpha = self.alpha
        beta = self.beta

        mean_weights = jnp.zeros(sigma_point_count)
        covariance_weights = jnp.zeros(sigma_point_count)

        mean_weights = mean_weights.at[0].set(lambda_ / (n + lambda_))
        covariance_weights = covariance_weights.at[0].set(
            lambda_ / (n + lambda_) + (1 - alpha**2 + beta)
        )

        remaining_weight = 1 / (2 * (n + lambda_))
        mean_weights = mean_weights.at[1:].set(remaining_weight)
        covariance_weights = covariance_weights.at[1:].set(remaining_weight)

        return mean_weights, covariance_weights

    @staticmethod
    def _generate_sigma_points(
        mean: JaxArray, covariance: JaxArray, state_dimension: int, lambda_: float
    ) -> JaxArray:
        n = state_dimension
        sigma_point_count = 2 * n + 1

        scaled_covariance = (n + lambda_) * covariance

        # NOTE: The scaled covariance is made symmetric and positive definite, so that the
        # Cholesky decomposition succeeds.
        scaled_covariance = (scaled_covariance + scaled_covariance.T) / 2
        eigenvalues, eigenvectors = jnp.linalg.eigh(scaled_covariance)

        # NOTE: The eigenvalue floor must be large enough that V @ D @ V^T is still positive
        # definite after rounding to float32.
        eigenvalue_floor = jnp.maximum(1e-10, jnp.max(eigenvalues) * 1e-6)
        eigenvalues = jnp.maximum(eigenvalues, eigenvalue_floor)
        scaled_covariance = eigenvectors @ jnp.diag(eigenvalues) @ eigenvectors.T

        sqrt_scaled_covariance = jnp.linalg.cholesky(scaled_covariance)

        sigma_points = jnp.zeros((sigma_point_count, n))
        sigma_points = sigma_points.at[0].set(mean)

        for i in range(n):
            sigma_points = sigma_points.at[i + 1].set(
                mean + sqrt_scaled_covariance[:, i]
            )
            sigma_points = sigma_points.at[n + i + 1].set(
                mean - sqrt_scaled_covariance[:, i]
            )

        return sigma_points
