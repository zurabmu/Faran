from typing import NamedTuple

from faran.types import (
    jaxtyped,
    JaxGaussianBelief,
    JaxNoiseCovariances,
    JaxNoiseModelProvider,
    JaxNoiseCovarianceDescription,
)
from faran.filters.noise import IdentityNoiseModelProvider

from jaxtyping import Array as JaxArray, Float

import equinox as eqx
import jax
import jax.numpy as jnp


class ObstaclePartitioning(NamedTuple):
    should_update: Float[JaxArray, " K"]
    should_initialize: Float[JaxArray, " K"]


class JaxKalmanFilter(eqx.Module):
    """A Kalman filter for linear systems."""

    noise_model: JaxNoiseModelProvider

    @staticmethod
    def create(
        *, noise_model: JaxNoiseModelProvider | None = None
    ) -> "JaxKalmanFilter":
        """Creates a Kalman filter for linear systems.

        Args:
            noise_model: The provider of the noise model that adapts the noise covariances.
                When omitted, the noise covariances are not adapted.
        """
        return JaxKalmanFilter(
            noise_model=IdentityNoiseModelProvider()
            if noise_model is None
            else noise_model
        )

    @eqx.filter_jit
    @jaxtyped
    def filter(
        self,
        observations: Float[JaxArray, "T D_z K"],
        *,
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
        state_transition_matrix: Float[JaxArray, "D_x D_x"],
        process_noise_covariance: Float[JaxArray, "D_x D_x"],
        observation_noise_covariance: Float[JaxArray, "D_z D_z"],
        observation_matrix: Float[JaxArray, "D_z D_x"],
    ) -> JaxGaussianBelief:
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
            observations,
            initial_state_covariance=initial_state_covariance,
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
        state_transition_matrix: Float[JaxArray, "D_x D_x"],
        process_noise_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        """Predicts the belief at the next time step.

        Args:
            belief: The belief at the current time step.
            state_transition_matrix: The matrix A that maps a state to the state at the next
                time step.
            process_noise_covariance: The covariance R of the process noise.
        """
        return jax_kalman_filter.predict(
            belief=belief,
            state_transition_matrix=state_transition_matrix,
            process_noise_covariance=process_noise_covariance,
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
            observation,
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
            observations,
            initial_state_covariance=initial_state_covariance,
        )


class jax_kalman_filter:
    @staticmethod
    @jax.jit
    @jaxtyped
    def predict(
        *,
        belief: JaxGaussianBelief,
        state_transition_matrix: Float[JaxArray, "D_x D_x"],
        process_noise_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        A = state_transition_matrix
        R = process_noise_covariance
        mu, sigma = belief

        return JaxGaussianBelief(
            mean=A @ mu,
            covariance=jnp.einsum("ij,jlk,ml->imk", A, sigma, A) + R[..., jnp.newaxis],
        )

    @staticmethod
    @jax.jit
    @jaxtyped
    def update(
        observation: Float[JaxArray, "D_z K"],
        *,
        prediction: JaxGaussianBelief,
        observation_matrix: Float[JaxArray, "D_z D_x"],
        observation_noise_covariance: Float[JaxArray, "D_z D_z"],
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        H = observation_matrix
        Q = observation_noise_covariance

        def partition(
            *, observation: Float[JaxArray, "D_z K"], mean: Float[JaxArray, "D_x K"]
        ) -> ObstaclePartitioning:
            observation_valid = ~jnp.any(jnp.isnan(observation), axis=0)
            prediction_valid = ~jnp.any(jnp.isnan(mean), axis=0)

            return ObstaclePartitioning(
                should_update=observation_valid & prediction_valid,
                should_initialize=observation_valid & ~prediction_valid,
            )

        def substitute_missing_values(
            *,
            observation: Float[JaxArray, "D_z K"],
            mean: Float[JaxArray, "D_x K"],
            covariance: Float[JaxArray, "D_x D_x K"],
        ) -> tuple[
            Float[JaxArray, "D_z K"],
            Float[JaxArray, "D_x K"],
            Float[JaxArray, "D_x D_x K"],
        ]:
            covariance_is_nan = jnp.any(jnp.isnan(covariance), axis=(0, 1))

            return (
                jnp.where(jnp.isnan(observation), 0.0, observation),
                jnp.where(jnp.isnan(mean), 0.0, mean),
                jnp.where(
                    covariance_is_nan[jnp.newaxis, jnp.newaxis, :],
                    initial_state_covariance[..., jnp.newaxis],
                    covariance,
                ),
            )

        def update(
            *,
            observation: Float[JaxArray, "D_z K"],
            mean: Float[JaxArray, "D_x K"],
            covariance: Float[JaxArray, "D_x D_x K"],
        ) -> JaxGaussianBelief:
            D_x = prediction.mean.shape[0]

            S = jnp.einsum("ij,jlk,ml->imk", H, covariance, H) + Q[..., jnp.newaxis]
            rhs = jnp.einsum("ijk,lj->ilk", covariance, H)
            K = jnp.linalg.solve(
                S.transpose(2, 0, 1), rhs.transpose(2, 1, 0)
            ).transpose(2, 1, 0)

            innovation = observation - H @ mean
            IKH = jnp.eye(D_x)[..., jnp.newaxis] - jnp.einsum("ijk,jl->ilk", K, H)

            joseph_term = jnp.einsum(
                "ijk,jlk->ilk", IKH, jnp.einsum("ijk,ljk->ilk", covariance, IKH)
            )
            kalman_noise_term = jnp.einsum("ijk,jl,mlk->imk", K, Q, K)

            return JaxGaussianBelief(
                mean=mean + jnp.einsum("ijk,jk->ik", K, innovation),
                covariance=joseph_term + kalman_noise_term,
            )

        def initialize_from(
            observation: Float[JaxArray, "D_z K"],
        ) -> JaxGaussianBelief:
            K = observation.shape[1]

            # NOTE: The pseudo-inverse sets the state components that are not observed to zero.
            return JaxGaussianBelief(
                mean=jnp.linalg.pinv(H) @ observation,
                covariance=jnp.repeat(
                    initial_state_covariance[..., jnp.newaxis], K, axis=2
                ),
            )

        def blend(
            partitioning: ObstaclePartitioning,
            *,
            initial: JaxGaussianBelief,
            prediction: JaxGaussianBelief,
            update: JaxGaussianBelief,
        ) -> JaxGaussianBelief:
            return JaxGaussianBelief(
                mean=jnp.select(
                    [partitioning.should_update, partitioning.should_initialize],
                    [update.mean, initial.mean],
                    default=prediction.mean,
                ),
                covariance=jnp.select(
                    [partitioning.should_update, partitioning.should_initialize],
                    [update.covariance, initial.covariance],
                    default=prediction.covariance,
                ),
            )

        partitioning = partition(observation=observation, mean=prediction.mean)
        observation, mean, covariance = substitute_missing_values(
            observation=observation,
            mean=prediction.mean,
            covariance=prediction.covariance,
        )

        return blend(
            partitioning,
            initial=initialize_from(observation),
            prediction=prediction,
            update=update(observation=observation, mean=mean, covariance=covariance),
        )

    @staticmethod
    @jax.jit
    @jaxtyped
    def initial_belief_from(
        observations: Float[JaxArray, "T D_z K"],
        *,
        initial_state_covariance: Float[JaxArray, "D_x D_x"],
    ) -> JaxGaussianBelief:
        D_x = initial_state_covariance.shape[0]
        K = observations.shape[2]

        return JaxGaussianBelief(
            mean=jnp.full((D_x, K), jnp.nan),
            covariance=jnp.full((D_x, D_x, K), jnp.nan),
        )

    @staticmethod
    def standardize_noise_covariance(
        covariance: JaxNoiseCovarianceDescription, *, dimension: int | None = None
    ) -> Float[JaxArray, "D_c D_c"]:
        if isinstance(covariance, (int, float)):
            assert dimension is not None, (
                "Dimension must be provided for scalar covariance."
            )
            return covariance * jnp.eye(dimension)

        covariance = jnp.asarray(covariance)

        match covariance.ndim:
            case 2:
                assert dimension is None or covariance.shape == (
                    dimension,
                    dimension,
                ), (
                    f"Expected covariance shape ({dimension}, {dimension}), got {covariance.shape}."
                )
                return covariance
            case 1:
                assert dimension is None or covariance.shape == (dimension,), (
                    f"Expected covariance shape ({dimension},), got {covariance.shape}."
                )
                return jnp.diag(covariance)
            case _:
                assert False, f"Invalid covariance shape: {covariance.shape}"
