from faran.types import HasShape


def observation_dimension_from(
    *,
    process_noise_covariance: HasShape | float,
    observation_noise_covariance: HasShape | float,
    initial_state_covariance: HasShape | None,
    observation_dimension: int | None,
) -> int:
    if observation_dimension is not None:
        return observation_dimension

    if isinstance(observation_noise_covariance, HasShape):
        return observation_noise_covariance.shape[0]

    if isinstance(process_noise_covariance, HasShape):
        return observation_dimension_for(process_noise_covariance.shape[0])

    if initial_state_covariance is not None:
        return observation_dimension_for(initial_state_covariance.shape[0])

    assert False, (
        "Observation dimension must be specified if noise covariances are not provided as arrays."
    )


def kf_state_dimension_for(observation_dimension: int) -> int:
    # NOTE: The estimated state has a velocity for each observed position.
    return 2 * observation_dimension


def observation_dimension_for(kf_state_dimension: int) -> int:
    assert kf_state_dimension % 2 == 0, (
        "The Kalman filter state of the integrator model consists of a position and a velocity "
        f"for each observed dimension, so the dimension of the state must be even, but the dimension is {kf_state_dimension}."
    )

    return kf_state_dimension // 2
