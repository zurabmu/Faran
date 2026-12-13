---
status: draft
---

# Unscented Kalman Filter

The unscented Kalman filter (UKF) estimates the state of a nonlinear model[@Julier1996][@Wan2000]. Faran has a UKF for the [bicycle](../model/bicycle.md) and the [unicycle](../model/unicycle.md) model. The UKF passes $2n + 1$ sigma points through the nonlinear dynamics and computes the mean and covariance of the prediction from the transformed points. The mean and covariance are accurate to second order, while the [EKF](ekf.md) is accurate to first order.

## Sigma Points

The spread of the sigma points follows from the scaling parameter in equation [](#equation-sigma-point-scaling)[@Wan2000]. The bicycle and unicycle state estimators create the filter with the default `alpha` and `beta`.

/// equation | equation-sigma-point-scaling

$$
\lambda = \alpha^2 (n + \kappa) - n
$$

- $\lambda$ is the scaling parameter.
- $\alpha$ sets the spread of the sigma points around the mean.
- $n$ is the state dimension.
- $\kappa$ is the secondary scaling parameter, which is 0.

///

/// backends

::: faran.filters.ukf.basic.NumPyUnscentedKalmanFilter
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.filters.ukf.accelerated.JaxUnscentedKalmanFilter
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Bicycle

The bicycle UKF takes the same parameters as the [bicycle EKF](ekf.md#bicycle).

```python
from faran.numpy import model, types

estimator = model.bicycle.estimator.ukf(
    time=types.time(step_size=0.1),
    wheelbase=2.5,
    rear_axle_distance=1.0,
    process_noise_covariance=1e-3,
    observation_noise_covariance=1e-2,
)
```

/// backends

::: faran.models.bicycle.basic.NumPyKfBicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ukf

::: faran.models.bicycle.accelerated.JaxKfBicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ukf

///

## Unicycle

The unicycle UKF takes the same parameters as the [unicycle EKF](ekf.md#unicycle).

```python
estimator = model.unicycle.estimator.ukf(
    time=types.time(step_size=0.1),
    process_noise_covariance=1e-3,
    observation_noise_covariance=1e-2,
)
```

/// backends

::: faran.models.unicycle.basic.NumPyKfUnicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ukf

::: faran.models.unicycle.accelerated.JaxKfUnicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ukf

///

\bibliography
