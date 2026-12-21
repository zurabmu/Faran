---
status: draft
---

# Unscented Kalman Filter

The unscented Kalman filter (UKF) estimates the state of a nonlinear model[@Julier1996][@Wan2000]. Faran has a UKF for the [bicycle](../model/bicycle.md) and the [unicycle](../model/unicycle.md) model. The UKF runs the [algorithm of the Kalman filter](kalman.md#filtering), but predicts the belief with the unscented transform in algorithm [](#algorithm-ukf-prediction) instead of the linear prediction. The unscented transform passes $2n + 1$ sigma points through the nonlinear dynamics and computes the mean and covariance of the prediction from the transformed points. The mean and covariance are accurate to second order, while the [EKF](ekf.md) is accurate to first order.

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

Equation [](#equation-sigma-point-weights) shows the weights of the sigma points in the predicted mean and covariance.

/// equation | equation-sigma-point-weights

$$
\begin{aligned}
w_0^{m} &= \frac{\lambda}{n + \lambda}, \quad w_0^{c} = \frac{\lambda}{n + \lambda} + 1 - \alpha^2 + \beta \\
w_i^{m} &= w_i^{c} = \frac{1}{2 (n + \lambda)}, \quad i = 1, \dots, 2n
\end{aligned}
$$

- $w_i^{m}$ is the weight of sigma point $i$ in the mean.
- $w_i^{c}$ is the weight of sigma point $i$ in the covariance.
- $\beta$ is added to the weight of the central sigma point in the covariance.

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

## Prediction

/// algorithm | algorithm-ukf-prediction
    name: UKF prediction

1. $\lambda \gets$ equation [](#equation-sigma-point-scaling) $(\alpha, n)$

1. $L \gets \operatorname{cholesky}\bigl((n + \lambda) \, \boldsymbol{\Sigma}_{t-1}\bigr)$

    $L$ is the lower triangular Cholesky factor of the scaled covariance. Before the decomposition, the scaled covariance is made symmetric, and eigenvalues below a small positive minimum are raised to the minimum.

1. $\boldsymbol{\chi}_0 \gets \boldsymbol{\mu}_{t-1}$

1. **for** $i = 1, \dots, n$

    1. $\boldsymbol{\chi}_i \gets \boldsymbol{\mu}_{t-1} + \mathbf{l}_i$

        The vector $\mathbf{l}_i$ is column $i$ of $L$.

    1. $\boldsymbol{\chi}_{n + i} \gets \boldsymbol{\mu}_{t-1} - \mathbf{l}_i$

1. **for** $i = 0, \dots, 2n$

    1. $\boldsymbol{\mathcal{Y}}_i \gets f(\boldsymbol{\chi}_i)$

    1. $w_i^{m}, w_i^{c} \gets$ equation [](#equation-sigma-point-weights) $(n, \lambda, \alpha, \beta)$

1. $\hat{\boldsymbol{\mu}}_t \gets \sum_{i=0}^{2n} w_i^{m} \, \boldsymbol{\mathcal{Y}}_i$

1. $\hat{\boldsymbol{\Sigma}}_t \gets \sum_{i=0}^{2n} w_i^{c} \, (\boldsymbol{\mathcal{Y}}_i - \hat{\boldsymbol{\mu}}_t)(\boldsymbol{\mathcal{Y}}_i - \hat{\boldsymbol{\mu}}_t)^\top + R$

1. **return** $\hat{\boldsymbol{\mu}}_t, \hat{\boldsymbol{\Sigma}}_t$

Input

- $\boldsymbol{\mu}_{t-1}$ is the mean of the belief at the previous time step.
- $\boldsymbol{\Sigma}_{t-1}$ is the covariance of the belief at the previous time step.
- $f$ is the state transition function of the model.
- $R$ is the process noise covariance.
- $n$ is the state dimension.
- $\alpha$ sets the spread of the sigma points around the mean.
- $\beta$ is added to the weight of the central sigma point in the covariance.

Output

- $\hat{\boldsymbol{\mu}}_t$ is the predicted state mean.
- $\hat{\boldsymbol{\Sigma}}_t$ is the predicted state covariance.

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
