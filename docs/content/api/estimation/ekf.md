---
status: draft
---

# Extended Kalman Filter

The extended Kalman filter (EKF) estimates the state of a nonlinear model[@Thrun2005]. Faran has an EKF for the [bicycle](../model/bicycle.md) and the [unicycle](../model/unicycle.md) model. The EKF runs the [algorithm of the Kalman filter](kalman.md#filtering), but predicts the belief with equation [](#equation-ekf-prediction) instead of the linear prediction. The covariance is predicted with the Jacobian of the dynamics at the previous estimate, which approximates the dynamics to first order.

/// equation | equation-ekf-prediction

$$
\begin{aligned}
\hat{\boldsymbol{\mu}}_t &= f(\boldsymbol{\mu}_{t-1}) \\
\hat{\boldsymbol{\Sigma}}_t &= F_t \, \boldsymbol{\Sigma}_{t-1} \, F_t^\top + R \\
F_t &= \frac{\partial f}{\partial \mathbf{x}}\bigg|_{\boldsymbol{\mu}_{t-1}}
\end{aligned}
$$

- $\hat{\boldsymbol{\mu}}_t$ is the predicted state mean.
- $\hat{\boldsymbol{\Sigma}}_t$ is the predicted state covariance.
- $f$ is the state transition function of the model.
- $F_t$ is the Jacobian of the state transition function at the previous estimate.
- $\boldsymbol{\Sigma}_{t-1}$ is the previous state covariance.
- $R$ is the process noise covariance.

///

## Bicycle

```python
from faran.numpy import model, types

estimator = model.bicycle.estimator.ekf(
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
        - ekf

::: faran.models.bicycle.accelerated.JaxKfBicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ekf

///

## Unicycle

```python
estimator = model.unicycle.estimator.ekf(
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
        - ekf

::: faran.models.unicycle.accelerated.JaxKfUnicycleStateEstimator
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - ekf

///

For second-order accuracy, see the [UKF](ukf.md).

\bibliography
