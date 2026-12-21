---
status: draft
---

# Kalman Filter

The Kalman filter estimates the state of a linear model[@Thrun2005]. Faran has a Kalman filter for the [integrator](../model/integrator.md) model. The filter keeps a Gaussian belief $(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ of the state.

## Filtering

Algorithm [](#algorithm-kalman-filter) shows how the filter computes the belief of the state of an obstacle from the observations of the obstacle.

/// algorithm | algorithm-kalman-filter
    name: Kalman filter

1. $\boldsymbol{\mu}_0, \boldsymbol{\Sigma}_0 \gets$ unknown

    Before the first observation of the obstacle, the belief is unknown.

1. **for** $t = 1, \dots, T$

    1. $\hat{\boldsymbol{\mu}}_t, \hat{\boldsymbol{\Sigma}}_t \gets$ equation [](#equation-kalman-predict) $(\boldsymbol{\mu}_{t-1}, \boldsymbol{\Sigma}_{t-1}, R)$

        The prediction of an unknown belief is unknown.

    1. $R, Q \gets \operatorname{adapt}(R, Q, \hat{\boldsymbol{\mu}}_t, \hat{\boldsymbol{\Sigma}}_t, \mathbf{z}_t)$

        The [noise model](noise.md) adapts the noise covariances from the predictions and observations of all obstacles, and the obstacles share the adapted covariances. Without a noise model, the noise covariances do not change.

    1. **if** $\mathbf{z}_t$ is missing

        1. $\boldsymbol{\mu}_t, \boldsymbol{\Sigma}_t \gets \hat{\boldsymbol{\mu}}_t, \hat{\boldsymbol{\Sigma}}_t$

    1. **else if** $\hat{\boldsymbol{\mu}}_t$ is unknown

        1. $\boldsymbol{\mu}_t, \boldsymbol{\Sigma}_t \gets H^{+} \mathbf{z}_t, \boldsymbol{\Sigma}_{\text{initial}}$

            At the first observation of the obstacle, the mean is computed from the observation with the pseudoinverse $H^{+}$ of the observation matrix. The pseudoinverse sets the state variables that are not observed to zero.

    1. **else**

        1. $\boldsymbol{\mu}_t, \boldsymbol{\Sigma}_t \gets$ equation [](#equation-kalman-update) $(\hat{\boldsymbol{\mu}}_t, \hat{\boldsymbol{\Sigma}}_t, \mathbf{z}_t, Q)$

1. **return** $\boldsymbol{\mu}_T, \boldsymbol{\Sigma}_T$

Input

- $\mathbf{z}_t$ is the observation at time step $t$, which can be missing.
- $T$ is the number of observations.
- $A$ is the state transition matrix.
- $H$ is the observation matrix.
- $R$ is the process noise covariance.
- $Q$ is the observation noise covariance.
- $\boldsymbol{\Sigma}_{\text{initial}}$ is the state covariance at the first observation.

Output

- $\boldsymbol{\mu}_T$ is the mean of the belief after the last observation.
- $\boldsymbol{\Sigma}_T$ is the covariance of the belief after the last observation.

///

/// equation | equation-kalman-predict

$$
\begin{aligned}
\hat{\boldsymbol{\mu}}_t &= A \, \boldsymbol{\mu}_{t-1} \\
\hat{\boldsymbol{\Sigma}}_t &= A \, \boldsymbol{\Sigma}_{t-1} \, A^\top + R
\end{aligned}
$$

- $\hat{\boldsymbol{\mu}}_t$ is the predicted state mean.
- $\hat{\boldsymbol{\Sigma}}_t$ is the predicted state covariance.
- $A$ is the state transition matrix, built from the time step size of `time`.
- $R$ is the process noise covariance.

///

/// equation | equation-kalman-update

$$
\begin{aligned}
K_t &= \hat{\boldsymbol{\Sigma}}_t \, H^\top \bigl(H \, \hat{\boldsymbol{\Sigma}}_t \, H^\top + Q\bigr)^{-1} \\
\boldsymbol{\mu}_t &= \hat{\boldsymbol{\mu}}_t + K_t \bigl(\mathbf{z}_t - H \, \hat{\boldsymbol{\mu}}_t\bigr) \\
\boldsymbol{\Sigma}_t &= (I - K_t H) \, \hat{\boldsymbol{\Sigma}}_t \, (I - K_t H)^\top + K_t \, Q \, K_t^\top
\end{aligned}
$$

- $K_t$ is the Kalman gain.
- $H$ is the observation matrix, which maps the full state to the observed positions.
- $Q$ is the observation noise covariance.
- $\mathbf{z}_t$ is the observation at time step $t$.
- $I$ is the identity matrix.

///

## Parameters

```python
from faran.numpy import model, types

estimator = model.integrator.estimator.kf(
    time=types.time(step_size=0.1),
    process_noise_covariance=1e-3,
    observation_noise_covariance=1e-2,
)
```

/// backends

::: faran.models.integrator.basic.NumPyKfIntegratorStateEstimator
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

::: faran.models.integrator.accelerated.JaxKfIntegratorStateEstimator
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create

///

For nonlinear models (bicycle, unicycle), use the [EKF](ekf.md) or [UKF](ukf.md).

\bibliography
