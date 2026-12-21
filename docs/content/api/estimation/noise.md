---
status: draft
---

# Noise Models

The Kalman filters ([KF](kalman.md), [EKF](ekf.md) and [UKF](ukf.md)) need a process noise covariance and an observation noise covariance.

The process noise covariance $R$ describes how far the true dynamics deviate from the model, and the observation noise covariance $Q$ describes the sensor noise.

Each covariance can be given as a scalar for isotropic noise, as a 1D array of the diagonal entries or as a full 2D matrix.

## Covariance Helper

`noise.covariances` converts covariances in any of the three forms into full covariance matrices.

```python
from faran.numpy import noise

covariances = noise.covariances(
    process=1e-3,
    observation=1e-2,
    process_dimension=6,
    observation_dimension=3,
)
```

## Adaptive Noise

Innovation-based adaptive estimation (IAE)[@Mohamed1999] adapts the noise covariances while the filter runs, from the innovations in a sliding window of recent observations. At each time step of the [Kalman filters](kalman.md#filtering), the adaptive noise model runs algorithm [](#algorithm-adaptive-noise).

/// algorithm | algorithm-adaptive-noise
    name: Adaptive noise step

1. **for** each obstacle $k$ with a predicted mean and an observation

    1. $\mathbf{v}_k \gets \mathbf{z}_k - H \hat{\boldsymbol{\mu}}_k$

        The innovation $\mathbf{v}_k$ is the difference between the observation and the predicted observation.

    1. add $\mathbf{v}_k \mathbf{v}_k^\top$ to the window of obstacle $k$

        The window of an obstacle contains the products of the last $W$ innovations of the obstacle. When the window is full, the oldest product is replaced.

1. $\mathcal{K} \gets$ the obstacles with a predicted mean, an observation and a full window

1. **if** $\mathcal{K}$ is empty

    1. **return** $R, Q$

1. **for** $k \in \mathcal{K}$

    1. $V_k \gets$ the elementwise median of the products in the window of obstacle $k$

        The median is less sensitive to outliers among the innovations than the mean.

    1. $K_k \gets \hat{\boldsymbol{\Sigma}}_k H^\top \bigl(H \hat{\boldsymbol{\Sigma}}_k H^\top + Q\bigr)^{-1}$

    1. $\hat{R}_k \gets \operatorname{spd}\bigl(K_k V_k K_k^\top\bigr)$

        The function $\operatorname{spd}$ makes a matrix symmetric and raises the eigenvalues below a small positive minimum to the minimum, so that the matrix is a valid covariance.

    1. $\hat{Q}_k \gets \operatorname{spd}\bigl(V_k - H \hat{\boldsymbol{\Sigma}}_k H^\top\bigr)$

1. **return** $\frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \hat{R}_k, \; \frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \hat{Q}_k$

    Because all obstacles share the noise covariances, the adapted covariances of the obstacles are averaged.

Input

- $\mathbf{z}_k$ is the observation of obstacle $k$.
- $\hat{\boldsymbol{\mu}}_k$ is the predicted state mean of obstacle $k$.
- $\hat{\boldsymbol{\Sigma}}_k$ is the predicted state covariance of obstacle $k$.
- $H$ is the observation matrix.
- $R$ is the process noise covariance.
- $Q$ is the observation noise covariance.
- $W$ is the window size, `window_size`.

Output

- $R$ is the adapted process noise covariance.
- $Q$ is the adapted observation noise covariance.

///

```python
from faran.numpy import noise

adaptive = noise.adaptive(window_size=10)
```

/// backends

::: faran.filters.noise.basic.NumPyAdaptiveNoiseProvider
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.filters.noise.accelerated.JaxAdaptiveNoiseProvider
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

///

## Clamped Noise

A floor on the noise covariances prevents the filter from becoming overconfident when an adaptive noise model makes the covariances too small.

```python
clamped = noise.clamped(
    noise.adaptive(window_size=10),
    floor=noise.covariance_bounds(process=1e-5, observation=1e-5),
)
```

/// backends

::: faran.filters.noise.basic.NumPyClampedNoiseProvider
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - decorate

::: faran.filters.noise.accelerated.JaxClampedNoiseProvider
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - decorate

///

## Identity Noise

The Kalman filters use the identity noise model when no `noise_model` is given.

::: faran.filters.noise.common.IdentityNoiseModelProvider
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
