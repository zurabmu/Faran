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

Innovation-based adaptive estimation (IAE)[@Mohamed1999] adapts the noise covariances while the filter runs, from the innovations in a sliding window of recent observations.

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
