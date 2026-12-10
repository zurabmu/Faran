---
status: draft
---

# State Estimation

A state estimator computes the unobserved state variables of a model from noisy observations, and the Kalman filters also estimate the uncertainty of the state. For background, see the [collision avoidance guide](../../guide/examples/collision-avoidance.md).

## Observed vs. Unobserved Variables

| Model | Observed | Unobserved |
|-------|----------|------------|
| [Bicycle](../model/bicycle.md) | $x, y, \theta$ | $v, a, \delta$ |
| [Unicycle](../model/unicycle.md) | $x, y, \theta$ | $v, \omega$ |
| [Integrator](../model/integrator.md) | $\mathbf{x}$ | $\mathbf{v}$ |

## Estimator Summary

| Estimator | Applicable Models | Covariance |
| ----------- | ------------------- | ------------ |
| [Finite Difference](finite-difference.md) | All | No |
| [Kalman Filter](kalman.md) | Integrator (linear) | Yes |
| [EKF](ekf.md) | Bicycle, Unicycle | Yes |
| [UKF](ukf.md) | Bicycle, Unicycle | Yes |

Each Kalman filter takes an optional [noise model](noise.md), which adapts the noise covariances while the filter runs.
