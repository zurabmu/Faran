---
reading_time: true
status: draft
---

# Collision Avoidance with Uncertainty

Moving obstacles are harder to avoid than static obstacles, because the planner has to avoid the positions where the obstacles *might be*, not only the positions where the obstacles *are*. This example replaces the estimator with an [EKF estimator](../../api/estimation/index.md), which propagates the covariance of the obstacle states. The example also adds a [mean-variance risk metric](../../api/costs/risk.md), so that the collision cost accounts for the uncertainty of the predictions.

## Reference Path

The reference path is longer than in the previous example (`path_length=100.0` instead of `70.0`), so that the moving obstacles have more space to interact with the vehicle:

```python
--8<-- "docs/examples/04_collision_avoidance_with_uncertainty.py:reference"
```

## Setup

```python
--8<-- "docs/examples/04_collision_avoidance_with_uncertainty.py:setup"
```

Compared to [Collision Avoidance](collision-avoidance.md), these components change:

| Component                                                | What changed                                                                                                                          |
|----------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `create_obstacles.dynamic(...)`                          | Simulates obstacles that move with constant velocities, and one obstacle that stands still                                            |
| `model.bicycle.estimator.ekf(...)`                       | An [Extended Kalman Filter](../../api/estimation/index.md) replaces the finite-difference estimator                                   |
| `risk.mean_variance(gamma=0.5, sample_count=10)`         | The [mean-variance risk metric](../../api/costs/risk.md) penalizes the expected collision cost and the variance of the collision cost |
| `metric=risk_collector` on `costs.safety.collision(...)` | The collision cost computes the risk over obstacle poses sampled from the predicted distribution, instead of only the mean prediction |

The EKF propagates the covariance through the bicycle model at each prediction step[@Thrun2005]. The `process_noise_covariance` and the `observation_noise_covariance` set how much the EKF relies on the model and how much on the observations. With an observation noise of `1e-8`, which is low, the EKF follows the observations closely, while the moderate process noise of `1e-4` lets the prediction of the model drift. The observation history also contains 10 time steps instead of 2 (`horizon` in `obstacle_states_running_history`), so that the EKF has more observations to estimate the state from.

The [mean-variance metric](../../api/costs/risk.md#mean-variance)[@Markowitz1952] combines the collision costs of the sampled poses into one value. A higher `gamma` makes the planner more cautious, because the risk metric then penalizes near misses with *uncertain* predictions more strongly than near misses with *confident* predictions. With `gamma=0.5`, the uncertainty of the predictions gets a moderate weight.

## Simulation Loop

The loop is the same as in [Collision Avoidance](collision-avoidance.md), because only the cost function accounts for the risk:

```python
--8<-- "docs/examples/04_collision_avoidance_with_uncertainty.py:loop"
```

To run the example, call `create` and `run`:

```python
components = create()
result = run(*components)
```

## Result

```python
--8<-- "docs/examples/04_collision_avoidance_with_uncertainty.py:visualize"
```

```python
import asyncio

asyncio.run(visualize(result))
```

The visualization shows the reference path, the corridor, the moving obstacles and the obstacle that stands still:

/// replay | Collision avoidance with uncertainty
    recording: doc-dynamic-obstacles-uncertain
    notebook: 04_collision_avoidance_with_uncertainty

```python title="04_collision_avoidance_with_uncertainty.py"
--8<-- "docs/examples/04_collision_avoidance_with_uncertainty.py"
```

///

## Next Steps

- **[Risk Metrics](../../api/costs/risk.md)**: The risk metrics that make a cost account for uncertainty.
- **[State Estimation](../../api/estimation/index.md)**: The KF, EKF and UKF estimators, with adaptive noise.
- **[MPPI Planning](../../api/mppi/index.md)**: Configure the planner with other models, samplers and costs.

\bibliography
