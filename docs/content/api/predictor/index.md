---
status: draft
---

# predictor

These predictors of obstacle motion are available:

| Predictor | Factory |
|-----------|---------|
| [Curvilinear](#curvilinear-predictor) | `predictor.curvilinear(...)` |
| [Static](#static-predictor) | `predictor.static(...)` |

## Curvilinear Predictor

The curvilinear predictor estimates the current obstacle states with a [state estimator](../estimation/index.md) and propagates the estimated states forward with a [motion model](../model/index.md). With a Kalman filter as the estimator, the covariance is propagated as well[@Schubert2008].

### Usage

```python
from faran.numpy import predictor, model, obstacles, types

time = types.time(step_size=0.1)
motion_predictor = predictor.curvilinear(
    horizon=30,
    model=model.bicycle.obstacle(time=time, wheelbase=2.5),
    estimator=model.bicycle.estimator.ekf(
        time=time, wheelbase=2.5,
        process_noise_covariance=1e-3, observation_noise_covariance=1e-2,
    ),
    prediction=model.bicycle.obstacle_prediction(),
)

provider = obstacles.provider.predicting(
    predictor=motion_predictor,
    history=types.obstacle_states_running_history.empty(
        creator=types.planar_obstacle_poses, horizon=2
    ),
)
```

## Static Predictor

The static predictor repeats the last observed state over the prediction horizon.

## Predicting Obstacle State Provider

Each call of `observe()` adds an observation to the history of the provider. Calling the provider returns the predicted obstacle states.

### Parameters

::: faran.obstacles.PredictingObstacleStateProvider
    options:
      show_root_heading: true
      heading_level: 3

## Protocols

::: faran.types.ObstacleMotionPredictor
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.InputAssumptionProvider
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
