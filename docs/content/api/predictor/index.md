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

The curvilinear predictor estimates the current obstacle states with a [state estimator](../estimation/index.md) and propagates the estimated states forward with a [motion model](../model/index.md). With a Kalman filter as the estimator, the covariance is propagated as well[@Schubert2008]. Algorithm [](#algorithm-curvilinear-prediction) shows the prediction for one obstacle.

/// algorithm | algorithm-curvilinear-prediction
    name: Curvilinear prediction

1. $\mathsf{x}, \mathsf{u}, \boldsymbol{\Sigma} \gets \operatorname{estimate}(\mathbf{z}_1, \dots, \mathbf{z}_T)$

    The state estimator estimates the state and the inputs of the obstacle from the observations. A Kalman filter also estimates the covariance of the state and the inputs.

1. $\mathsf{u} \gets \operatorname{assume}(\mathsf{u})$

    The input assumption provider can change the estimated inputs. Without an input assumption provider, the inputs stay the same.

1. $\boldsymbol{\mu}_0 \gets [\mathsf{x}, \mathsf{u}]$

    The state of the obstacle model contains the inputs, which stay constant over the prediction horizon.

1. **if** the state estimator does not estimate a covariance

    1. $\boldsymbol{\Sigma} \gets \varepsilon I$

        With a small multiple $\varepsilon I$ of the identity matrix $I$ as the covariance, the estimated state and inputs are treated as almost certain.

1. $\boldsymbol{\Sigma}_0 \gets \boldsymbol{\Sigma}$

1. **for** $\tau = 1, \dots, H$

    1. $\boldsymbol{\mu}_\tau, \boldsymbol{\Sigma}_\tau \gets \operatorname{predict}(\boldsymbol{\mu}_{\tau-1}, \boldsymbol{\Sigma}_{\tau-1}, R)$

        The obstacle model predicts the belief at the next time step with the prediction of a Kalman filter. The obstacle model of the integrator uses the [linear prediction](../estimation/kalman.md#filtering), and the obstacle models of the bicycle and the unicycle use the [UKF prediction](../estimation/ukf.md#prediction).

1. **return** $\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_H, \boldsymbol{\Sigma}_1, \dots, \boldsymbol{\Sigma}_H$

Input

- $\mathbf{z}_t$ is the observation of the obstacle at time step $t$ of the history.
- $T$ is the number of time steps in the history.
- $H$ is the prediction horizon, `horizon`.
- $R$ is the process noise covariance of the obstacle model.

Output

- $\boldsymbol{\mu}_\tau$ is the predicted mean of the state at time step $\tau$ of the prediction horizon.
- $\boldsymbol{\Sigma}_\tau$ is the predicted covariance of the state at time step $\tau$.

///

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
