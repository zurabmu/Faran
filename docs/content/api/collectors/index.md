---
status: draft
---

# collectors

A collector wraps a component of a simulation, such as a planner, a sampler or an obstacle observer, and records data of the component for [metrics](../metrics/index.md) and visualization. The wrapped component behaves the same as without the collector. The collected data is read from a registry of collectors, as described under [Data Access](#data-access). A single collector also returns the item of the last step with `latest()`, and the items of the first or the last `n` retained steps with `head(steps=n)` or `tail(steps=n)`. `count` is the number of collected steps, discarded steps included.

## Available Collectors

| Factory | Wraps | Records |
|---------|-------|---------|
| `collectors.states.planner.decorating(planner, ...)` | `Planner` | Initial state per planning step |
| `collectors.states.model.decorating(model, ...)` | `DynamicalModel` | State that each step of the model starts from |
| `collectors.controls.decorating(planner, ...)` | `Planner` | Control output per step |
| `collectors.trajectories.decorating(planner, ...)` | `Planner` | State trajectories per step |
| `collectors.samples.decorating(sampler, ...)` | `Sampler` | Sampled control input batch per step |
| `collectors.rollouts.decorating(planner, ...)` | `Mppi` | Simulated states of the samples per step |
| `collectors.risk.decorating(metric, ...)` | `RiskMetric` | Risk values per evaluation |
| `collectors.obstacle_states.decorating(observer, ...)` | `ObstacleStateObserver` | Obstacle states before observation |
| `collectors.obstacle_observations.decorating(observer, ...)` | `ObstacleStateObserver` | Observed obstacle states |
| `collectors.obstacle_forecasts.decorating(provider, ...)` | `ObstacleStateProvider` | Predicted obstacle states |

Import `collectors` from the backend you use, such as `faran.numpy` or `faran.jax`.

Every collector takes an optional `transformer`, which converts the collected items into the data that the registry returns for the collector. To collect states, pass the function that builds the state sequence of your model, such as `types.augmented.state_sequence.of_states` for MPCC.

## Retention

By default, a collector retains the item of every step, as with `retention=collectors.retention.every_step()`. A collector created with `retention=collectors.retention.last(steps=n)` retains only the items of the last `n` steps:

```python
from faran.numpy import collectors

sampler = collectors.samples.decorating(
    sampler, retention=collectors.retention.last(steps=1)
)
```

Every collector of a registry must have the same retention.

## Usage

```python
from faran import metrics
from faran.numpy import collectors, types

planner = collectors.states.planner.decorating(
    planner,
    transformer=types.augmented.state_sequence.of_states,
)
observer = collectors.obstacle_states.decorating(observer)

registry = metrics.registry(
    collision_metric := metrics.collision(...),
    collectors=collectors.registry(planner, observer),
)
```

## Data Access

The registry returns the collected data for a typed accessor:

```python
from faran import access

states = registry.data(access.states.require())
controls = registry.data(access.controls)
```

An accessor returns `None` when the data was not collected. Call `.require()` on the accessor to raise an error instead. The [`access`](registry.md#faran.collectors.access) namespace has an accessor for each kind of collected data, and the API reference of `access` describes the data that each accessor returns.
