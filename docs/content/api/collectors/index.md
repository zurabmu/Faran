---
status: draft
---

# collectors

A collector wraps a component of a simulation, such as a planner, a sampler or an obstacle observer, and records data of the component for [metrics](../metrics/index.md) and visualization. The wrapped component behaves the same as without the collector.

## Available Collectors

| Factory | Wraps | Records |
|---------|-------|---------|
| `collectors.states.decorating(planner, ...)` | `Mppi` | Initial state per planning step |
| `collectors.controls.decorating(planner, ...)` | `Mppi` | `Control` output per step |
| `collectors.trajectories.decorating(planner, ...)` | `Mppi` | State trajectories per step |
| `collectors.samples.decorating(sampler, ...)` | `Sampler` | Sampled control input batch per step |
| `collectors.rollouts.decorating(planner, ...)` | `Mppi` | Simulated states of the samples per step |
| `collectors.risk.decorating(metric, ...)` | `RiskMetric` | Risk values per evaluation |
| `collectors.obstacle_states.decorating(observer, ...)` | `ObstacleStateObserver` | Obstacle states before observation |
| `collectors.obstacle_observations.decorating(observer, ...)` | `ObstacleStateObserver` | Observed obstacle states |
| `collectors.obstacle_forecasts.decorating(provider, ...)` | `ObstacleStateProvider` | Predicted obstacle states |

Import `collectors` from the backend you use, such as `faran.numpy` or `faran.jax`.

Every collector takes an optional `transformer`, which converts the collected items into the data that the registry returns for the collector. To collect states, pass the function that builds the state sequence of your model, such as `types.augmented.state_sequence.of_states` for MPCC.

## Retention

By default, a collector keeps the item of every step. A collector created with `retention=collectors.retention.last(steps=n)` keeps only the items of the last `n` steps. The items of older steps are dropped, so that the memory of the dropped items can be released:

```python
from faran.numpy import collectors

sampler = collectors.samples.decorating(
    sampler, retention=collectors.retention.last(steps=1)
)
```

A registry needs the items of every step, so pyright reports an error when a collector that drops items is passed to `collectors.registry`. Since `collectors.rollouts` takes the samples of each step from the sample collector when the planner step returns, the sample collector of a rollout collector can have any retention.

## Reading Collected Items

`latest()` returns the item of the last step, and `tail(steps=n)` returns the items of the last `n` kept steps. The number of collected steps, dropped steps included, is `count`. A collector that keeps every step also has `head(steps=n)`, which returns the items of the first `n` steps.

## Usage

```python
from faran import metrics
from faran.numpy import collectors, types

planner = collectors.states.decorating(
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
