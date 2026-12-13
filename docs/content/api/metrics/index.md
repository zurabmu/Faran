---
status: draft
---

# metrics

A metric evaluates a simulation from the data that [collectors](../collectors/index.md) record. Metrics are registered in a `MetricRegistry`, which computes each metric only when the result is requested.

## Available Metrics

The [Metric & Result Classes](available.md) page describes the parameters of each metric and the fields of each result.

| Metric | Factory | Result | Description |
|--------|---------|--------|-------------|
| [`CollisionMetric`](available.md#faran.metrics.collision.CollisionMetric) | `metrics.collision(...)` | [`CollisionMetricResult`](available.md#faran.metrics.collision.CollisionMetricResult) | Minimum distances and collision flags |
| [`TaskCompletionMetric`](available.md#faran.metrics.task.TaskCompletionMetric) | `metrics.task_completion(...)` | [`TaskCompletionMetricResult`](available.md#faran.metrics.task.TaskCompletionMetricResult) | Arrival at the end of the reference path, stretch ratio and progress |
| [`MpccErrorMetric`](available.md#faran.metrics.error.MpccErrorMetric) | `metrics.mpcc_error(...)` | [`MpccErrorMetricResult`](available.md#faran.metrics.error.MpccErrorMetricResult) | Contouring and lag errors of an [MPCC](../../guide/concepts/mpcc.md) planner, from the costs that `mppi.mpcc(...)` returns |
| [`PlanarPoseTrackingErrorMetric`](available.md#faran.metrics.error.PlanarPoseTrackingErrorMetric) | `metrics.planar_pose_tracking_error(...)` | [`PlanarPoseTrackingErrorMetricResult`](available.md#faran.metrics.error.PlanarPoseTrackingErrorMetricResult) | Distance of a planar frame, such as the tip of a serial chain, to a pose trajectory |
| [`ConstraintViolationMetric`](available.md#faran.metrics.constraint.ConstraintViolationMetric) | `metrics.constraint_violation(...)` | [`ConstraintViolationMetricResult`](available.md#faran.metrics.constraint.ConstraintViolationMetricResult) | Distance to the corridor boundary, and the time steps outside the corridor |
| [`ComfortMetric`](available.md#faran.metrics.comfort.ComfortMetric) | `metrics.comfort(...)` | [`ComfortMetricResult`](available.md#faran.metrics.comfort.ComfortMetricResult) | Lateral acceleration and jerk, from finite differences of the lateral deviation |
| [`EnergyMetric`](available.md#faran.metrics.energy.EnergyMetric) | `metrics.energy(...)` | [`EnergyMetricResult`](available.md#faran.metrics.energy.EnergyMetricResult) | Kinetic, potential and total energy, as measured by a model such as the [serial chain model](../model/serial.md#quantities) |
| [`MomentumMetric`](available.md#faran.metrics.momentum.MomentumMetric) | `metrics.momentum(...)` | [`MomentumMetricResult`](available.md#faran.metrics.momentum.MomentumMetricResult) | Linear momentum, as measured by a model such as the [serial chain model](../model/serial.md#quantities) |

## Setup

```python
from faran import metrics
from faran.numpy import collectors, types

state_collector = collectors.states.decorating(planner, transformer=...)
obstacle_collector = collectors.obstacle_states.decorating(observer)

registry = metrics.registry(
    collision_metric := metrics.collision(
        distance_threshold=0.5, distance=distance_extractor,
    ),
    task_metric := metrics.task_completion(
        reference=reference, distance_threshold=2.0,
        time=types.time(step_size=0.1), position_extractor=position_extractor,
    ),
    collectors=collectors.registry(state_collector, obstacle_collector),
)
```

## Live Evaluation

When a collector records new data, the registry discards the computed results. The next call to `registry.get` then computes the metric again from all collected data.

```python
for step in range(horizon):
    state_collector.step(temperature=50.0, nominal_input=nominal, initial_state=state)
    obstacle_collector.observe(obstacle_states)

    if registry.get(collision_metric).collision_detected:
        break
```
