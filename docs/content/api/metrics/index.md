---
status: draft
---

# metrics

A metric evaluates a simulation from the data that [collectors](../collectors/index.md) record. Metrics are registered in a `MetricRegistry`, which computes each metric only when the result is requested.

## Available Metrics

| Metric | Factory | Result Type | Description |
|--------|---------|-------------|-------------|
| [Collision](#collision) | `metrics.collision(...)` | `CollisionMetricResult` | Minimum distances and collision flags |
| [Task Completion](#task-completion) | `metrics.task_completion(...)` | `TaskCompletionMetricResult` | Goal arrival, stretch ratio, progress |
| [MPCC Error](#mpcc-error) | `metrics.mpcc_error(...)` | `MpccErrorMetricResult` | Contouring and lag tracking errors |
| [Planar Pose Tracking Error](#planar-pose-tracking-error) | `metrics.planar_pose_tracking_error(...)` | `PlanarPoseTrackingErrorMetricResult` | Distance of a frame to a pose trajectory |
| [Constraint Violation](#constraint-violation) | `metrics.constraint_violation(...)` | `ConstraintViolationMetricResult` | Boundary distance and violations |
| [Comfort](#comfort) | `metrics.comfort(...)` | `ComfortMetricResult` | Lateral acceleration and jerk |
| [Energy](#energy) | `metrics.energy(...)` | `EnergyMetricResult` | Kinetic, potential and total energy |
| [Momentum](#momentum) | `metrics.momentum(...)` | `MomentumMetricResult` | Linear momentum |

## Setup

```python
from faran import metrics
from faran.numpy import collectors

state_collector = collectors.states.decorating(planner, transformer=...)
obstacle_collector = collectors.obstacle_states.decorating(observer)

registry = metrics.registry(
    collision_metric := metrics.collision(
        distance_threshold=0.5, distance=distance_extractor,
    ),
    task_metric := metrics.task_completion(
        reference=reference, distance_threshold=2.0,
        time_step_size=0.1, position_extractor=position_extractor,
    ),
    collectors=collectors.registry(state_collector, obstacle_collector),
)
```

## Collision

[`CollisionMetric`](available.md#faran.metrics.collision.CollisionMetric) documents the parameters, and [`CollisionMetricResult`](available.md#faran.metrics.collision.CollisionMetricResult) documents the fields of the result.

## Task Completion

The goal of the task completion metric is the end of the reference path. For the parameters, see [`TaskCompletionMetric`](available.md#faran.metrics.task.TaskCompletionMetric), and for the fields of the result, see [`TaskCompletionMetricResult`](available.md#faran.metrics.task.TaskCompletionMetricResult).

## MPCC Error

The MPCC error metric is for [MPCC](../../guide/concepts/mpcc.md) planners and takes the contouring and lag costs that `mppi.mpcc(...)` returns. The parameters are listed under [`MpccErrorMetric`](available.md#faran.metrics.error.MpccErrorMetric), and the fields of the result are listed under [`MpccErrorMetricResult`](available.md#faran.metrics.error.MpccErrorMetricResult).

## Planar Pose Tracking Error

The tracked frame can be any planar frame of the states, such as the tip of a serial chain. [`PlanarPoseTrackingErrorMetric`](available.md#faran.metrics.error.PlanarPoseTrackingErrorMetric) and [`PlanarPoseTrackingErrorMetricResult`](available.md#faran.metrics.error.PlanarPoseTrackingErrorMetricResult) document the parameters and the fields of the result.

## Constraint Violation

A violation is a time step at which the vehicle is outside the corridor. The parameters of the metric are in [`ConstraintViolationMetric`](available.md#faran.metrics.constraint.ConstraintViolationMetric), and the fields of the result are in [`ConstraintViolationMetricResult`](available.md#faran.metrics.constraint.ConstraintViolationMetricResult).

## Comfort

The lateral acceleration and jerk are computed from the lateral deviations from the reference path by finite differences. [`ComfortMetric`](available.md#faran.metrics.comfort.ComfortMetric) documents the parameters, and the fields of the result are described in [`ComfortMetricResult`](available.md#faran.metrics.comfort.ComfortMetricResult).

## Energy

Reports the kinetic, potential and total energy of each collected state, as measured by a model such as the [serial chain model](../model/serial.md#quantities). The parameters are described at [`EnergyMetric`](available.md#faran.metrics.energy.EnergyMetric), and the result fields at [`EnergyMetricResult`](available.md#faran.metrics.energy.EnergyMetricResult).

## Momentum

Reports the linear momentum of each collected state, as measured by a model such as the [serial chain model](../model/serial.md#quantities). The parameters are described at [`MomentumMetric`](available.md#faran.metrics.momentum.MomentumMetric), and the result fields at [`MomentumMetricResult`](available.md#faran.metrics.momentum.MomentumMetricResult).

## Live Evaluation

When a collector records new data, the registry discards the computed results. The next call to `registry.get` then computes the metric again from all collected data.

```python
for step in range(horizon):
    state_collector.step(temperature=50.0, nominal_input=nominal, initial_state=state)
    obstacle_collector.observe(obstacle_states)

    if registry.get(collision_metric).collision_detected:
        break
```
