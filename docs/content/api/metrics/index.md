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

state_collector = collectors.states.planner.decorating(planner, transformer=...)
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

## Namespaces

The metrics of a registry must have different names. To register several metrics of the same kind, put each metric in a namespace with `metrics.prefixed`:

```python
registry = metrics.registry(
    elbow_error := metrics.prefixed(
        "elbow", metrics.planar_pose_tracking_error(frame=elbow, ...)
    ),
    tip_error := metrics.prefixed(
        "tip", metrics.planar_pose_tracking_error(frame=tip, ...)
    ),
    collectors=collectors.registry(state_collector),
)

registry.get(elbow_error)
registry.get("tip/planar-pose-tracking-error")
```

Namespaces can be nested, and `metrics.prefixed("arm", metrics.prefixed("tip", metric))` is named `arm/tip/<name of metric>`.

## Live Evaluation

A metric can be read while a simulation runs, for example after every step:

```python
for step in range(horizon):
    state_collector.step(nominal_input=nominal, initial_state=state)
    obstacle_collector.observe(obstacle_states)

    if registry.get(collision_metric).collision_detected:
        break
```

## Custom Metrics

A custom metric implements the `Metric` protocol, and the measurements of the metric implement `Measurements`. The registry passes only the new steps to `measure`, and joins the measurements with `append`. A measurement that depends on the time of a step uses `data.steps`, the step of each item in the data.

For example, a metric of the highest speed of a bicycle model measures the speed at each step:

```python
from dataclasses import dataclass

import numpy as np
from faran import SimulationData, access
from faran.types import Array
from jaxtyping import Float


@dataclass(frozen=True)
class SpeedMeasurements:
    speeds: Float[Array, " T"]

    def append(self, later: "SpeedMeasurements") -> "SpeedMeasurements":
        return SpeedMeasurements(np.concatenate([self.speeds, later.speeds]))


@dataclass(frozen=True)
class SpeedResult:
    highest: float


@dataclass(frozen=True)
class SpeedMetric:
    def measure(self, data: SimulationData) -> SpeedMeasurements:
        states = data(access.states.require())
        return SpeedMeasurements(np.asarray(states.batched().speed())[:, 0])

    def result(self, measurements: SpeedMeasurements) -> SpeedResult:
        return SpeedResult(highest=float(measurements.speeds.max()))

    @property
    def name(self) -> str:
        return "speed"
```

::: faran.types.Metric
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.Measurements
    options:
      show_root_heading: true
      heading_level: 3
