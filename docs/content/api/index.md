---
status: draft
---

# API Reference

Each module page describes the factory functions, protocols and types of one part of Faran.

## Modules

| Module | Purpose |
|--------|---------|
| [`mppi`](mppi/index.md) | MPPI planner configuration and execution |
| [`ilqr`](ilqr/index.md) | iLQR planner configuration and execution |
| [`model`](model/index.md) | Dynamical models (bicycle, unicycle, integrator) |
| [`estimation`](estimation/index.md) | State estimation filters (KF, EKF, UKF, finite difference) |
| [`costs`](costs/index.md) | Cost functions (tracking, safety, comfort, risk) |
| [`sampler`](sampler/index.md) | Control input samplers (Gaussian, Halton) |
| [`path`](path/index.md) | Reference paths (line, waypoints) |
| [`trajectory`](trajectory/pose.md) | Trajectories over time (planar pose) |
| [`boundary`](boundary/index.md) | Drivable corridor constraints |
| [`obstacles`](obstacles/index.md) | Obstacle states, distances and pose sampling |
| [`predictor`](predictor/index.md) | Obstacle motion prediction |
| [`collectors`](collectors/index.md) | Collection of simulation data |
| [`metrics`](metrics/index.md) | Metrics that evaluate a finished simulation |
| [`types`](types/index.md) | Protocols and type definitions |
| [`visualizer`](visualizer/index.md) | Interactive HTML visualizations |

## Backend Namespaces

All factory functions are accessed through backend namespaces:

```python
from faran.numpy import mppi, model, sampler, costs, path, boundary, types
from faran.jax import mppi, model, sampler, costs, path, boundary, types
```

The namespace of every backend offers the API of `faran.numpy`, and some backends offer more, such as the [iLQR](ilqr/index.md) planner of `faran.jax`. See [Backends](../guide/backends.md).

## Conventions

| Signed Distance | Meaning |
|-----------------|---------|
| Positive | Inside valid region |
| Zero | On boundary |
| Negative | Violation |

The [Conventions](../guide/concepts/conventions.md) page shows the dimension symbols and array shapes of the API.
