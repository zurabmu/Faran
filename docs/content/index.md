---
hide:
  - navigation
  - toc
water: true
definition: true
---

<faran-stage></faran-stage>

/// hero

# Composable Trajectory Planning for Python

Build trajectory planners from modular components. Set up a working planner with one factory call, then replace the components that your problem needs.

[Get Started](guide/getting-started.md){ .faran-button .faran-button--primary }
[Examples](guide/examples/index.md){ .faran-button }
[Repository](https://gitlab.com/risk-metrics/faran){ .faran-button }

///

<div class="faran-home" markdown>

## Why Faran?

/// gallery

### Composable

Replace a cost function, sampler or dynamics model without changing the rest of the planner. Any two components can be combined whenever the combination makes sense.

```python
planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(...),
    sampler=sampler.halton(
        standard_deviation=[0.5, 0.05], rollout_count=256, knot_count=8, seed=42,
        to_batch=types.bicycle.control_input_batch.create,
    ),
    reference=reference,
    ...
)
```

### Comprehensive

Faran includes every part of a working planner: dynamics models, samplers, state estimation with Kalman filters, cost functions, obstacle tracking, risk metrics and motion prediction.

```python { .faran-imports-shown }
from faran.numpy import (
    mppi,       # planner factories
    model,      # bicycle, unicycle and integrator, with KF, EKF and UKF estimators
    sampler,    # Gaussian and Halton spline samplers
    costs,      # tracking, safety and comfort costs
    risk,       # risk metrics for uncertain obstacles
    obstacles,  # obstacle simulators and observers
    predictor,  # obstacle motion prediction
)
```

### Backend-Agnostic

Set up your planner with NumPy, then switch to JAX by changing one import line.

```diff
-from faran.numpy import mppi, model, sampler, path, types, extract
+from faran.jax import mppi, model, sampler, path, types, extract
```

### Tested

An extensive test suite covers every backend. The whole code is statically type checked, and `jaxtyping` with `beartype` checks the shapes of arrays at runtime. A planner that is configured wrongly fails early, with an error message that says what is wrong.

```python
type StateBatchArray = Float[Array, "T UnicycleD_x M"]
type ControlInputBatchArray = Float[Array, "T UnicycleD_u M"]
```

///

## Quick Start

The code sets up an [MPCC](guide/concepts/mpcc.md) planner that tracks a reference path with a [kinematic bicycle model](api/model/bicycle.md):

```python { .faran-imports-shown }
from faran.numpy import mppi, model, sampler, path, types, extract

reference = path.waypoints(
    points=[(0, 0), (10, 0), (20, 5), (30, 0), (40, -5), (50, 0)],
    path_length=35.0,
)

planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(
        time_step_size=0.1, wheelbase=2.5,
        speed_limits=(0.0, 15.0), steering_limits=(-0.5, 0.5),
        acceleration_limits=(-3.0, 3.0),
    ),
    sampler=sampler.gaussian(
        standard_deviation=[0.5, 0.05], rollout_count=256, seed=42,
        to_batch=types.bicycle.control_input_batch.create
    ),
    reference=reference,
    position_extractor=extract.from_physical(extract.planar.positions()),
    config={
        "weights": {"contouring": 100.0, "lag": 100.0, "progress": 1000.0},
        "virtual": {"velocity_limits": (0.0, 15.0)},
    },
)
```

[Full walkthrough](guide/getting-started.md){ .md-button }

## Explore the Docs

/// docs-map

- [Getting Started](guide/getting-started.md): Install Faran, build your first planner, and run a simulation loop.
- [User Guide](guide/concepts/index.md): Read the math of the algorithms and learn how the components work together.
- [Examples](guide/examples/index.md): Complete scenarios with interactive visualizations of path following, boundaries and obstacle avoidance.
- [API Reference](api/index.md): Detailed usage instructions for every component.
- [Gotchas & FAQ](guide/concepts/gotchas.md): Known limitations, common mistakes and workarounds.

Point at a section, and Faran's MPPI planner finds a path to the section. The planner runs in your browser with Pyodide.

///

## Backends

/// columns

Faran is designed so that you can focus on your research rather than on performance optimizations. All current and future backends have the same API, so you can prototype with any backend and switch to a faster backend later. [Backend Architecture](guide/backends.md) has the details. These backends are available:

| Backend   | Import                        | Best for                                                |
|-----------|-------------------------------|---------------------------------------------------------|
| **NumPy** | `from faran.numpy import ...` | Prototyping, debugging, parameter sweeps                |
| **JAX**   | `from faran.jax import ...`   | Performance, GPU acceleration, large-scale computations |

Components that you implement yourself may work with only one backend.

---

//// variants | Backend

///// variant | NumPy
    note: Prototyping and debugging

```python { .faran-imports-shown hl_lines="1" }
from faran.numpy import mppi, model, sampler, path, types, extract

reference = path.waypoints(
    points=[(0, 0), (10, 0), (20, 5), (30, 0), (40, -5), (50, 0)],
    path_length=35.0,
)

planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(time_step_size=0.1, wheelbase=2.5, ...),
    sampler=sampler.gaussian(standard_deviation=[0.5, 0.05], rollout_count=256, ...),
    reference=reference,
    ...
)
```

/////

///// variant | JAX
    note: Compiled, can run on the GPU

```python { .faran-imports-shown hl_lines="1" }
from faran.jax import mppi, model, sampler, path, types, extract

reference = path.waypoints(
    points=[(0, 0), (10, 0), (20, 5), (30, 0), (40, -5), (50, 0)],
    path_length=35.0,
)

planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(time_step_size=0.1, wheelbase=2.5, ...),
    sampler=sampler.gaussian(standard_deviation=[0.5, 0.05], rollout_count=256, ...),
    reference=reference,
    ...
)
```

/////

////

Only the highlighted import line differs. The rest of the code is the same for every backend.

///

!!! info "Under Active Development"

    Some features are still missing, [some gotchas](guide/concepts/gotchas.md) are known, and parts of the API may change. The [feature overview](guide/features.md) shows the available and the planned features.

<div class="acknowledgements" markdown>

**Acknowledgements** · Logo designed with input from [Ilia Valian](https://www.linkedin.com/in/ilia-valian/).

</div>

</div>
