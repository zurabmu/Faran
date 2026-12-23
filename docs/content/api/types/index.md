---
status: draft
---

# types

The `types` module defines the protocols and types that are not specific to one component of Faran. [Conventions](../../guide/concepts/conventions.md) shows the dimension symbols and array shapes.

## Namespace Access

=== "NumPy"

    ```python
    from faran.numpy import types

    positions = types.positions(x=..., y=...)
    ```

=== "JAX"

    ```python
    from faran.jax import types

    positions = types.positions(x=..., y=...)
    ```

## State Protocols

::: faran.types.State
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.StateSequence
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.StateBatch
    options:
      show_root_heading: true
      heading_level: 3

## Control Protocols

::: faran.types.ControlInputSequence
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.ControlInputBatch
    options:
      show_root_heading: true
      heading_level: 3

## Time

Components that depend on time take a time configuration, `Time`. Create one `Time` and pass the same `Time` to each component.

`step_size` and `at` return floats and NumPy arrays in both backends. In `JaxTime`, `step_size_scalar` returns a JAX scalar, and `at` returns JAX arrays for JAX steps.

```python
from faran.numpy import types

time = types.time(step_size=0.1)
```

::: faran.types.Time
    options:
      show_root_heading: true
      heading_level: 3

/// backends

::: faran.types.time.basic.NumPyTime
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.types.time.accelerated.JaxTime
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - step_size_scalar
        - at

///

## Path Types

- [`Path`](../path/index.md)

::: faran.types.PathParameters
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.Positions
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.ReferencePoints
    options:
      show_root_heading: true
      heading_level: 3

## Cost Types

::: faran.types.Costs
    options:
      show_root_heading: true
      heading_level: 3

- [`CostFunction`](../costs/index.md), in [costs](../costs/index.md)

## Boundary Types

::: faran.types.BoundaryDistance
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.BoundaryDistanceExtractor
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.ExplicitBoundary
    options:
      show_root_heading: true
      heading_level: 3

## Model Types

- [`DynamicalModel`](../model/index.md), in [model](../model/index.md)
- [`NumPyTransitionModel`, `NumPyTransition`, `JaxTransitionModel` and `JaxTransition`](../model/index.md#transition-functions), in [model](../model/index.md)

## Planner Types

::: faran.types.Planner
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.PlannerControl
    options:
      show_root_heading: true
      heading_level: 3

## MPPI Types

- [`Mppi`](../mppi/index.md), in [mppi](../mppi/index.md)

::: faran.types.Sampler
    options:
      show_root_heading: true
      heading_level: 3

## iLQR Types

- [`Ilqr`](../ilqr/index.md#faran.types.Ilqr), in [ilqr](../ilqr/index.md)
- [`IlqrControl`](../ilqr/planner.md#faran.types.IlqrControl), in [ilqr](../ilqr/index.md)
- [`IlqrDebugData`](../ilqr/planner.md#faran.types.IlqrDebugData), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrDerivativeProvider`](../ilqr/derivatives.md#faran.types.NumPyIlqrDerivativeProvider), in [ilqr](../ilqr/index.md)
- [`JaxIlqrDerivativeProvider`](../ilqr/derivatives.md#faran.types.JaxIlqrDerivativeProvider), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrDerivatives`](../ilqr/derivatives.md#faran.types.NumPyIlqrDerivatives), in [ilqr](../ilqr/index.md)
- [`JaxIlqrDerivatives`](../ilqr/derivatives.md#faran.types.JaxIlqrDerivatives), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrRegularization`](../ilqr/regularization.md#faran.types.NumPyIlqrRegularization), in [ilqr](../ilqr/index.md)
- [`JaxIlqrRegularization`](../ilqr/regularization.md#faran.types.JaxIlqrRegularization), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrLineSearch`](../ilqr/line-search.md#faran.types.NumPyIlqrLineSearch), in [ilqr](../ilqr/index.md)
- [`JaxIlqrLineSearch`](../ilqr/line-search.md#faran.types.JaxIlqrLineSearch), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrSearchDirection`](../ilqr/line-search.md#faran.types.NumPyIlqrSearchDirection), in [ilqr](../ilqr/index.md)
- [`JaxIlqrSearchDirection`](../ilqr/line-search.md#faran.types.JaxIlqrSearchDirection), in [ilqr](../ilqr/index.md)
- [`NumPyIlqrStepSizeSelection`](../ilqr/line-search.md#faran.types.NumPyIlqrStepSizeSelection), in [ilqr](../ilqr/index.md)
- [`JaxIlqrStepSizeSelection`](../ilqr/line-search.md#faran.types.JaxIlqrStepSizeSelection), in [ilqr](../ilqr/index.md)

## Compilation

<!-- TODO: One sentence on what these are for, linking to [Compiling Your Own Functions](../../guide/backends.md#compiling-your-own-functions). -->

::: faran.mppi.register
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.pytree
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.UntracedStateError
    options:
      show_root_heading: true
      heading_level: 3
