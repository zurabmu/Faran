---
status: draft
---

# Backends

The backends of Faran have compatible APIs. To switch between the backends, change the import statements:

```python
# NumPy, for prototyping and debugging
from faran.numpy import mppi, model, sampler, costs, path, boundary, types

# JAX, for GPU acceleration and JIT compilation
from faran.jax import mppi, model, sampler, costs, path, boundary, types
```

Compatible means that all backends work with NumPy arrays. Every component accepts NumPy arrays as configuration, and every output can be converted to a NumPy array, as [Output Conversion](#output-conversion) shows. Most components exist in every backend and have the same API there. Some components and methods exist in only one backend, such as `register` and the [automatic differentiation](../api/ilqr/derivatives.md#automatic-differentiation) of iLQR in `faran.jax`, and the [central differences](../api/ilqr/derivatives.md#central-differences) of iLQR in `faran.numpy`.

## Consistency

All components in a pipeline must use the same backend. Mixing objects from `faran.numpy` and `faran.jax` causes errors.

## Output Conversion

`np.asarray()` converts results and inputs of any backend to NumPy arrays:

```python
import numpy as np

numpy_array = np.asarray(jax_control.optimal)
```

A conversion to NumPy is useful to serialize data, to compute something where speed does not matter, or for anything else that you use NumPy for.

## Compiling Your Own Functions

<!-- TODO: Explain when you would compile your own function over JAX components, and that JAX planners already compile each planning step without this. -->

```python
from flax import nnx
from faran.jax import obstacles, predictor, register, types

provider = obstacles.provider.predicting(
    predictor=predictor.static(horizon=10),
    history=types.obstacle_states_running_history.empty(
        creator=types.planar_obstacle_poses, horizon=1, obstacle_count=2
    ),
)
register(provider)


@nnx.jit
def forecast(provider):
    return provider()


provider.observe(observation)
forecast(provider)  # Predicts from the latest observation.
```

<!-- TODO: Explain the two requirements: register the component (and everything it references) with `register`, and pass it to the compiled function as an argument. Mention that state, such as the provider's history or a sampler's random key, carries over from one call to the next. -->

### `UntracedStateError`

<!-- TODO: Explain what the error means: a compiled function read the state of a component that it does not receive as an argument, for example through a closure, so the compiled function would keep using the value it saw when it was first compiled. -->

```python
@nnx.jit
def forecast_from_closure():
    return provider()  # Raises UntracedStateError.


@nnx.jit
def forecast(provider):
    return provider()  # Works: the provider is an argument.
```

### Components with State

<!-- TODO: Explain how to write your own component with state: declare the field as `pytree.Variable[T]`, create it with `pytree.variable(value)`, and read and write it with `get()` and `set()`. -->

```python
from dataclasses import dataclass
from faran import pytree

import jax


@dataclass(frozen=True)
class Counter:
    count: pytree.Variable[jax.Array]

    @staticmethod
    def create() -> "Counter":
        return Counter(count=pytree.variable(jax.numpy.array(0)))

    def increment(self) -> jax.Array:
        self.count.set(self.count.get() + 1)
        return self.count.get()
```
