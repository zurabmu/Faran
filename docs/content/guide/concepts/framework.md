---
reading_time: true
---

# Computational Framework

All Faran components compute in batches, so that the computations are fast. NumPy and JAX vectorize and parallelize batched operations, which makes the code easier to optimize. Batches also mean that components pass many high-dimensional arrays to each other. If you implement your own components, the conventions that Faran follows for these arrays can help:

- Arrays are always annotated with [jaxtyping](https://github.com/patrick-kidger/jaxtyping) types, so that the shapes can be read from the code, even where the shapes are not checked at runtime. In critical code paths, [beartype](https://beartype.readthedocs.io/en/latest/) checks the types at runtime.
- The time dimension, if there is one, is always the first dimension. Cost functions that compare states or inputs of different time steps are then easier to write. For example, `inputs[t] - inputs[t-1]` is the difference between the inputs of two consecutive time steps.
- The state or control input dimension, if there is one, is always the second dimension. The batch dimensions, such as rollouts, obstacles and prediction samples, come last, because single entries along a batch dimension are needed least often.

For example, MPPI passes `Float[Array, "T D_x M"]` states and `Float[Array, "T D_u M"]` inputs to a cost function, with the dimension symbols of the [conventions](conventions.md). The cost function returns `Float[Array, "T M"]` costs, one for each time step and rollout.
