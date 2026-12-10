---
status: draft
---

# Gotchas

This page describes known limitations and behaviors that are easy to miss. If you find a problem that is not described here, please [open an issue](https://gitlab.com/risk-metrics/faran/-/issues).

## JAX Is Not Installed by Default

`pip install faran` installs the NumPy backend only. Importing from `faran.jax` without JAX installed raises `ModuleNotFoundError`.

**Workaround:** Install `faran[jax]`, or `faran[cuda]` for GPU support. See [Backends](../backends.md).

## The First JAX Planner Step Is Slow

The JAX backend compiles a planner step the first time the step runs, so the first call takes much longer than later calls. JAX compiles again whenever the shapes of the arrays change, for example when you change the number of rollouts or the horizon.

**Workaround:** Keep array shapes fixed between steps, and leave the first step out when you measure how long a step takes.

## A Compiled Function Must Receive Every Component It Uses

A function compiled with `nnx.jit` raises `UntracedStateError` when the function reads a component that is not passed in as an argument, for example a component read through a closure.

**Workaround:** Register the component with `register`, and pass the component to the compiled function as an argument. See [Compiling Your Own Functions](../backends.md#compiling-your-own-functions).

## JAX Computes in 32-bit Floats by Default

JAX uses 32-bit floats unless 64-bit floats are enabled, while NumPy uses 64-bit floats. The two backends can therefore give slightly different results for the same inputs.

**Workaround:** If you need the same precision as the NumPy backend, enable 64-bit floats with `jax.config.update("jax_enable_x64", True)` before you create any components.

## The Number of Obstacles Is Fixed

The obstacle count of an obstacle state history is set when the history is created. An obstacle that is not observed at a time step has `NaN` as the state. Distance functions treat such an obstacle as infinitely far away, so the obstacle adds no collision cost.

**Workaround:** Create the history with the largest number of obstacles you expect, and leave the states of the obstacles that are not present as `NaN`.

## No Planner Uses Gradients

Faran has no gradient-based planner, and gradients of the JAX cost functions are not tested. Some cost functions, for example the collision costs, may not have useful gradients for `jax.grad`.

**Workaround:** Use the sampling-based [MPPI planner](../../api/mppi/index.md#mppi), which does not need gradients.

## SAT Distance Is Two-Dimensional and Uses One Ego Polygon

The SAT distance (`distance.sat`) works only with convex polygons in the plane. Each polygon is placed by an x and y position and a heading. The ego vehicle is described by a single polygon.

**Workaround:** There is no workaround, but you can open [a feature request](https://gitlab.com/risk-metrics/faran/-/issues).
