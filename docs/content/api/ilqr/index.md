---
status: draft
---

# ilqr

The iterative linear quadratic regulator (iLQR) is a gradient-based [MPC](../../guide/concepts/mpc.md) algorithm for trajectory planning[@Li2004][@Tassa2012].

/// live | Two-link arm tracking a circle

```python
--8<-- "docs/snippets/ilqr.py"
```

///

## Algorithm

A planner step starts from the initial state $\mathsf{x}_0$ and the nominal sequence $\bar{\mathbf{u}}$. The planner step simulates the nominal states $\bar{\mathbf{x}}$ with the [transition function](../model/index.md#transition-functions) $f_t$ of each time step $t$, and then repeats an iteration a fixed number of times. Each iteration consists of four stages.

1. At the nominal states and inputs, the transition function is approximated by a linear function, and the cost by a quadratic function[@Tassa2012]. The quadratic function contains only the second derivatives of the cost with respect to the state of one time step and with respect to the input of one time step. For a cost in which each term depends only on the state or only on the input of a single time step, the quadratic function is the second-order Taylor approximation of the cost.
2. The backward pass computes a feedforward input $\mathsf{k}_t$ and a feedback gain $\mathsf{K}_t$ for each time step with equation [](#equation-ilqr-gains), starting at the last time step[@Tassa2012].
3. The line search selects a step size $\alpha$ and decides whether the step size is accepted. For each step size that the line search evaluates, a trajectory is simulated with the inputs of equation [](#equation-ilqr-forward-pass)[@Tassa2012], and the cost of the trajectory is computed.
4. After the line search, the regularization $\mu$ is changed. When the line search accepts the step size, the states and inputs of the trajectory of the step size are the nominal states and inputs of the next iteration. Otherwise, the next iteration starts from the same nominal states and inputs[@Tassa2015].

/// equation | equation-ilqr-gains

$$
\mathsf{k}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_u, \qquad
\mathsf{K}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_{ux}
$$

- $Q_u$ and $Q_{uu}$ are the first and the second derivative of the approximate cost from time step $t$ to the end of the horizon with respect to the input $\mathsf{u}_t$.
- $Q_{ux}$ is the second derivative of the same cost with respect to $\mathsf{u}_t$ and the state $\mathsf{x}_t$.
- $\mu$ is the regularization.

///

/// equation | equation-ilqr-forward-pass

$$
\hat{\mathsf{x}}_0 = \mathsf{x}_0, \qquad
\hat{\mathsf{u}}_t = \bar{\mathsf{u}}_t + \alpha \, \mathsf{k}_t + \mathsf{K}_t \left(\hat{\mathsf{x}}_t - \bar{\mathsf{x}}_t\right), \qquad
\hat{\mathsf{x}}_{t+1} = f_t\!\left(\hat{\mathsf{x}}_t, \hat{\mathsf{u}}_t\right)
$$

- $\hat{\mathsf{x}}_t$ and $\hat{\mathsf{u}}_t$ are the state and the input of the trajectory at time step $t$.
- $\alpha$ is the step size.

///

When $Q_{uu} + \mu I$ is not positive definite, the backward pass fails, $\mu$ is increased, and the iteration returns to stage 2[@Tassa2012]. As soon as $\mu$ exceeds its upper bound, the iteration and all remaining iterations of the planner step leave the nominal states and inputs unchanged[@Tassa2015].

The input sequence after the last iteration is the optimal sequence. The nominal sequence of the next planner step is the optimal sequence shifted forward by the planning interval $P$[@Tassa2012], with the time steps at the end filled by the padding function.

## Creating a Planner

`ilqr.base` creates a planner from a [model](../model/index.md) and a [cost function](../costs/index.md). The model must provide a [transition function](../model/index.md#transition-functions), as the bicycle, unicycle, integrator and serial chain models do. For the parameters, see [`NumPyIlqr.create`](planner.md#faran.ilqr.basic.NumPyIlqr.create).

```python
from faran.numpy import ilqr, model, costs, types

planner = ilqr.base(
    model=model.serial.dynamical(...),
    cost_function=costs.combined(...),
    to_states=types.serial.state_batch.wrap,
    to_inputs=types.simple.control_input_batch.create,
)
```

## Derivatives, Regularization and Line Search

The [derivative provider](derivatives.md), the [regularization](regularization.md) and the [line search](line-search.md) of a planner can be replaced.

```python
from faran.numpy import ilqr, types

planner = ilqr.base(
    model=arm,
    cost_function=cost_function,
    to_states=types.serial.state_batch.wrap,
    to_inputs=types.simple.control_input_batch.create,
    regularization=ilqr.regularization.adaptive(minimum=1e-4, maximum=1e8),
    line_search=ilqr.line_search.parallel(step_sizes=[1.0, 0.5, 0.25, 0.125]),
)
```

## Planning Loop

```python
state = initial_state
nominal = initial_nominal_input

for step in range(max_steps):
    control = planner.step(nominal_input=nominal, initial_state=state)
    state = dynamics.step(inputs=control.optimal, state=state)
    nominal = control.nominal
```

`planner.step()` returns an [`IlqrControl`](planner.md#faran.types.IlqrControl).

## Ilqr Protocol

::: faran.types.Ilqr
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
