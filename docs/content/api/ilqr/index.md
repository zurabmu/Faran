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

A planner step starts from the initial state $\mathsf{x}_0$ and the nominal sequence $\bar{\mathbf{u}}$. The planner step simulates the nominal states $\bar{\mathbf{x}}$ with the [transition function](../model/index.md#transition-functions) $f_t$ of each time step $t$, and then repeats an iteration a fixed number of times. Each iteration consists of three stages[@Tassa2012].

1. In the [approximation](#approximation), the planning problem is approximated around the nominal states and inputs by a problem with linear dynamics and a quadratic cost[@Li2004].
2. The [backward pass](#backward-pass) solves the approximate problem by dynamic programming.
3. The [line search](#line-search) selects a step size by the costs of the trajectories that are simulated for different step sizes.

The input sequence after the last iteration is the optimal sequence. The nominal sequence of the next planner step is the optimal sequence[@Tassa2012], shifted forward by the planning interval $P$, with the time steps at the end filled by the padding function.

### Approximation

The derivatives of the transition function and the cost at the nominal states and inputs are computed by the [derivative provider](derivatives.md). The linear dynamics of the approximate problem are the first-order Taylor approximation of the transition function. Of the second derivatives of the cost $J$ of the states and inputs, the quadratic cost of the approximate problem contains only $\partial^2 J / \partial \mathsf{x}_t^2$ and $\partial^2 J / \partial \mathsf{u}_t^2$ of each time step $t$. For a cost in which each term depends only on the state or only on the input of a single time step, all other second derivatives are zero, and the quadratic cost is the second-order Taylor approximation of the cost.

### Backward Pass

The backward pass computes a feedforward input $\mathsf{k}_t$ and a feedback gain $\mathsf{K}_t$ for each time step with equation [](#equation-ilqr-gains)[@Tassa2012].

/// equation | equation-ilqr-gains

$$
\mathsf{k}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_u, \qquad
\mathsf{K}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_{ux}
$$

- $\mathsf{k}_t$ is the feedforward input of time step $t$.
- $\mathsf{K}_t$ is the feedback gain of time step $t$.
- $Q_u$ is the first derivative of the approximate cost from time step $t$ to the end of the horizon with respect to the input $\mathsf{u}_t$.
- $Q_{uu}$ is the second derivative of the same cost with respect to $\mathsf{u}_t$.
- $Q_{ux}$ is the second derivative of the same cost with respect to $\mathsf{u}_t$ and the state $\mathsf{x}_t$.
- $\mu$ is the [regularization](#regularization).
- $I$ is the identity matrix.

///

The approximate cost from time step $t$ to the end of the horizon depends on the feedforward inputs and the feedback gains of the later time steps. For this reason, the backward pass starts at the last time step[@Tassa2012].

### Line Search

The trajectory of a step size $\alpha$ is simulated with the inputs of equation [](#equation-ilqr-forward-pass)[@Tassa2012].

/// equation | equation-ilqr-forward-pass

$$
\hat{\mathsf{x}}_0 = \mathsf{x}_0, \qquad
\hat{\mathsf{u}}_t = \bar{\mathsf{u}}_t + \alpha \, \mathsf{k}_t + \mathsf{K}_t \left(\hat{\mathsf{x}}_t - \bar{\mathsf{x}}_t\right), \qquad
\hat{\mathsf{x}}_{t+1} = f_t\!\left(\hat{\mathsf{x}}_t, \hat{\mathsf{u}}_t\right)
$$

- $\hat{\mathsf{x}}_t$ is the state of the trajectory at time step $t$.
- $\mathsf{x}_0$ is the initial state.
- $\hat{\mathsf{u}}_t$ is the input of the trajectory at time step $t$.
- $\bar{\mathsf{u}}_t$ is the nominal input at time step $t$.
- $\alpha$ is the step size.
- $\mathsf{k}_t$ is the feedforward input of equation [](#equation-ilqr-gains).
- $\mathsf{K}_t$ is the feedback gain of equation [](#equation-ilqr-gains).
- $\bar{\mathsf{x}}_t$ is the nominal state at time step $t$.
- $f_t$ is the transition function of time step $t$.

///

When the [line search](line-search.md) accepts the selected step size, the states and inputs of the selected trajectory are the nominal states and inputs of the next iteration. Otherwise, the next iteration starts from the same nominal states and inputs[@Tassa2015].

### Regularization

With the term $\mu I$ in equation [](#equation-ilqr-gains), a quadratic cost on the change of the inputs is added to the approximate problem[@Tassa2012]. When $Q_{uu} + \mu I$ is not positive definite, the backward pass fails, $\mu$ is increased, and the backward pass is repeated[@Tassa2012]. After the line search, $\mu$ is changed for the next iteration by the rule of the [regularization](regularization.md). As soon as $\mu$ exceeds its upper bound, the nominal states and inputs are not changed by the iteration or by any remaining iteration of the planner step[@Tassa2015].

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
