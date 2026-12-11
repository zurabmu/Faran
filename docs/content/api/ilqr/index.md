---
status: draft
---

# ilqr

The iterative linear quadratic regulator (iLQR) is a gradient-based [MPC](../../guide/concepts/mpc.md) algorithm for trajectory planning[@Li2004][@Tassa2012]. The iLQR planner is available only in `faran.jax`.

## Algorithm

A planner step starts from the initial state $\mathsf{x}_0$ and the nominal sequence $\bar{\mathbf{u}}$. The planner step simulates the nominal states $\bar{\mathbf{x}}$ with the [transition](../model/index.md#transitions) $f_t$ of each time step $t$, and then repeats an iteration a fixed number of times. Each iteration consists of four stages.

1. The derivatives of the transitions and the cost are computed at the nominal states and inputs. With the derivatives, the transitions are approximated by linear functions and the cost by a quadratic function. The second derivatives of the cost between the states or inputs of different time steps are left out, as are the second derivatives between states and inputs. The control smoothing cost, for example, has second derivatives between the inputs of consecutive time steps.
2. The backward pass computes a feedforward input $\mathsf{k}_t$ and a feedback gain $\mathsf{K}_t$ for each time step with equation [](#equation-ilqr-gains), starting at the last time step.
3. One rollout is simulated for each step size $\alpha$ of the line search, with the inputs of equation [](#equation-ilqr-rollout), and the cost of each rollout is computed.
4. The line search selects a rollout and decides whether the rollout is accepted. The states and inputs of an accepted rollout are the nominal states and inputs of the next iteration.

/// equation | equation-ilqr-gains

$$
\mathsf{k}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_u, \qquad
\mathsf{K}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_{ux}
$$

- $Q_u$ and $Q_{uu}$ are the first and the second derivative of the approximate cost from time step $t$ to the end of the horizon with respect to the input $\mathsf{u}_t$.
- $Q_{ux}$ is the second derivative of the same cost with respect to $\mathsf{u}_t$ and the state $\mathsf{x}_t$.
- $\mu$ is the regularization.

///

/// equation | equation-ilqr-rollout

$$
\hat{\mathsf{x}}_0 = \mathsf{x}_0, \qquad
\hat{\mathsf{u}}_t = \bar{\mathsf{u}}_t + \alpha \, \mathsf{k}_t + \mathsf{K}_t \left(\hat{\mathsf{x}}_t - \bar{\mathsf{x}}_t\right), \qquad
\hat{\mathsf{x}}_{t+1} = f_t\!\left(\hat{\mathsf{x}}_t, \hat{\mathsf{u}}_t\right)
$$

- $\hat{\mathsf{x}}_t$ and $\hat{\mathsf{u}}_t$ are the state and the input of the rollout at time step $t$.
- $\alpha$ is the step size.

///

The regularization $\mu$ decreases when the line search accepts a rollout. When the line search accepts no rollout, or $Q_{uu} + \mu I$ is not positive definite, $\mu$ increases and the iteration returns to stage 2. An iteration ends without changing the nominal states and inputs when an increase puts $\mu$ above its upper bound.

The input sequence after the last iteration is the optimal sequence. The nominal sequence of the next planner step is the optimal sequence shifted forward by the planning interval $P$, with the time steps at the end filled by the padding function.

## Creating a Planner

`ilqr.base` creates a planner from a [model](../model/index.md) and a [cost function](../costs/index.md). The model must offer a [transition](../model/index.md#transitions), as the JAX models do. For the parameters, see [`JaxIlqr.create`](#faran.ilqr.accelerated.JaxIlqr.create).

```python
from faran.jax import ilqr, model, costs, types

planner = ilqr.base(
    model=model.serial.dynamical(...),
    cost_function=costs.combined(...),
    to_states=types.serial.state_batch.wrap,
    to_inputs=types.simple.control_input_batch.create,
)
```

## Derivatives, Regularization and Line Search

`ilqr.base` takes any [`IlqrDerivativeProvider`](#faran.types.IlqrDerivativeProvider) as `derivatives`, any [`IlqrRegularization`](#faran.types.IlqrRegularization) as `regularization` and any [`IlqrLineSearch`](#faran.types.IlqrLineSearch) as `line_search`. The defaults are these:

- `ilqr.derivatives.automatic` computes the derivatives with automatic differentiation in JAX.
- `ilqr.regularization.adaptive` starts $\mu$ at zero in each planner step and changes $\mu$ as Tassa, Erez and Todorov describe[@Tassa2012].
- `ilqr.line_search.parallel` selects the rollout with the lowest cost among the rollouts of a fixed set of step sizes. The selected rollout is accepted when the cost of the rollout is lower than the cost of the nominal states and inputs.

A derivative provider written for a specific model is useful when the model clips its inputs, because the derivative with respect to a clipped input is zero when the derivative is computed with automatic differentiation.

```python
from faran.jax import ilqr, types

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

`planner.step()` returns an [`IlqrControl`](#faran.types.IlqrControl).

## Reference

::: faran.ilqr.accelerated.JaxIlqr
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create
        - step

::: faran.types.Ilqr
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrControl
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrDebugData
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrDerivativeProvider
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrDerivatives
    options:
      show_root_heading: true
      heading_level: 3

::: faran.ilqr.accelerated.JaxAutomaticDifferentiation
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.types.IlqrRegularization
    options:
      show_root_heading: true
      heading_level: 3

::: faran.ilqr.accelerated.JaxAdaptiveRegularization
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

::: faran.types.IlqrLineSearch
    options:
      show_root_heading: true
      heading_level: 3

::: faran.types.IlqrStepSizeSelection
    options:
      show_root_heading: true
      heading_level: 3

::: faran.ilqr.accelerated.JaxParallelLineSearch
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - create

\bibliography
