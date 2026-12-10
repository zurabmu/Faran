---
status: draft
---

# ilqr

The iterative linear quadratic regulator (iLQR) is a gradient-based [MPC](../../guide/concepts/mpc.md) algorithm for trajectory planning[@Li2004][@Tassa2012]. The iLQR planner is only available in `faran.jax`, because the planner differentiates the model and the cost function with JAX.

## Algorithm

A planner step uses a dynamical model with a transition $f_t$ for each time step $t$, a cost function, a time horizon $T$, a planning interval $P$ and a number of iterations. The planner step simulates the nominal sequence $\bar{\mathbf{u}}$ from the initial state $\mathsf{x}_0$, which gives the nominal states $\bar{\mathbf{x}}$. Each iteration then proceeds in four stages.

1. Linearize each transition $f_t$ around $\bar{\mathsf{x}}_t$ and $\bar{\mathsf{u}}_t$, and approximate the cost by a quadratic function of the states and inputs. The derivatives are computed by automatic differentiation. Second derivatives that relate different time steps, such as those of the control smoothing cost, are left out.
2. Compute a feedforward input $\mathsf{k}_t$ and a feedback gain $\mathsf{K}_t$ for each time step, backward from the last time step, with equation [](#equation-ilqr-gains).
3. Simulate one rollout for each step size $\alpha$ of the line search with equation [](#equation-ilqr-rollout), and evaluate the cost of each rollout.
4. Let the line search select a rollout and decide whether the rollout is accepted. By default, the rollout with the lowest cost is selected, and the rollout is accepted when the cost is lower than the cost of the nominal states and inputs. The accepted rollout becomes the nominal trajectory of the next iteration. Otherwise, increase the regularization $\mu$ and return to stage 2.

/// equation | equation-ilqr-gains

$$
\mathsf{k}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_u, \qquad
\mathsf{K}_t = -\left(Q_{uu} + \mu I\right)^{-1} Q_{ux}
$$

- $Q_u$ is the derivative of the cost from time step $t$ onward with respect to $\mathsf{u}_t$.
- $Q_{uu}$ and $Q_{ux}$ are the second derivatives of the same cost with respect to $\mathsf{u}_t$, and with respect to $\mathsf{u}_t$ and $\mathsf{x}_t$.
- $\mu$ is the regularization, which keeps the matrix positive definite.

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

The regularization decreases after an accepted rollout, and increases when the matrix $Q_{uu} + \mu I$ is not positive definite or no rollout is accepted. By default, the regularization starts at zero in each planner step and changes as Tassa, Erez and Todorov describe[@Tassa2012]. When an increase takes the regularization above its upper bound, the iteration ends, and the nominal trajectory stays as it was.

The optimal sequence is the input sequence after the last iteration. The optimal sequence is shifted forward by $P$ time steps, and the time steps at the end are filled by the padding function, which gives the nominal sequence of the next planner step.

## Creating a Planner

`ilqr.base` creates a planner from a [model](../model/index.md) and a [cost function](../costs/index.md). The model must offer a [transition](../model/index.md#transitions) for each time step, as the JAX models do. `to_states` and `to_inputs` create the state and control input batches that the model and the cost function take. For the parameters, see [`JaxIlqr.create`](#faran.ilqr.accelerated.JaxIlqr.create).

```python
from faran.jax import ilqr, model, costs, types

planner = ilqr.base(
    model=model.serial.dynamical(...),
    cost_function=costs.combined(...),
    to_states=types.serial.state_batch.wrap,
    to_inputs=types.simple.control_input_batch.create,
)
```

## Regularization and Line Search

The regularization and the line search of a planner can be replaced. `ilqr.base` takes any [`IlqrRegularization`](#faran.types.IlqrRegularization) as `regularization` and any [`IlqrLineSearch`](#faran.types.IlqrLineSearch) as `line_search`. The default regularization, which `ilqr.regularization.adaptive` creates, follows the schedule of Tassa, Erez and Todorov[@Tassa2012]. The default line search, which `ilqr.line_search.parallel` creates, rolls out a fixed set of step sizes in one batch.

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
