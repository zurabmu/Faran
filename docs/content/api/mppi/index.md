---
status: draft
---

# mppi

MPPI (Model Predictive Path Integral) is a sampling-based [MPC](../../guide/concepts/mpc.md) algorithm for trajectory planning[@Williams2015][@Williams2016]. For background on trajectory planning and MPC, see the [guide](../../guide/concepts/planning.md).

## Algorithm

Algorithm [](#algorithm-mppi) shows the pseudocode for a single MPPI planning step.

/// algorithm | algorithm-mppi
    name: MPPI planner step

1. **for** $m = 1, \dots, M$

    1. $\mathbf{u}_m \gets \text{sample}(\mathbf{u}, \boldsymbol{\mathcal{Z}})$

        A control sequence for the rollout is drawn from the sampling distribution around the nominal sequence.

    1. $\mathbf{x}_m \gets \text{simulate}(\mathbf{u}_m, \mathsf{x}_0, f)$

        The model predicts the states of the rollout from the initial state and the sampled control sequence.

    1. $\mathbf{J}_m \gets \mathbf{J}(\mathbf{u}_m, \mathbf{x}_m)$

        The cost function maps the states and control inputs of the rollout to the cost of the rollout.

1. $w_1, \dots, w_M \gets$ equation [](#equation-mppi-weights) $(\mathbf{J}_1, \dots, \mathbf{J}_M, \lambda)$

    Each rollout gets a softmax weight that depends on the costs of all rollouts.

1. $\mathbf{u}_{\text{opt}} \gets$ equation [](#equation-mppi-control) $(w_1, \dots, w_M, \mathbf{u}_1, \dots, \mathbf{u}_M)$

    To get the optimal control sequence, the weighted average of the sampled control sequences is passed through the [filter](filter.md).

1. shift the updated $\mathbf{u}$ by $P$ time steps

    For the next planner step, the nominal sequence is updated with the optimal control sequence and shifted forward by $P$ time steps. The last $P$ time steps are then set to zero.

1. **return** $\mathbf{u}_{\text{opt}}, \mathbf{u}$

Input

- $\mathsf{x}_0$ is the initial state.
- $\mathbf{u}$ is the nominal sequence.
- $f$ is the dynamical model.
- $\mathbf{J}$ is the cost function.
- $\boldsymbol{\mathcal{Z}}$ is the sampling distribution.
- $M$ is the rollout count.
- $P$ is the planning interval.
- $\lambda$ is the temperature.

Output

- $\mathbf{u}_{\text{opt}}$ is the optimal control sequence.
- $\mathbf{u}$ is the nominal sequence of the next planner step.

///

/// equation | equation-mppi-weights

$$
\begin{aligned}
w_m &= \frac{1}{\eta} \exp\!\left(-\frac{1}{\lambda}(\mathbf{J}_m - \mathbf{J}_{\min})\right), \\
\eta &= \sum_{m=1}^{M} \exp\!\left(-\frac{1}{\lambda}(\mathbf{J}_m - \mathbf{J}_{\min})\right)
\end{aligned}
$$

- $w_m$ is the softmax weight of rollout $m$.
- $\mathbf{J}_m$ is the cost of rollout $m$.
- $\mathbf{J}_{\min}$ is the minimum cost across all rollouts.
- $\lambda$ is the temperature. A lower temperature gives more weight to the rollouts with a low cost.
- $\eta$ is the normalization constant.

///

/// equation | equation-mppi-control

$$
\mathbf{u}_{\text{opt}} = \text{filter}\!\left(\sum_{m=1}^{M} w_m \, \mathbf{u}_m\right)
$$

- $\mathbf{u}_{\text{opt}}$ is the optimal control sequence.
- $\mathbf{u}_m$ is the control sequence of rollout $m$.
- $\text{filter}$ is the [filter](filter.md) applied to the weighted average.

///

After the planner step, the first $P$ control inputs of $\mathbf{u}_{\text{opt}}$ are executed.

## Configuration Levels

The factory functions provide increasing levels of abstraction.

### `mppi.base`

`mppi.base` creates a planner from a [model](../model/index.md), a [cost function](../costs/index.md), a [sampler](../sampler/index.md) and a [temperature provider](planner.md#temperature). For the parameters, see [`NumPyMppi.create`](planner.md#faran.mppi.basic.NumPyMppi.create).

```python
from faran.numpy import mppi, model, sampler, costs, types, temperature
import numpy as np

planner = mppi.base(
    model=model.bicycle.dynamical(time=types.time(step_size=0.1), wheelbase=2.5),
    cost_function=costs.combined(...),
    sampler=sampler.gaussian(
        standard_deviation=np.array([0.5, 0.05]),
        rollout_count=256,
        to_batch=types.bicycle.control_input_batch.create,
        seed=42,
    ),
    temperature=temperature.constant(50.0),
)
```

### `mppi.augmented`

`mppi.augmented` creates a planner whose state joins the states of a physical and a virtual model. The virtual model extends the state, for example with the path parameter of [MPCC](../../guide/concepts/mpcc.md). For the parameters, see [`NumPyAugmentedMppi.create`](planner.md#faran.states.augmented.mppi.basic.NumPyAugmentedMppi.create).

```python
from faran.numpy import mppi, model, sampler, costs, types, temperature
import numpy as np

setup = mppi.augmented(
    models=(physical_model, virtual_model),
    samplers=(physical_sampler, virtual_sampler),
    cost=costs.combined(...),
    temperature=temperature.constant(50.0),
    state=types.augmented.state,
    state_sequence=types.augmented.state_sequence,
    state_batch=types.augmented.state_batch,
    input_batch=types.augmented.control_input_batch,
)
planner = setup.mppi
```

### `mppi.mpcc`

`mppi.mpcc` is the factory with the highest level of abstraction, for [MPCC](../../guide/concepts/mpcc.md) path following. The planner that `mppi.mpcc` creates augments the state with the path parameter $\phi$ and adds the [contouring, lag and progress costs](../costs/tracking.md) to the given costs. For the parameters and the return value, see [`NumPyMpccMppi.create`](planner.md#faran.mpcc.basic.NumPyMpccMppi.create).

```python
from faran.numpy import mppi, model, sampler, costs, types, extract, filters, temperature
from numtypes import array

time = types.time(step_size=0.1)
planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(
        time=time, wheelbase=2.5,
        speed_limits=(0.0, 15.0), steering_limits=(-0.5, 0.5),
        acceleration_limits=(-3.0, 3.0),
    ),
    time=time,
    sampler=sampler.gaussian(
        standard_deviation=array([0.5, 0.2], shape=(2,)),
        rollout_count=256,
        to_batch=types.bicycle.control_input_batch.create,
        seed=42,
    ),
    temperature=temperature.constant(50.0),
    costs=(
        costs.comfort.control_smoothing(weights=array([5.0, 20.0, 5.0], shape=(3,))),
    ),
    reference=reference,
    position_extractor=extract.from_physical(extract.planar.positions()),
    config={
        "weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0},
        "virtual": {"velocity_limits": (0.0, 15.0)},
    },
    filter_function=filters.savgol(window_length=11, polynomial_order=3),
)
```

#### MPCC Configuration Defaults

[`NumPyMpccWeightConfig`](planner.md#faran.mpcc.basic.NumPyMpccWeightConfig) and [`NumPyMpccVirtualStateConfig`](planner.md#faran.mpcc.basic.NumPyMpccVirtualStateConfig) describe the keys of the `config` dictionary.

## Planning Loop

```python
state = initial_state
nominal = initial_nominal_input

for step in range(max_steps):
    control = planner.step(nominal_input=nominal, initial_state=state)
    state = dynamics.step(inputs=control.optimal, state=state)
    nominal = control.nominal
```

`planner.step()` returns a [`Control`](planner.md#faran.types.Control).

## Mppi Protocol

::: faran.types.Mppi
    options:
      show_root_heading: true
      heading_level: 3

\bibliography
