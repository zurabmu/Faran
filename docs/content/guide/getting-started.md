---
reading_time: true
---

# Getting Started

One goal of Faran is that you can start quickly on the problem you care about, instead of first building parts that others have built many times. A trajectory planner for simple path following is such a part, and this walkthrough sets up a working planner in about 15 minutes.

## Installation

Pick a backend. The visualizer is a separate package. Installing the visualizer is optional, but recommended.

<faran-install></faran-install>

## Your First Planner

We'll build a planner that uses a [kinematic bicycle model](../api/model/bicycle.md) to follow a reference path.

A simple way to configure such a planner is the [`mppi.mpcc()`](../api/mppi/index.md) factory. The factory assembles an [MPPI](../api/mppi/index.md#mppi) planner for the [MPCC formulation](concepts/mpcc.md) of an [MPC](concepts/mpc.md) problem, with contouring, lag and progress costs for path following.

The walkthrough shows the progress of the simulation with [tqdm](https://github.com/tqdm/tqdm), so install tqdm too:

```bash
pip install tqdm
```

### Setup

First, the planner needs a reference path. A simple reference path connects a few waypoints in 2D:

```python
--8<-- "docs/examples/01_basic_path_following.py:reference"

# Constants for the later steps
--8<-- "docs/examples/01_basic_path_following.py:constants"
```

The waypoints trace an S-shaped curve, which the visualization at the end of this walkthrough shows. The `path_length` parameter can be omitted, but a fixed length of the parameterization makes the weight of the progress cost easier to tune. [How MPCC Works](#how-mpcc-works) introduces the progress cost.

Now configure the planner to follow the reference path:

```python
--8<-- "docs/examples/01_basic_path_following.py:setup"
```

The `mppi.mpcc()` factory returns four objects:

| Object            | Description                                                                     |
|-------------------|---------------------------------------------------------------------------------|
| `planner`         | The MPPI planner. You call `.step()` to get the planned control inputs          |
| `augmented_model` | The full MPCC system dynamics                                                   |
| `contouring_cost` | Contouring cost, useful for error [evaluation metrics](../api/metrics/index.md) |
| `lag_cost`        | Lag cost, also for error [evaluation metrics](../api/metrics/index.md)          |

A plain [Gaussian sampler](../api/sampler/gaussian.md) samples the control perturbations, although other samplers can be used as well. A [Savitzky-Golay filter](../api/mppi/filter.md#savitzky-golay-filter) smooths the optimal control sequence, which makes the ride more comfortable. The `position_extractor` parameter may look unusual: the parameter defines what "position" means for the states of this setup. Faran components are kept general, so a few lines of code are sometimes needed to connect two components. Less configuration code is a [planned feature](features.md).

??? note "Why is the config a dict?"

    The `config` parameter configures the preset components that `mppi.mpcc()` uses. Unlike a configuration class, a dict needs no extra import. The dict is a `TypedDict`, so type checkers and editors still check and complete the keys.

After the planner is created, `create` also sets up two collectors and an error metric. A collector decorates a component and records the data that passes through the component. The registry at the end keeps the collectors and the metric in one place, where the results can be read.

### Simulation Loop

Next, run the planner in a loop. Each call to `planner.step()` returns the [control](../api/mppi/planner.md#control) of the current step, with two control sequences:

- `control.optimal`: the best control sequence for this step
- `control.nominal`: the shifted control sequence used to warm-start the next step

```python
--8<-- "docs/examples/01_basic_path_following.py:loop"
```

`run` calls a function that collects the simulation results for the visualization and the error analysis. Define the function and the `Result` class that the function returns:

```python
--8<-- "docs/examples/01_basic_path_following.py:result"

--8<-- "docs/examples/01_basic_path_following.py:extract"
```

Then create the planner and run the simulation:

```python
planner, augmented_model, registry, error_metric = create()
result = run(planner, augmented_model, registry, error_metric)
```

### Result

The loop stops when the path parameter reaches `GOAL_PROGRESS`, or after `STEP_LIMIT` steps. If you have [`faran-visualizer`](visualizer.md) installed, you can now create an interactive visualization:

```python
# Call this function with the `Result` object returned by `run()`
--8<-- "docs/examples/01_basic_path_following.py:visualize"
```

```python
# For example, like this:
import asyncio

asyncio.run(visualize(result))
```

Open the saved visualization with `faran-visualizer view mpcc-simulation/visualization.frn`. The visualization looks like this replay:

/// replay | Basic path following
    recording: doc-basic-path-following
    notebook: 01_basic_path_following

```python title="01_basic_path_following.py"
--8<-- "docs/examples/01_basic_path_following.py"
```

///

## How MPCC Works

MPCC augments the system state with a virtual path parameter $\phi$ that tracks progress along a [reference path](../api/path/index.md). Three [costs](../api/costs/index.md) define how the vehicle follows the reference path:

- **Contouring** penalizes the lateral deviation from the reference point at $\phi$.
- **Lag** penalizes the longitudinal offset between the reference point at $\phi$ and the vehicle.
- **Progress** rewards forward motion along the path ($\dot\phi > 0$).

The [Model Predictive Contouring Control](concepts/mpcc.md) page describes the augmented state and how the weights of the three costs change the tracking.

!!! tip "Need more control?"

    To use custom models, additional costs or other samplers, see [MPPI](../api/mppi/index.md#mppi).

## Next Steps

- **[Concepts](concepts/mpcc.md)**: Understand the MPCC formulation of an optimization problem.
- **[MPPI Planning](../api/mppi/index.md#mppi)**: Learn how MPPI solves MPC problems such as MPCC.
- **[Cost Functions](../api/costs/index.md)**: Add safety, comfort, or custom objectives beyond basic path tracking.
- **[Obstacles](../api/obstacles/index.md)**: Predict the motion of moving obstacles, and avoid collisions with the obstacles.
- **[Examples](examples/index.md)**: See complete example scenarios with interactive visualizations.
