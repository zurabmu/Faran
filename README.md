<p align="center">
    <a href="https://risk-metrics.gitlab.io/faran/">
        <img src="https://risk-metrics.gitlab.io/faran/assets/logo.svg" width="160" alt="Faran logo">
    </a>
</p>

[![Pipeline Status](https://gitlab.com/risk-metrics/faran/badges/main/pipeline.svg)](https://gitlab.com/risk-metrics/faran/-/pipelines) [![Coverage](https://codecov.io/gl/risk-metrics/faran/graph/badge.svg?token=7O08BEVTAA)](https://codecov.io/gl/risk-metrics/faran) [![Benchmarks](https://img.shields.io/badge/benchmarks-bencher.dev-blue)](https://bencher.dev/perf/faran) [![PyPI](https://img.shields.io/pypi/v/faran)](https://pypi.org/project/faran/) [![Python](https://img.shields.io/pypi/pyversions/faran)](https://pypi.org/project/faran/) [![License](https://img.shields.io/pypi/l/faran)](https://gitlab.com/risk-metrics/faran/-/blob/main/LICENSE)

> The [GitHub mirror](https://github.com/zurabmu/faran) of Faran exists for discoverability. The primary repo is on [GitLab](https://gitlab.com/risk-metrics/faran).

# Faran: A Composable Trajectory Planning Library

Faran provides composable building blocks for trajectory planning in Python, intended for researchers who want a working planner quickly and the flexibility to customize components as needed.

The library includes implementations of [MPPI](https://risk-metrics.gitlab.io/faran/guide/concepts/), dynamics models, samplers, state estimation algorithms, cost functions, and other useful components, with support for both NumPy and JAX backends. The API is flexible, type-safe, and designed to minimize boilerplate.

Faran also provides an optional visualization package, [`faran-visualizer`](https://pypi.org/project/faran-visualizer/), which can generate standalone HTML files for interactive visualizations of simulation results.

<p align="center">
    <img src="https://gitlab.com/risk-metrics/faran/-/raw/main/assets/readme-example.gif" width="700" alt="Animated visualization of a trajectory planner navigating through traffic">
</p>

> Faran is being actively developed. That means some features may be missing, there are [some gotchas](https://risk-metrics.gitlab.io/faran/guide/gotchas/), and some of the API might change. See the [roadmap](https://risk-metrics.gitlab.io/faran/guide/features/) for what's available and what's coming. You can help by [reporting issues](https://gitlab.com/risk-metrics/faran/-/issues) or contributing fixes and features.

## Why Faran?

The Python ecosystem has plenty of individual MPPI implementations [1](https://github.com/UM-ARM-Lab/pytorch_mppi), [2](https://github.com/jlehtomaa/jax-mppi), [3](https://github.com/MizuhoAOKI/python_simple_mppi), state estimation libraries [4](https://github.com/rlabbe/filterpy), [5](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python), and distance computation tools [6](https://github.com/MattiaMontanari/openGJK), but getting them to work together still requires a lot of glue code, plus reimplementing smaller components like cost functions, obstacle tracking, and motion prediction. Faran provides all of these under one roof, with a consistent API across backends.

## Installation

Python 3.13+ is required.

```bash
pip install faran          # NumPy only
pip install faran[jax]     # NumPy + JAX (CPU only)
pip install faran[cuda]    # NumPy + JAX with GPU support
```

The visualizer CLI can be installed separately:

```bash
pip install faran-visualizer
```

## Quick Start

Here's how you can configure an MPPI planner for the [MPCC](https://risk-metrics.gitlab.io/faran/guide/concepts/mpcc/) formulation, assuming a kinematic bicycle model:

```python
from faran.numpy import mppi, model, sampler, path, types, extract, temperature
import numpy as np

# The reference path to follow.
reference = path.waypoints(
    points=[(0, 0), (10, 0), (20, 5), (30, 0), (40, -5), (50, 0)],
    path_length=35.0,
)

# The time configuration of the planner.
time = types.time(step_size=0.1)

# The planner setup.
planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    model=model.bicycle.dynamical(
        time=time, wheelbase=2.5,
        speed_limits=(0.0, 15.0), steering_limits=(-0.5, 0.5),
        acceleration_limits=(-3.0, 3.0),
    ),
    time=time,
    sampler=sampler.gaussian(
        standard_deviation=[0.5, 0.05], rollout_count=256, seed=42,
        to_batch=types.bicycle.control_input_batch.create
    ),
    temperature=temperature.constant(50.0),
    reference=reference,
    # Components do not implicitly assume any semantic meaning for state dimensions.
    position_extractor=extract.from_physical(extract.planar.positions()),
    # Configs are typically typed dicts, so you get IDE support without many imports.
    config={
        "weights": {"contouring": 100.0, "lag": 100.0, "progress": 1000.0},
        "virtual": {"velocity_limits": (0.0, 15.0)},
    },
)
```

Switching `from faran.numpy` to `from faran.jax` uses the JAX backend. The example uses only components that exist in every backend, so you don't need to make any other changes.

<details>
<summary><strong>Full example: simulation loop + visualization</strong></summary>

<br>

To see how the planner works, we can collect runtime data as follows:

```python
from faran import access, metrics
from faran.numpy import collectors

planner = collectors.states.planner.decorating(
    planner,
    # A tradeoff of the flexibility is that you need to tell the library
    # how things are wired a bit more explicitly. This aspect of the API
    # is still being iterated on, so expect some changes.
    transformer=types.augmented.state_sequence.of_states(
        physical=types.bicycle.state_sequence.of_states,
        virtual=types.simple.state_sequence.of_states,
    ),
)
registry = metrics.registry(
    error_metric := metrics.mpcc_error(contouring=contouring_cost, lag=lag_cost),
    collectors=collectors.registry(planner),
)
```

Now we set up a dummy simulation loop.

```python
state = types.augmented.state.of(
    physical=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=0.0),
    virtual=types.simple.state.zeroes(dimension=1),
)
nominal = types.augmented.control_input_sequence.of(
    physical=types.bicycle.control_input_sequence.zeroes(horizon=30),
    virtual=types.simple.control_input_sequence.zeroes(horizon=30, dimension=1),
)

for _ in range(100):
    control = planner.step(nominal_input=nominal, initial_state=state)
    state = augmented_model.step(inputs=control.optimal, state=state)
    nominal = control.nominal
```

Finally, we can visualize the results:

```python
import asyncio
from faran_visualizer import MpccVisualizationDescription, configure, frames, visualizer

collected = registry.data(access.states.require())
states = [collected.step(it) for it in range(collected.horizon)]
errors = registry.get(error_metric)

description = MpccVisualizationDescription(
    reference=reference,
    time=time,
    path_parameter=extract.mpcc.path_parameters().of_state,
    frames=frames.of(
        MpccVisualizationDescription.Frame(
            state=state,
            traveled=states[: step + 1],
            contouring_error=float(errors.contouring[step]),
            lag_error=float(errors.lag[step]),
        )
        for step, state in enumerate(states)
    ),
    wheelbase=2.5,
    vehicle_width=1.2,
)

configure(output_directory=".")
asyncio.run(visualizer.mpcc()(description, key="quickstart"))
```

![Quickstart visualization](https://gitlab.com/risk-metrics/faran/-/raw/main/assets/quickstart.gif)

</details>

For a step-by-step walkthrough, see the [Getting Started guide](https://risk-metrics.gitlab.io/faran/guide/getting-started/).

## Features

See the [feature overview](https://risk-metrics.gitlab.io/faran/guide/features/) for the full list of supported components, backend coverage, and roadmap.

## Documentation

|                                                                                |                                                                                |
|--------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [Getting Started](https://risk-metrics.gitlab.io/faran/guide/getting-started/) | Installation, first planner, simulation loop                                   |
| [User Guide](https://risk-metrics.gitlab.io/faran/guide/concepts/)             | See the math behind the algorithms and understand how components work together |
| [Examples](https://risk-metrics.gitlab.io/faran/guide/examples/)               | End-to-end scenarios with interactive visualizations                           |
| [API Reference](https://risk-metrics.gitlab.io/faran/api/)                     | Detailed usage instructions for every component                                |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [DESIGN.md](DESIGN.md).

## Code of Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

MIT, see [LICENSE](LICENSE).
