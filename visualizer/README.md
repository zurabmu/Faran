# faran-visualizer

Interactive visualization tool for [faran](https://gitlab.com/risk-metrics/faran) trajectory planning simulations.

## Installation

```bash
pip install faran-visualizer
```

Or with uv:

```bash
uv add faran-visualizer
```

## Requirements

- **Python 3.13+**

## Usage

### Basic Usage

```python
from faran.numpy import extract
from faran_visualizer import MpccVisualizationDescription, frames, visualizer

description = MpccVisualizationDescription(
    reference=reference,
    time_step_size=0.1,
    path_parameter=extract.mpcc.path_parameters().of_state,
    frames=frames.of(
        MpccVisualizationDescription.Frame(
            state=state,
            traveled=states[: step + 1],
            contouring_error=float(errors.contouring[step]),
            lag_error=float(errors.lag[step]),
            optimal=plan.optimal,
        )
        for step, (state, plan) in enumerate(zip(states, plans))
    ),
    wheelbase=wheelbase,
    max_contouring_error=max_contouring_error,
    max_lag_error=max_lag_error,
)

await visualizer.mpcc()(description, key="my-simulation")
```

## Output

The visualization is saved as `<key>.frn`, which you can open with:

```bash
faran-visualizer view visualizations/mpcc-simulation/my-simulation.frn
```
