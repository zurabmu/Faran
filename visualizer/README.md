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
from faran_visualizer import MpccVisualizationDescription, frames, visualizer

description = MpccVisualizationDescription(
    reference=trajectory,
    time_step_size=0.1,
    frames=frames.of(
        MpccVisualizationDescription.Frame(state=state, optimal=plan.optimal)
        for state, plan in zip(states, plans)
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
