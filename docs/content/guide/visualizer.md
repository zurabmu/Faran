---
status: draft
---

# Visualizer

`faran-visualizer` creates visualizations of simulation results. A visualization can show the planned trajectories, the reference path and the obstacle trajectories, together with plots over time of any other values.

## Installation

```bash
pip install faran-visualizer[rerun]
```

The `rerun` extra installs the Rerun viewer. Without the `rerun` extra, only the canvas renderer works (see [Renderers](#renderers)). To show visualizations in Jupyter notebooks as well, install `faran-visualizer[notebook]` instead.

A visualization can only be opened with the version of `faran-visualizer` that was used to create the visualization.

## How It Works

1. You describe what to show as a [`VisualizationDescription`](../api/visualizer/index.md#faran_visualizer.VisualizationDescription), or as an [`MpccVisualizationDescription`](../api/visualizer/index.md#faran_visualizer.MpccVisualizationDescription) for an MPCC simulation.
2. You create a visualizer with a factory such as `visualizer.simulation()` or `visualizer.mpcc()`.
3. The visualizer creates a visualization from the description.

The visualizer saves the visualization as a `<key>.frn` file in the output directory of the visualizer, which is set when the visualizer is created with [`SimulationVisualizer.create`](../api/visualizer/index.md#faran_visualizer.SimulationVisualizer.create). Open the file with `faran-visualizer view <key>.frn`. In a Jupyter notebook, `faran_visualizer.show("<key>.frn")` shows the visualization in the cell output. The output directory of every visualizer is set with `configure`:

```python
from faran_visualizer import configure
configure(output_directory="./results")
```

## Renderers

A renderer saves visualizations and opens the saved visualizations again. Every renderer saves `.frn` files. Each file records which renderer saved the file, and `faran-visualizer view` and `faran_visualizer.show` open the file with that renderer. `faran-visualizer` has two renderers:

| Renderer | Opens visualizations in |
|----------|-------------|
| `CanvasRenderer()` (default) | A page in your browser, drawn by the canvas engine that this site also uses |
| `RerunRenderer()` | The Rerun viewer, which needs the `rerun` extra. `faran-visualizer view --browser` opens the Rerun web viewer instead |

Set the renderer for every visualizer with `configure`, or for a single visualizer with the visualizer factory:

```python
from faran_visualizer import RerunRenderer, configure, visualizer

configure(output_directory="./results", renderer=RerunRenderer())
visualize = visualizer.mpcc(renderer=RerunRenderer())
```

The canvas renderer needs no packages beyond the dependencies of `faran-visualizer`, which means that the canvas renderer also works in [Pyodide](https://pyodide.org).

## HTML Pages

`faran-visualizer export` exports each canvas visualization as an HTML page, which you can share or put on a website:

```bash
faran-visualizer export run.frn -o site
```

A page includes the canvas engine and works without other files. When a site has several pages, the pages can load one shared copy of the engine instead. Save the engine once, and give the URL of the saved engine when you export the pages:

```bash
faran-visualizer engine site/assets
faran-visualizer export first.frn second.frn -o site --engine-url assets/engine.js
```

The site can also be exported from Python:

```python
from pathlib import Path
from faran_visualizer import CanvasRenderer, engine, read

renderer = CanvasRenderer()
renderer.save_engine(Path("site/assets"))
visualization = read("run.frn", renderer=renderer)
page = renderer.page(visualization, engine=engine.linked(url="assets/engine.js"))
Path("site/run.html").write_text(page, encoding="utf-8")
```

### Controlling a Page in a Frame

A website can show an exported page in an `iframe`, with player controls of the website around the frame. Such a page is exported without player controls, with `--no-controls` in the CLI or `controls=False` in [`CanvasRenderer.page`](../api/visualizer/index.md#faran_visualizer.CanvasRenderer.page). The website then controls the playback by sending messages to the frame:

```js
frame.contentWindow.postMessage({ type: "seek", step: 20 }, "*");
```

Every exported page that is shown in a frame accepts these messages:

- `{ type: "play" }` starts the playback.
- `{ type: "pause" }` pauses the playback.
- `{ type: "seek", step }` pauses and shows the frame at index `step`, counted from 0.
- `{ type: "speed", factor }` sets the playback speed as a multiple of real time.

The page sends `{ type: "ready" }` to the website after loading. Whenever the playback changes, the page sends `{ type: "state", step, last, playing, seconds, endSeconds, speed }`. In this message, `step` and `last` are the indices of the shown frame and of the last frame, and `seconds` and `endSeconds` are the times of those two frames.

### Showing Frames as They Are Computed

A website can run a simulation in the browser, for example in Pyodide in a web worker, and show the visualization while the simulation computes the frames. For such a website, the canvas renderer passes the visualization to a function instead of opening a viewer:

```python
from faran_visualizer import CanvasRenderer, connection, visualizer

renderer = CanvasRenderer(connection=connection.forwarding(send=port.postMessage))
visualize = visualizer.simulation(renderer=renderer, view=True)
```

`CanvasRenderer.live()` returns the viewer of the forwarded frames. The website shows the viewer in an `iframe`, creates a `MessageChannel`, and gives one port to the simulation as `send` and the other port to the viewer:

```js
frame.contentWindow.postMessage({ type: "connect" }, "*", [channel.port2]);
```

The viewer keeps only the latest frames, always shows the newest frame, and accepts the messages of [Controlling a Page in a Frame](#controlling-a-page-in-a-frame). For the options of the viewer, such as smooth movement of the renderings, see [`CanvasRenderer.live`](../api/visualizer/index.md#faran_visualizer.CanvasRenderer.live).

## MPCC Visualization

For planners created with `mppi.mpcc()`, describe the run as an `MpccVisualizationDescription`. Each frame describes one step. The contouring and lag errors of a frame are the errors that `metrics.mpcc_error` computes.

```python
import asyncio
from faran.numpy import extract
from faran_visualizer import MpccVisualizationDescription, configure, frames, visualizer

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
            nominal=plan.nominal,
        )
        for step, (state, plan) in enumerate(zip(states, plans))
    ),
    wheelbase=2.5,
)

configure(output_directory=".")
asyncio.run(visualizer.mpcc()(description, key="my-simulation"))
```

The API reference of [`MpccVisualizationDescription`](../api/visualizer/index.md#faran_visualizer.MpccVisualizationDescription) says what each field renders and which fields are required.

## Generic Visualization

For any other simulation, describe what to show as a [`VisualizationDescription`](../api/visualizer/index.md#faran_visualizer.VisualizationDescription), with renderings from the [`render`](../api/visualizer/index.md#faran_visualizer.render) namespace. A rendering has the same name in the viewer as in the description. Plots and info rows are defined once in the description, and each frame contains the samples of one step.

By default, the renderers choose the shown region so that every rendering is visible. To show a fixed region instead, set `region=region.fixed(left=0, bottom=0, right=10, top=5)` in the description. For the bounds of the region, see [`region`](../api/visualizer/index.md#faran_visualizer.region).

```python
import asyncio
from faran_visualizer import Info, Plot, VisualizationDescription, frames, render, visualizer

description = VisualizationDescription(
    time_step_size=0.05,
    plots=[Plot(name="Thrust", lines=[thrust := Plot.Line(label="Thrust")], unit="N")],
    info=[altitude := Info(label="Altitude", unit="m")],
    background=[
        render.dots(name="waypoints", label="Waypoints", positions=waypoints, color="#457b9d", size=6.0),
    ],
    frames=frames.of(
        VisualizationDescription.Frame(
            renderings=[
                render.lines(name="drone/path", label="Traveled path", strips=[positions[: step + 1]], color="#e63946"),
                render.lines(name="drone/plan", label="Plan", strips=[plans[step]], color="#e63946", pattern="dashed"),
            ],
            lines={thrust: thrusts[step]},
            info={altitude: altitudes[step]},
        )
        for step in range(len(positions))
    ),
)

asyncio.run(visualizer.simulation()(description, key="my-simulation"))
```

Colors are hex colors such as `"#3498db"` or `"#3498db80"`, or basic color names such as `"red"`.

## Real-Time Visualization

A visualization is a stream of frames that may never end. [`frames.of`](../api/visualizer/index.md#faran_visualizer.frames) provides the frames of a finished run. A running simulation can instead write each frame to a [`frames.stream()`](../api/visualizer/index.md#faran_visualizer.frames), while the visualizer runs at the same time:

```python
import anyio
from dataclasses import replace
from functools import partial
from faran_visualizer import frames, visualizer

visualize = visualizer.simulation(view=True)

async with anyio.create_task_group() as tasks:
    with frames.stream() as stream:
        tasks.start_soon(partial(visualize, replace(description, frames=stream), key="live"))
        for step in range(step_count):
            state = simulate(state)
            stream.write(frame_of(state))
```

An async generator function is a frame provider too, so `frames=simulation` works for `async def simulation()` that yields frames. With `view=True`, the viewer of the renderer opens at the first frame and shows every frame as soon as the frame is provided.

By default, the [`retention`](../api/visualizer/index.md#faran_visualizer.retention) of a description keeps only the frames of the last steps in the saved file, so a run of any length needs a bounded amount of memory. The file is updated while the run goes on. The viewer shows every frame, whichever frames the retention keeps.

## Custom Plots

A [`Plot`](../api/visualizer/index.md#faran_visualizer.Plot) can have lines, bands and bounds. Each frame contains a sample for every part of the plot, with a `(lower, upper)` pair for a band. The sample of a bound may change between steps:

```python
from faran_visualizer import Plot, VisualizationDescription, frames

description = VisualizationDescription(
    ...,
    plots=[
        Plot(
            name="Risk",
            scale="log",
            lines=[selected := Plot.Line(label="Selected", color="red"), median := Plot.Line(label="Median")],
            bands=[spread := Plot.Band(label="10-90%")],
            bounds=[limit := Plot.Bound(label="Limit")],
        )
    ],
    frames=frames.of(
        VisualizationDescription.Frame(
            lines={selected: 0.2, median: 0.1},
            bands={spread: (0.01, 0.5)},
            bounds={limit: 1.0},
        )
        for _ in range(step_count)
    ),
)
```

To show several plots together, use a [`Plot.Chart`](../api/visualizer/index.md#faran_visualizer.Plot.Chart) or a [`Plot.Group`](../api/visualizer/index.md#faran_visualizer.Plot.Group).

`MpccVisualizationDescription.plots` chooses which of the [`MpccPlots`](../api/visualizer/index.md#faran_visualizer.MpccPlots) to show, and can add plots of your own. The frames contain the samples of the added plots:

```python
from faran_visualizer import MpccVisualizationDescription, Plot

speed = Plot.Line(label="Speed")
description = MpccVisualizationDescription(
    ...,
    plots=lambda plots: [*plots.default, plots.risk, Plot(name="Speed", lines=[speed], unit="m/s")],
)
frame = MpccVisualizationDescription.Frame(..., lines={speed: speed_of(state)})
```

For API signatures and detailed options, see the [Visualizer API reference](../api/visualizer/index.md).
