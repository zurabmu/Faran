---
status: draft
---

# Visualizer

`faran-visualizer` can generate visualizations from the simulation results. It contains, among other things, visualizations of the planned trajectories, reference paths, obstacle trajectories, and can show configurable time series plots for other metrics.

## Installation

```bash
pip install faran-visualizer[rerun]
```

The `rerun` extra installs the Rerun viewer. Without it, only the canvas renderer works (see [Renderers](#renderers)). If you want to show visualizations in Jupyter notebooks as well, install `faran-visualizer[notebook]` instead.

In order to view a visualization, you need to open it in the same version of `faran-visualizer` that was used to create it.

## How It Works

1. You describe what to show as a `VisualizationDescription`: renderings in the x-y plane, plots over time, and an info table. For MPCC simulations, `MpccVisualizationDescription` describes the same with the data of an MPCC planner.
2. You call a visualizer factory (e.g. `visualizer.simulation()` or `visualizer.mpcc()`) to create a visualizer.
3. The visualizer creates a visualization from the description.

The output will be in the configured directory (default: `visualizations` in the current working directory), as a `<key>.frn` file. You can open it with `faran-visualizer view <key>.frn`. In a Jupyter notebook, `faran_visualizer.show("<key>.frn")` shows it in the cell output.

```python
from faran_visualizer import configure
configure(output_directory="./results")
```

## Renderers

A renderer saves the visualization and opens it again. Every renderer saves `.frn` files, and the file records which renderer saved it, so `view` and `show` open it with that renderer. There are two:

| Renderer | Opens it in |
|----------|-------------|
| `CanvasRenderer()` (default) | A page in your browser, drawn by the canvas engine that this site also uses |
| `RerunRenderer()` | The Rerun viewer, which needs the `rerun` extra. `faran-visualizer view --browser` opens the Rerun web viewer instead |

Set the renderer for every visualizer with `configure`, or for one visualizer with its factory:

```python
from faran_visualizer import RerunRenderer, configure, visualizer

configure(output_directory="./results", renderer=RerunRenderer())
visualize = visualizer.mpcc(renderer=RerunRenderer())
```

`faran-visualizer view` and `faran_visualizer.show` open both kinds of files the same way, because each file records which renderer saved it. Since the canvas renderer needs no packages beyond the visualizer's own, it also works in [Pyodide](https://pyodide.org).

## HTML Pages

`faran-visualizer export` exports each canvas visualization as an HTML page, for example to share the page or to put it on a website:

```bash
faran-visualizer export run.frn -o site
```

A page includes the canvas engine and works without other files. When a site has several pages, the pages can load one shared copy of the engine instead. Save the engine once, and give its URL when exporting:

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

A website can show an exported page in an `iframe` and draw its own player controls around it. Export such a page without player controls, with `--no-controls` in the CLI or `controls=False` in `CanvasRenderer.page`. The website then controls the playback by sending messages to the frame:

```js
frame.contentWindow.postMessage({ type: "seek", step: 20 }, "*");
```

Every exported page that is shown in a frame accepts these messages:

- `{ type: "play" }` starts the playback.
- `{ type: "pause" }` pauses the playback.
- `{ type: "seek", step }` pauses and shows the frame at index `step`, counted from 0.
- `{ type: "speed", factor }` sets the playback speed as a multiple of real time.

Once the page has loaded, it sends `{ type: "ready" }` to the website. Whenever the playback changes, the page sends `{ type: "state", step, last, playing, seconds, endSeconds, speed }`. In this message, `step` and `last` are the indices of the shown frame and of the last frame, and `seconds` and `endSeconds` are the times of those two frames.

### Showing Frames as They Are Computed

A website that runs a simulation in the browser, for example in Pyodide in a web worker, can show the visualization while the simulation computes the frames. The canvas renderer then passes the visualization to a function instead of opening a viewer:

```python
from faran_visualizer import CanvasRenderer, connection, visualizer

renderer = CanvasRenderer(connection=connection.forwarding(send=port.postMessage))
visualize = visualizer.simulation(renderer=renderer, view=True)
```

`CanvasRenderer.live()` returns the viewer of the forwarded frames. The website shows the viewer in an `iframe`, creates a `MessageChannel`, and gives one port to the simulation as `send` and the other port to the viewer:

```js
frame.contentWindow.postMessage({ type: "connect" }, "*", [channel.port2]);
```

The viewer keeps the latest 10,000 frames, always shows the newest frame, and accepts the messages above. With `smoothing=True`, the renderings move smoothly from one frame to the next. Pass `legend=False` to hide the legend, and `controls=False` to hide the player controls.

## MPCC Visualization

For planners created with `mppi.mpcc()`, describe the run as an `MpccVisualizationDescription`. Each frame describes one step. Its tracking errors are the contouring and lag errors that `metrics.mpcc_error` computes. The path parameters of all steps come from `extract.mpcc.path_parameters().of_sequence(states)`, where `states` is the collected state sequence.

```python
import asyncio
from faran_visualizer import MpccVisualizationDescription, configure, frames, visualizer

description = MpccVisualizationDescription(
    reference=reference,
    time_step_size=0.1,
    frames=frames.of(
        MpccVisualizationDescription.Frame(
            state=state,
            path_parameter=path_parameters.step(step),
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

The fields of [`MpccVisualizationDescription`](../api/visualizer/index.md#faran_visualizer.MpccVisualizationDescription) say what each one renders and which ones are required.

## Generic Visualization

For any other simulation, describe what to show as a `VisualizationDescription`. The renderings come from the `render` namespace. `background` holds the renderings shown at every step, and each frame holds the renderings of one step. Every frame must hold renderings with the same names, in the same order. The name of a rendering is also its name in the viewer. The label of a rendering is its entry in the legend, and renderings with the same label, such as a plan and its points, share one entry.

Plots and info rows are defined once in the description. Each frame holds the samples of the plots and info rows at the step of the frame.

By default, the renderers choose the shown region so that every rendering is visible. To show a fixed region instead, set `region=region.fixed(left=0, bottom=0, right=10, top=5)` in the description. The bounds of the region are in the same units as the points of the renderings.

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

A visualization is a stream of frames that may never end. `frames.of` provides the frames of a run that already finished. While a simulation runs, it writes each frame to `frames.stream()`, and the visualizer runs at the same time. Leaving the `with` block closes the stream:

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

An async generator function is a frame provider too, so `frames=simulation` works for `async def simulation()` that yields frames. With `view=True`, the renderer's viewer opens with the first frame and shows every frame as it is provided.

The `retention` of a description decides which frames are kept in the saved file. The default, `retention.last(steps=1000)`, keeps the last 1000 frames, so a run of any length needs a bounded amount of memory. The file is written while the run goes on, and the viewer shows every frame whatever the retention keeps.

## Custom Plots

A plot has lines, bands between a lower and an upper line, and bounds shown as guide lines. Each frame holds a sample for every part of the plot. A band gets a `(lower, upper)` pair, and a bound may change between steps:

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

`Plot.Chart` shows several plots in one chart with one y axis. `Plot.Group` shows several plots together with separate y axes, below a heading with the name of the group.

`MpccVisualizationDescription.plots` chooses the MPCC plots to show and adds others. `MpccPlots.default` holds the default plots, and `MpccPlots.risk` shows the risk of the rollouts when every frame has a control and a risk. The frames hold the samples of the added plots:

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
