from pathlib import Path
from faran.numpy import types
from faran_visualizer import (
    CanvasRenderer,
    connection,
    region,
    Color,
    Info,
    LineStyle,
    Plot,
    VisualizationDescription,
    UnknownVisualizationError,
    frames,
    read,
    render,
    show,
    view,
    visualizer,
)
from tests.dsl import StubBrowser, StubServer, Visualization, files, robot

from pytest import mark, raises

import numpy as np


async def test_that_canvas_renderer_saves_a_visualization_file(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )

    assert files.in_directory(tmp_path / "results") == ["run.frn"]


async def test_that_steps_of_a_saved_visualization_are_read(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of([robot.at(0.0), robot.at(1.0)]),
        ),
        key="run",
    )
    saved = read(tmp_path / "results" / "run.frn", renderer=CanvasRenderer())

    assert CanvasRenderer.steps(saved) == [0, 1]


async def test_that_frames_are_the_same_after_saving(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.5),
        info=[speed := Info(label="Speed", unit="m/s")],
        frames=frames.of(
            VisualizationDescription.Frame(
                renderings=[
                    render.dots(
                        name="robot",
                        label="robot",
                        positions=np.array([[float(step), 2.0]]),
                        color="#ff000080",
                    )
                ],
                info={speed: float(step + 1)},
            )
            for step in range(2)
        ),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.data.time.step_size == 0.5
    assert saved.steps() == [0, 1]
    assert [saved.dots(at="robot", step=step) for step in [0, 1]] == [
        [[0.0, 2.0]],
        [[1.0, 2.0]],
    ]
    assert saved.color_of(at="robot", step=0) == "#ff000080"
    assert saved.info(of=speed, step=1) == 2.0


async def test_that_chart_samples_are_the_same_after_saving(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot(
                name="Speed",
                lines=[speed := Plot.Line(label="Speed")],
                bounds=[limit := Plot.Bound(label="Limit")],
            )
        ],
        frames=frames.of(
            [VisualizationDescription.Frame(lines={speed: 1.5}, bounds={limit: 3.0})]
        ),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.samples(of=speed) == [1.5]
    assert saved.samples(of=limit) == [3.0]


async def test_that_the_group_of_a_plot_is_the_same_after_saving(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot.Group(
                name="Efforts",
                plots=[Plot(name="Cart", lines=[cart := Plot.Line(label="Cart")])],
            ),
            Plot(name="Speed", lines=[speed := Plot.Line(label="Speed")]),
        ],
        frames=frames.of(
            [VisualizationDescription.Frame(lines={cart: 1.0, speed: 2.0})]
        ),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.group_of(line=cart) == "Efforts"
    assert saved.group_of(line=speed) is None


async def test_that_small_samples_stay_above_zero_after_saving(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[Plot(name="Risk", lines=[risk := Plot.Line(label="Risk")], scale="log")],
        frames=frames.of([VisualizationDescription.Frame(lines={risk: 1.25e-10})]),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.samples(of=risk) == [1.25e-10]


async def test_that_lines_are_the_same_after_saving(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="plan",
                            label="plan",
                            strips=[np.array([[0.0, 0.0], [1.0, 1.0]])],
                            color="#00ff00",
                            width=3.0,
                            pattern="dashed",
                        )
                    ]
                )
            ]
        ),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.lines(at="plan", step=0) == [[[0.0, 0.0], [1.0, 1.0]]]
    assert saved.line_style(at="plan", step=0) == LineStyle(
        color=Color(0, 255, 0, 255), width=3.0, pattern="dashed"
    )


async def test_that_viewing_opens_a_page_for_each_visualization(
    tmp_path: Path,
) -> None:
    renderer = CanvasRenderer(browser=(browser := StubBrowser()))
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=renderer
    )
    for key in ["first", "second"]:
        await visualize(
            VisualizationDescription(
                time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
            ),
            key=key,
        )

    view(
        [tmp_path / "results" / "first.frn", tmp_path / "results" / "second.frn"],
        renderers=[renderer],
    )

    assert len(browser.opened) == 2


async def test_that_the_live_viewer_opens_the_served_page(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=(browser := StubBrowser()),
            connection=connection.served(server=(server := StubServer())),
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )

    assert browser.opened == [server.url]


@mark.timeout(10)
async def test_that_the_live_viewer_serves_every_frame(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=StubBrowser(),
            connection=connection.served(server=(server := StubServer())),
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of(robot.at(float(x)) for x in range(3)),
        ),
        key="run",
    )

    served = Visualization(data=CanvasRenderer.data_from_parts(server.parts()))
    assert served.steps() == [0, 1, 2]


@mark.timeout(10)
async def test_that_the_live_viewer_serves_frames_written_after_the_browser_connects(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=StubBrowser(),
            connection=connection.served(server=(server := StubServer())),
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=server.connecting_after_the_first(
                robot.at(float(x)) for x in range(3)
            ),
        ),
        key="run",
    )

    served = Visualization(data=CanvasRenderer.data_from_parts(server.parts()))
    assert served.steps() == [0, 1, 2]


@mark.timeout(10)
async def test_that_the_live_viewer_serves_a_connected_browser_the_buffered_frames_it_has_not_received(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=StubBrowser(),
            connection=connection.served(
                server=(server := StubServer()), buffered_frames=2
            ),
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=server.connecting_after_the_first(
                robot.at(float(x)) for x in range(4)
            ),
        ),
        key="run",
    )

    served = Visualization(data=CanvasRenderer.data_from_parts(server.parts()))
    assert served.steps() == [0, 2, 3]


@mark.timeout(10)
async def test_that_the_live_viewer_serves_a_late_browser_only_the_buffered_frames(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=StubBrowser(),
            connection=connection.served(
                server=(server := StubServer()), buffered_frames=2
            ),
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of(robot.at(float(x)) for x in range(3)),
        ),
        key="run",
    )

    served = Visualization(data=CanvasRenderer.data_from_parts(server.parts()))
    assert served.steps() == [1, 2]


async def test_that_a_forwarding_connection_sends_every_frame(tmp_path: Path) -> None:
    sent: list[str] = []
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(
            browser=StubBrowser(), connection=connection.forwarding(send=sent.append)
        ),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of(robot.at(float(x)) for x in range(3)),
        ),
        key="run",
    )

    forwarded = Visualization(data=CanvasRenderer.data_from_parts(sent))
    assert forwarded.steps() == [0, 1, 2]


def test_that_a_file_cannot_be_shown_when_it_is_not_a_visualization_file(
    tmp_path: Path,
) -> None:
    _ = (path := tmp_path / "run.json").write_text('{"timeStepSize": 0.1}')

    with raises(UnknownVisualizationError, match=r"run\.json"):
        show(path)


async def test_that_the_region_is_the_same_after_saving(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            region=(shown := region.fixed(left=-1.0, bottom=0.0, right=4.0, top=3.0)),
            frames=frames.of([robot.at(0.0)]),
        ),
        key="run",
    )

    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")
    assert saved.region() == shown


async def test_that_the_legend_is_the_same_after_saving(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="plan",
                            label="Plan",
                            strips=[np.array([[0.0, 0.0], [1.0, 1.0]])],
                            color="#00ff00",
                            pattern="dotted",
                        ),
                        render.dots(
                            name="plan/points",
                            label="Plan",
                            positions=np.array([[0.0, 0.0]]),
                            color="#00ff00",
                            size=5.0,
                        ),
                    ]
                )
            ]
        ),
    )

    await visualize(description, key="run")
    saved = files.canvas_visualization(tmp_path / "results" / "run.frn")

    assert saved.legend_sample(at="Plan") == ["dotted line #00ff00ff", "dot #00ff00ff"]
