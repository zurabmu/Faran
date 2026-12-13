from dataclasses import replace
from pathlib import Path

from faran.numpy import types
from faran_visualizer import (
    Info,
    InconsistentRenderingsError,
    InvalidColorError,
    Plot,
    RerunRenderer,
    VisualizationDescription,
    Theme,
    configure,
    frames,
    render,
    retention,
    visualizer,
)
from tests.dsl import Streaming, StubRenderer, Visualize, files, robot

from pytest import approx, mark, raises

import numpy as np


async def test_that_the_visualization_is_saved_at_the_correct_path(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=RerunRenderer()
    )

    await visualize(
        VisualizationDescription(time=types.time(step_size=0.1), frames=frames.empty()),
        key="run",
    )

    assert files.in_directory(tmp_path / "results") == ["run.frn"]


@mark.parametrize(
    ["candidate", "can_visualize"],
    [
        (
            candidate := VisualizationDescription(
                time=types.time(step_size=0.1), frames=frames.empty()
            ),
            can_visualize := True,
        ),
        (
            candidate := render.dots(
                name="dot", label="dot", positions=np.array([[0.0, 0.0]]), color="red"
            ),
            can_visualize := False,
        ),
        (candidate := "not a description", can_visualize := False),
        (candidate := None, can_visualize := False),
    ],
    ids=["description", "rendering alone", "string", "nothing"],
)
async def test_that_only_descriptions_can_be_visualized(
    candidate: object, can_visualize: bool
) -> None:
    assert await visualizer.simulation().can_visualize(candidate) == can_visualize


async def test_that_the_renderings_of_each_step_are_shown(
    visualize: Visualize,
) -> None:
    positions = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 4.0]])
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            VisualizationDescription.Frame(
                renderings=[
                    render.lines(
                        name="path",
                        label="path",
                        strips=[positions[: step + 1]],
                        color="red",
                    ),
                    render.dots(
                        name="robot",
                        label="robot",
                        positions=positions[step : step + 1],
                        color="red",
                    ),
                ]
            )
            for step in range(3)
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.lines(at="path", step=0) == [[[0.0, 0.0]]]
    assert visualization.lines(at="path", step=1) == [[[0.0, 0.0], [1.0, 1.0]]]
    assert visualization.lines(at="path", step=2) == [
        [[0.0, 0.0], [1.0, 1.0], [2.0, 4.0]]
    ]

    assert visualization.dots(at="robot", step=0) == [[0.0, 0.0]]
    assert visualization.dots(at="robot", step=1) == [[1.0, 1.0]]
    assert visualization.dots(at="robot", step=2) == [[2.0, 4.0]]


async def test_that_the_background_is_shown_at_every_step(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.empty(3),
        background=[
            render.lines(
                name="reference",
                label="reference",
                strips=[np.array([[0.0, 0.0], [10.0, 0.0]])],
                color="gray",
            )
        ],
    )

    visualization = await visualize.description(description)

    assert visualization.lines(at="reference", step=0) == [[[0.0, 0.0], [10.0, 0.0]]]
    assert visualization.lines(at="reference", step=1) == [[[0.0, 0.0], [10.0, 0.0]]]
    assert visualization.lines(at="reference", step=2) == [[[0.0, 0.0], [10.0, 0.0]]]


async def test_that_renderings_that_change_between_steps_are_rejected(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            VisualizationDescription.Frame(
                renderings=[
                    render.dots(
                        name=f"robot {step}",
                        label=f"robot {step}",
                        positions=np.array([[0.0, 0.0]]),
                        color="red",
                    )
                ]
            )
            for step in range(2)
        ),
    )

    with raises(InconsistentRenderingsError):
        await visualize.description(description)


async def test_that_the_samples_of_a_plot_are_rendered_at_each_step(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[Plot(name="Speed", lines=[speed := Plot.Line(label="Speed")])],
        frames=frames.of(
            VisualizationDescription.Frame(lines={speed: sample})
            for sample in [1.0, 2.0, 3.0]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.samples(of=speed) == approx([1.0, 2.0, 3.0])


async def test_that_a_bound_of_a_plot_can_change_between_steps(
    visualize: Visualize,
) -> None:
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
            VisualizationDescription.Frame(lines={speed: 1.0}, bounds={limit: bound})
            for bound in [5.0, 10.0]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.samples(of=limit) == approx([5.0, 10.0])


async def test_that_the_upper_and_lower_bounds_of_a_band_are_rendered(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot(
                name="Risk",
                bands=[
                    spread := Plot.Band(
                        label="Spread", lower_label="Minimum", upper_label="Maximum"
                    )
                ],
            )
        ],
        frames=frames.of(
            [
                VisualizationDescription.Frame(bands={spread: (1.0, 3.0)}),
                VisualizationDescription.Frame(bands={spread: (2.0, 4.0)}),
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.band_samples(of=spread) == (
        approx([1.0, 2.0]),
        approx([3.0, 4.0]),
    )


async def test_that_the_lines_of_several_bands_have_different_names_by_default(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot(
                name="Risk",
                bands=[
                    inner := Plot.Band(label="Inner"),
                    outer := Plot.Band(label="Outer"),
                ],
            )
        ],
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    bands={inner: (1.0, 3.0), outer: (0.0, 5.0)}
                ),
                VisualizationDescription.Frame(
                    bands={inner: (2.0, 4.0), outer: (1.0, 6.0)}
                ),
            ]
        ),
    )

    visualization = await visualize.description(description)

    names = visualization.plot_line_names()
    assert len(set(names)) == 4
    assert sorted(visualization.plot_line(at=name) for name in names) == [
        [0.0, 1.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ]


async def test_that_the_plots_of_a_plot_chart_are_rendered_together(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot.Chart(
                name="Errors",
                plots=[
                    Plot(
                        name="Contouring",
                        lines=[contouring := Plot.Line(label="Contouring")],
                    ),
                    Plot(name="Lag", lines=[lag := Plot.Line(label="Lag")]),
                ],
            ),
            Plot(name="Speed", lines=[speed := Plot.Line(label="Speed")]),
        ],
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    lines={contouring: 0.1, lag: 0.2, speed: 1.0}
                )
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.plot_of(line=contouring) == visualization.plot_of(line=lag)
    assert visualization.plot_of(line=speed) != visualization.plot_of(line=contouring)


async def test_that_the_plots_of_a_group_are_shown_with_separate_y_axes_and_the_name_of_the_group(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot.Group(
                name="Efforts",
                plots=[
                    Plot(name="Cart", lines=[cart := Plot.Line(label="Cart")]),
                    Plot(name="Wrist", lines=[wrist := Plot.Line(label="Wrist")]),
                ],
            ),
            Plot(name="Speed", lines=[speed := Plot.Line(label="Speed")]),
        ],
        frames=frames.of(
            [VisualizationDescription.Frame(lines={cart: 1.0, wrist: 2.0, speed: 3.0})]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.plot_of(line=cart) != visualization.plot_of(line=wrist)
    assert visualization.group_of(line=cart) == "Efforts"
    assert visualization.group_of(line=wrist) == "Efforts"
    assert visualization.group_of(line=speed) is None


async def test_that_the_samples_of_a_plot_in_a_group_are_rendered_at_each_step(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot(name="Speed", lines=[speed := Plot.Line(label="Speed")]),
            Plot.Group(
                name="Efforts",
                plots=[
                    Plot(name="Cart", lines=[cart := Plot.Line(label="Cart")]),
                    Plot(name="Wrist", lines=[wrist := Plot.Line(label="Wrist")]),
                ],
            ),
        ],
        frames=frames.of(
            VisualizationDescription.Frame(
                lines={speed: 0.0, cart: sample, wrist: -sample}
            )
            for sample in [1.0, 2.0]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.samples(of=cart) == approx([1.0, 2.0])
    assert visualization.samples(of=wrist) == approx([-1.0, -2.0])


async def test_that_lines_with_the_same_label_are_different_lines(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        plots=[
            Plot(name="First", lines=[first := Plot.Line(label="Speed")]),
            Plot(name="Second", lines=[second := Plot.Line(label="Speed")]),
        ],
        frames=frames.of(
            [VisualizationDescription.Frame(lines={first: 1.0, second: 2.0})]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.plot_line_names() == ["Speed", "Speed"]


@mark.parametrize("color", ["blue", "Blue", "#00f", "#0000ff", "#0000FF", "#0000ff80"])
async def test_that_supported_colors_are_accepted(
    visualize: Visualize, color: str
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.dots(
                            name="robot",
                            label="robot",
                            positions=np.array([[0.0, 0.0]]),
                            color=color,
                        )
                    ]
                )
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.dots(at="robot", step=0) == [[0.0, 0.0]]


@mark.parametrize("color", ["sky", "0000ff", "#00ff", "#0000fg", "#", ""])
def test_that_colors_that_are_not_supported_are_rejected(color: str) -> None:
    with raises(InvalidColorError):
        render.dots(
            name="robot", label="robot", positions=np.array([[0.0, 0.0]]), color=color
        )


async def test_that_the_info_sample_of_each_step_is_shown(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        info=[altitude := Info(label="Altitude", unit="m")],
        frames=frames.of(
            VisualizationDescription.Frame(info={altitude: sample})
            for sample in [1.0, 2.0, 3.0]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.info(of=altitude, step=0) == approx(1.0)
    assert visualization.info(of=altitude, step=1) == approx(2.0)
    assert visualization.info(of=altitude, step=2) == approx(3.0)


def test_that_a_visualizer_uses_the_globally_configured_theme_when_none_is_given(
    tmp_path: Path,
) -> None:
    theme = replace(Theme.default(), background="#20192b")
    configure(output_directory=tmp_path, theme=theme)

    try:
        assert visualizer.simulation().theme == theme
        assert visualizer.mpcc().inner.theme == theme
    finally:
        configure(output_directory=tmp_path)


async def test_that_renderings_with_the_same_label_share_one_legend_entry(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="obstacles/bodies",
                            label="Obstacles",
                            strips=[np.array([[0.0, 0.0], [1.0, 0.0]])],
                            color="red",
                        ),
                        render.lines(
                            name="obstacles/headings",
                            label="Obstacles",
                            strips=[np.array([[0.0, 0.0], [0.5, 0.0]])],
                            color="red",
                        ),
                    ]
                )
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.legend() == ["Obstacles"]


async def test_that_the_legend_lists_labels_in_the_order_they_first_appear(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        background=[
            render.lines(
                name="reference",
                label="Reference path",
                strips=[np.array([[0.0, 0.0], [10.0, 0.0]])],
                color="gray",
            )
        ],
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="plan",
                            label="Plan",
                            strips=[np.array([[0.0, 0.0], [1.0, 0.0]])],
                            color="blue",
                        ),
                        render.dots(
                            name="robot",
                            label="Robot",
                            positions=np.array([[0.0, 0.0]]),
                            color="red",
                        ),
                    ]
                )
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.legend() == ["Reference path", "Plan", "Robot"]


async def test_that_a_legend_sample_shows_the_first_line_and_dot_of_its_label(
    visualize: Visualize,
) -> None:
    description = VisualizationDescription(
        time=types.time(step_size=0.1),
        frames=frames.of(
            [
                VisualizationDescription.Frame(
                    renderings=[
                        render.dots(
                            name="plan/points",
                            label="Plan",
                            positions=np.array([[0.0, 0.0]]),
                            color="#00ff00",
                        ),
                        render.lines(
                            name="plan",
                            label="Plan",
                            strips=[np.array([[0.0, 0.0], [1.0, 0.0]])],
                            color="#0000ff",
                            pattern="dashed",
                        ),
                        render.lines(
                            name="plan/outline",
                            label="Plan",
                            strips=[np.array([[0.0, 0.0], [1.0, 0.0]])],
                            color="#ff0000",
                        ),
                    ]
                )
            ]
        ),
    )

    visualization = await visualize.description(description)

    assert visualization.legend_sample(at="Plan") == [
        "dashed line #0000ffff",
        "dot #00ff00ff",
    ]


async def test_that_frames_written_to_a_stream_are_saved(
    streaming: Streaming,
) -> None:
    saved = await streaming.saved_steps(
        [robot.at(x) for x in [0.0, 1.0, 2.0]], retention=retention.last(steps=10)
    )

    assert saved == [0, 1, 2]


async def test_that_correct_frames_are_retained(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(output_directory=tmp_path, output="results")

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of(robot.at(float(x)) for x in range(4)),
            retention=retention.last(steps=2),
        ),
        key="run",
    )

    assert files.canvas_steps(tmp_path / "results" / "run.frn") == [2, 3]


async def test_that_a_file_being_written_holds_at_most_twice_the_retained_frames(
    streaming: Streaming,
) -> None:
    saved = await streaming.saved_steps_while_writing(
        [robot.at(float(x)) for x in range(7)],
        retention=retention.last(steps=(kept := 2)),
    )

    assert max(len(steps) for steps in saved) <= 2 * kept


async def test_that_a_file_being_written_holds_the_retained_frames(
    streaming: Streaming,
) -> None:
    saved = await streaming.saved_steps_while_writing(
        [robot.at(float(x)) for x in range(5)], retention=retention.last(steps=2)
    )

    assert [steps[-2:] for steps in saved] == [[0], [0, 1], [1, 2], [2, 3], [3, 4]]


async def test_that_the_viewer_shows_every_frame_regardless_of_the_retention(
    tmp_path: Path,
) -> None:
    renderer = StubRenderer(name="stub")
    visualize = visualizer.simulation(
        output_directory=tmp_path, renderer=renderer, view=True
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1),
            frames=frames.of(robot.at(float(x)) for x in range(4)),
            retention=retention.last(steps=1),
        ),
        key="run",
    )

    assert renderer.viewer_steps == [0, 1, 2, 3]


async def test_that_viewer_does_not_show_any_frames_when_viewer_is_disabled(
    tmp_path: Path,
) -> None:
    renderer = StubRenderer(name="stub")
    visualize = visualizer.simulation(
        output_directory=tmp_path, renderer=renderer, view=False
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )

    assert renderer.viewer_steps == []
