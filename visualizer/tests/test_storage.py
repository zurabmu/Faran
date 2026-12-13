from pathlib import Path

from faran.numpy import types
from faran_visualizer import (
    VisualizationDescription,
    frames,
    UnknownVisualizationError,
    Visualization,
    read,
    view,
    visualizer,
)
from tests.dsl import StubRenderer, robot

from pytest import raises


async def test_that_a_visualization_is_opened_by_the_renderer_that_saved_it(
    tmp_path: Path,
) -> None:
    canvas = StubRenderer(name="canvas")
    rerun = StubRenderer(name="rerun")
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=rerun
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )
    view(tmp_path / "results" / "run.frn", renderers=[canvas, rerun])

    assert len(canvas.viewed) == 0
    assert len(rerun.viewed) == 1


async def test_that_a_visualization_has_the_same_contents_it_was_saved_with(
    tmp_path: Path,
) -> None:
    renderer = StubRenderer(
        name="stub", contents=(contents := b"first line\nsecond line\n")
    )
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=renderer
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )
    view(tmp_path / "results" / "run.frn", renderers=[renderer])

    assert renderer.viewed == [Visualization(title="run", contents=contents)]


async def test_that_a_visualization_file_starts_with_a_header_specifying_the_renderer(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=StubRenderer(name="stub", contents=b"data"),
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )

    assert (tmp_path / "results" / "run.frn").read_bytes() == (
        b'FARAN VISUALIZATION\n{"renderer":"stub"}\ndata'
    )


def test_that_a_visualization_file_cannot_be_opened_when_it_has_no_header(
    tmp_path: Path,
) -> None:
    _ = (path := tmp_path / "run.frn").write_bytes(b'{"timeStepSize": 0.1}')

    with raises(UnknownVisualizationError, match="FARAN VISUALIZATION"):
        view(path, renderers=[StubRenderer(name="stub")])


def test_that_a_visualization_file_cannot_be_opened_when_its_header_is_not_valid(
    tmp_path: Path,
) -> None:
    _ = (path := tmp_path / "run.frn").write_bytes(
        b"FARAN VISUALIZATION\nrenderer: stub\ndata"
    )

    with raises(UnknownVisualizationError, match="second line"):
        view(path, renderers=[StubRenderer(name="stub")])


async def test_that_a_visualization_file_cannot_be_opened_when_none_of_the_renderers_saved_it(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=StubRenderer(name="rerun"),
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )

    with raises(UnknownVisualizationError, match="'rerun'"):
        view(tmp_path / "results" / "run.frn", renderers=[StubRenderer(name="canvas")])


async def test_that_several_visualizations_are_opened_together(tmp_path: Path) -> None:
    renderer = StubRenderer(name="stub")
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=renderer
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="first",
    )
    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="second",
    )
    view(
        [tmp_path / "results" / "first.frn", tmp_path / "results" / "second.frn"],
        renderers=[renderer],
    )

    assert [it.title for it in renderer.viewed] == ["first", "second"]


async def test_that_a_visualization_is_read_as_it_is_passed_to_its_renderer_when_viewed(
    tmp_path: Path,
) -> None:
    renderer = StubRenderer(name="stub", contents=b"data")
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=renderer
    )

    await visualize(
        VisualizationDescription(
            time=types.time(step_size=0.1), frames=frames.of([robot.at(0.0)])
        ),
        key="run",
    )
    view(path := tmp_path / "results" / "run.frn", renderers=[renderer])

    assert read(path, renderer=renderer) == renderer.viewed[0]
