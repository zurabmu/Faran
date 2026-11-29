from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname, urlopen
import json

from faran_visualizer import (
    CanvasRenderer,
    Info,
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
from tests.dsl import files, robot

from pytest import MonkeyPatch, raises

import numpy as np


async def test_that_canvas_renderer_saves_a_visualization_file(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )

    await visualize(
        VisualizationDescription(time_step_size=0.1, frames=frames.of([robot.at(0.0)])),
        key="run",
    )

    assert files.in_directory(tmp_path / "results") == ["run.frn"]


async def test_that_frames_of_a_saved_visualization_are_counted(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )

    await visualize(
        VisualizationDescription(
            time_step_size=0.1, frames=frames.of([robot.at(0.0), robot.at(1.0)])
        ),
        key="run",
    )
    saved = read(tmp_path / "results" / "run.frn", renderer=CanvasRenderer())

    assert CanvasRenderer.frame_count(saved.contents.decode("utf-8")) == 2


async def test_that_canvas_visualization_holds_one_line_per_frame(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time_step_size=0.5,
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
    data, *saved = files.canvas_lines(tmp_path / "results" / "run.frn")

    assert data["timeStepSize"] == 0.5
    assert [frame["step"] for frame in saved] == [0, 1]
    assert [frame["renderings"][0]["positions"] for frame in saved] == [
        [[0.0, 2.0]],
        [[1.0, 2.0]],
    ]
    assert saved[0]["renderings"][0]["style"]["color"] == [255, 0, 0, 128]
    assert saved[1]["info"] == [{"label": "Speed", "value": 2.0, "unit": "m/s"}]


async def test_that_canvas_visualization_holds_the_samples_of_each_chart(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time_step_size=0.1,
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
    data, frame = files.canvas_lines(tmp_path / "results" / "run.frn")

    assert [line["name"] for line in data["charts"][0]["lines"]] == [
        "Speed",
        "Limit",
    ]
    assert frame["samples"] == [[1.5, 3.0]]


async def test_that_canvas_visualization_keeps_small_samples_above_zero(
    tmp_path: Path,
) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time_step_size=0.1,
        plots=[Plot(name="Risk", lines=[risk := Plot.Line(label="Risk")], scale="log")],
        frames=frames.of([VisualizationDescription.Frame(lines={risk: 1.25e-10})]),
    )

    await visualize(description, key="run")
    _, frame = files.canvas_lines(tmp_path / "results" / "run.frn")

    assert frame["samples"] == [[1.25e-10]]


def test_that_canvas_frame_holds_its_renderings() -> None:
    frame = json.loads(
        CanvasRenderer.frame_json(
            renderings=[
                render.lines(
                    name="plan",
                    label="plan",
                    strips=[np.array([[0.0, 0.0], [1.0, 1.0]])],
                    color="#00ff00",
                    pattern="dashed",
                )
            ]
        )
    )

    assert frame["renderings"] == [
        {
            "kind": "lines",
            "name": "plan",
            "strips": [[[0.0, 0.0], [1.0, 1.0]]],
            "style": {"color": [0, 255, 0, 255], "width": 2.0, "pattern": "dashed"},
        }
    ]


async def test_that_viewing_a_canvas_visualization_opens_a_page_that_plays_it(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    await visualize(
        VisualizationDescription(time_step_size=0.1, frames=frames.of([robot.at(0.0)])),
        key="run",
    )

    view(tmp_path / "results" / "run.frn")

    (url,) = opened
    page = Path(url2pathname(urlparse(url).path)).read_text(encoding="utf-8")
    assert "FaranCanvas.player.mount" in page
    assert '"timeStepSize":0.1' in page


async def test_that_the_canvas_viewer_serves_every_frame_as_it_is_written(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    visualize = visualizer.simulation(
        output="results",
        output_directory=tmp_path,
        renderer=CanvasRenderer(),
        view=True,
    )

    await visualize(
        VisualizationDescription(
            time_step_size=0.1, frames=frames.of(robot.at(float(x)) for x in range(3))
        ),
        key="run",
    )

    (url,) = opened
    with urlopen(url + "events", timeout=5) as response:
        events = response.read().decode("utf-8")
    with urlopen(url, timeout=5) as response:
        page = response.read().decode("utf-8")
    assert events.count("event: frame") == 3
    assert "FaranCanvas.player.mount" in page


def test_that_a_file_cannot_be_shown_when_it_is_not_a_visualization_file(
    tmp_path: Path,
) -> None:
    _ = (path := tmp_path / "run.json").write_text('{"timeStepSize": 0.1}')

    with raises(UnknownVisualizationError, match=r"run\.json"):
        show(path)


async def test_that_canvas_visualization_holds_the_legend(tmp_path: Path) -> None:
    visualize = visualizer.simulation(
        output="results", output_directory=tmp_path, renderer=CanvasRenderer()
    )
    description = VisualizationDescription(
        time_step_size=0.1,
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
    data, *_ = files.canvas_lines(tmp_path / "results" / "run.frn")

    assert data["legend"] == [
        {
            "label": "Plan",
            "marks": [
                {
                    "kind": "line",
                    "color": [0, 255, 0, 255],
                    "width": 2.0,
                    "pattern": "dotted",
                },
                {"kind": "dot", "color": [0, 255, 0, 255], "size": 5.0},
            ],
        }
    ]
