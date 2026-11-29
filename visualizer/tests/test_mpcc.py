from typing import Callable

from faran_visualizer import MpccPlots, MpccVisualizer, Plot
from tests.dsl import MpccData, Visualize

from pytest import approx, mark


async def test_that_progress_is_plotted_with_the_path_length_as_bound(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        frames_of_steps=[
            mpcc.frame(x=0.0, path_parameter=2.0),
            mpcc.frame(x=1.0, path_parameter=4.0),
        ],
        path_length=20.0,
    )
    progress = MpccVisualizer.create().plots_from(description).progress

    visualization = await visualize.mpcc(description)

    (line,) = progress.lines
    (bound,) = progress.bounds
    assert visualization.samples(of=line) == approx([2.0, 4.0])
    assert visualization.samples(of=bound) == approx([20.0, 20.0])


@mark.parametrize(
    ["max_contouring_error", "max_lag_error", "error_plot"],
    [
        (
            max_contouring_error := 0.5,
            max_lag_error := None,
            error_plot := lambda plots: plots.contouring_error,
        ),
        (
            max_contouring_error := None,
            max_lag_error := 0.5,
            error_plot := lambda plots: plots.lag_error,
        ),
    ],
    ids=["contouring error", "lag error"],
)
async def test_that_the_maximum_error_is_plotted_as_upper_and_lower_bounds(
    mpcc: MpccData,
    visualize: Visualize,
    max_contouring_error: float | None,
    max_lag_error: float | None,
    error_plot: Callable[[MpccPlots], Plot],
) -> None:
    description = mpcc.description(
        max_contouring_error=max_contouring_error, max_lag_error=max_lag_error
    )
    error = error_plot(MpccVisualizer.create().plots_from(description))

    visualization = await visualize.mpcc(description)

    assert sorted(visualization.samples(of=bound) for bound in error.bounds) == [
        approx([-0.5, -0.5]),
        approx([0.5, 0.5]),
    ]


@mark.parametrize(
    "error_plot",
    [lambda plots: plots.contouring_error, lambda plots: plots.lag_error],
    ids=["contouring error", "lag error"],
)
def test_that_errors_have_no_bounds_without_a_maximum_error(
    mpcc: MpccData, error_plot: Callable[[MpccPlots], Plot]
) -> None:
    error = error_plot(MpccVisualizer.create().plots_from(mpcc.description()))

    assert len(error.bounds) == 0


async def test_that_the_tracking_errors_of_each_frame_are_plotted(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        frames_of_steps=[
            mpcc.frame(contouring_error=0.1, lag_error=0.3),
            mpcc.frame(x=1.0, contouring_error=-0.2, lag_error=0.4),
        ]
    )
    plots = MpccVisualizer.create().plots_from(description)

    visualization = await visualize.mpcc(description)

    (contouring,) = plots.contouring_error.lines
    (lag,) = plots.lag_error.lines
    assert visualization.samples(of=contouring) == approx([0.1, -0.2])
    assert visualization.samples(of=lag) == approx([0.3, 0.4])


async def test_that_the_weighted_and_median_risk_of_the_rollouts_are_plotted(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        plots=lambda plots: [*plots.default, plots.risk],
        frames_of_steps=[
            mpcc.frame(
                risk=mpcc.risk([[1.0, 2.0, 6.0], [1.0, 2.0, 6.0]]),
                control=mpcc.control(weights=[0.5, 0.5, 0.0]),
            ),
            mpcc.frame(
                risk=mpcc.risk([[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]]),
                control=mpcc.control(weights=[0.0, 0.0, 1.0]),
            ),
        ],
    )
    risk = MpccVisualizer.create().plots_from(description).risk

    visualization = await visualize.mpcc(description)

    selected, median = risk.lines
    assert visualization.samples(of=selected) == approx([3.0, 3.0])
    assert visualization.samples(of=median) == approx([4.0, 2.0])


async def test_that_zero_risk_is_plotted_as_a_small_positive_number(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        plots=lambda plots: [*plots.default, plots.risk],
        frames_of_steps=[
            mpcc.frame(
                risk=mpcc.risk([[0.0, 0.0]]), control=mpcc.control(weights=[0.5, 0.5])
            )
        ],
    )
    risk = MpccVisualizer.create().plots_from(description).risk

    visualization = await visualize.mpcc(description)

    assert all(visualization.samples(of=line)[0] > 0.0 for line in risk.lines)
    assert all(visualization.band_samples(of=band)[0][0] > 0.0 for band in risk.bands)


def test_that_only_the_selected_plots_are_shown(mpcc: MpccData) -> None:
    description = mpcc.description(plots=lambda plots: [plots.progress])
    mpcc_visualizer = MpccVisualizer.create()

    shown = mpcc_visualizer.description_of(description).plots

    assert [plot.name for plot in shown] == [
        mpcc_visualizer.plots_from(description).progress.name
    ]


async def test_that_extra_plots_are_shown_after_the_default_plots(
    mpcc: MpccData, visualize: Visualize
) -> None:
    speed = Plot.Line(label="Speed")
    speed_plot = Plot(name="Speed", lines=[speed])
    description = mpcc.description(
        frames_of_steps=[
            mpcc.frame(lines={speed: 1.0}),
            mpcc.frame(x=1.0, lines={speed: 2.0}),
        ],
        plots=lambda plots: [*plots.default, speed_plot],
    )

    visualization = await visualize.mpcc(description)

    assert visualization.samples(of=speed) == approx([1.0, 2.0])
    assert MpccVisualizer.create().description_of(description).plots[-1] is speed_plot


async def test_that_only_mpcc_descriptions_can_be_visualized(mpcc: MpccData) -> None:
    mpcc_visualizer = MpccVisualizer.create()

    assert await mpcc_visualizer.can_visualize(mpcc.description())
    assert not await mpcc_visualizer.can_visualize("not a description")
