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

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Progress") == approx([2.0, 4.0])
    assert visualization.plot_line(at="Path Length") == approx([20.0, 20.0])


@mark.parametrize(
    ["max_contouring_error", "max_lag_error", "error"],
    [
        (max_contouring_error := 0.5, max_lag_error := None, error := "Contouring"),
        (max_contouring_error := None, max_lag_error := 0.5, error := "Lag"),
    ],
    ids=["contouring error", "lag error"],
)
async def test_that_the_maximum_error_is_plotted_as_upper_and_lower_bounds(
    mpcc: MpccData,
    visualize: Visualize,
    max_contouring_error: float | None,
    max_lag_error: float | None,
    error: str,
) -> None:
    description = mpcc.description(
        max_contouring_error=max_contouring_error, max_lag_error=max_lag_error
    )

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Upper Bound") == approx([0.5, 0.5])
    assert visualization.plot_line(at="Lower Bound") == approx([-0.5, -0.5])
    assert visualization.plot_of(at="Upper Bound") == visualization.plot_of(
        at=f"{error} Error"
    )


async def test_that_errors_have_no_bounds_without_a_maximum_error(
    mpcc: MpccData, visualize: Visualize
) -> None:
    visualization = await visualize.mpcc(mpcc.description())

    assert "Upper Bound" not in visualization.plot_line_names()
    assert "Lower Bound" not in visualization.plot_line_names()


async def test_that_the_tracking_errors_are_computed_from_the_reference(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        frames_of_steps=[
            mpcc.frame(x=0.0, y=0.0, path_parameter=0.0),
            mpcc.frame(x=3.0, y=1.0, path_parameter=1.0),
        ]
    )

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Contouring Error") == approx([0.0, -1.0])
    assert visualization.plot_line(at="Lag Error") == approx([0.0, -2.0])


async def test_that_the_weighted_and_median_risk_of_the_rollouts_are_plotted(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        plots=lambda plots: [*plots.all, plots.risk],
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

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Selected") == approx([3.0, 3.0])
    assert visualization.plot_line(at="Median") == approx([4.0, 2.0])


async def test_that_zero_risk_is_plotted_as_a_small_positive_number(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        plots=lambda plots: [*plots.all, plots.risk],
        frames_of_steps=[
            mpcc.frame(
                risk=mpcc.risk([[0.0, 0.0]]), control=mpcc.control(weights=[0.5, 0.5])
            )
        ],
    )

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Selected")[0] > 0.0
    assert visualization.plot_line(at="10-90% (lower)")[0] > 0.0


async def test_that_risk_is_not_plotted_by_default(
    mpcc: MpccData, visualize: Visualize
) -> None:
    visualization = await visualize.mpcc(mpcc.description())

    assert "Selected" not in visualization.plot_line_names()


def test_that_only_the_selected_plots_are_shown(mpcc: MpccData) -> None:
    description = MpccVisualizer.create().description_of(
        mpcc.description(plots=lambda plots: [plots.progress])
    )

    assert [plot.name for plot in description.plots] == ["Path Progress"]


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
        plots=lambda plots: [*plots.all, speed_plot],
    )

    visualization = await visualize.mpcc(description)

    assert visualization.plot_line(at="Speed") == approx([1.0, 2.0])
    assert MpccVisualizer.create().description_of(description).plots[-1] is speed_plot


async def test_that_the_traveled_path_holds_every_position_so_far(
    mpcc: MpccData, visualize: Visualize
) -> None:
    description = mpcc.description(
        frames_of_steps=[mpcc.frame(x=0.0), mpcc.frame(x=1.0), mpcc.frame(x=2.0)]
    )

    visualization = await visualize.mpcc(description)

    assert visualization.lines(at="ego/path", step=1) == [[[0.0, 0.0], [1.0, 0.0]]]


async def test_that_only_mpcc_descriptions_can_be_visualized(mpcc: MpccData) -> None:
    mpcc_visualizer = MpccVisualizer.create()

    assert await mpcc_visualizer.can_visualize(mpcc.description())
    assert not await mpcc_visualizer.can_visualize("not a description")


def test_that_the_default_plots_are_progress_and_tracking_errors(
    mpcc: MpccData,
) -> None:
    plots: MpccPlots = MpccVisualizer.create().plots_from(mpcc.description())

    assert plots.all == [plots.progress, plots.tracking_errors]
