from typing import AsyncIterator, Callable, Mapping, Protocol, Sequence
from dataclasses import dataclass, field

from faran import (
    Path,
    ExplicitBoundary,
    BoundaryPoints,
    ReferencePoints,
    ControlInputSequence,
    Weights,
    Control,
    Risk,
    types,
)
from faran.types import ObstaclePositions

from faran_visualizer.api.config import OutputPath
from faran_visualizer.api.simulation import SimulationVisualizer
from faran_visualizer.array import Array, JaxArray
from faran_visualizer.driving import (
    DrivingGeometry,
    Poses,
    Sizes,
    Strips,
    Styles,
    boundaries,
    ego_body,
    ego_info,
    forecasts,
    ghost,
    nominal_plan,
    obstacle_bodies,
    observations,
    optimal_plan,
    points_from,
    reference,
    road,
    traveled_path,
    uncertainties,
)
from faran_visualizer.inputs import Plot, Plots, Road, Types
from faran_visualizer.visualization import (
    FrameProvider,
    FrameRetention,
    Info,
    Renderer,
    Rendering,
    Points,
    VisualizationDescription,
    default_retention,
    numbered,
)
from faran_visualizer.theme import Theme

from jaxtyping import Float

import numpy as np

type PhysicalState = types.numpy.bicycle.State | types.jax.bicycle.State
type VirtualState = types.numpy.simple.State | types.jax.simple.State
type AugmentedState = types.augmented.State[PhysicalState, VirtualState]
type PhysicalStateSequence = (
    types.numpy.bicycle.StateSequence | types.jax.bicycle.StateSequence
)
type VirtualStateSequence = (
    types.numpy.simple.StateSequence | types.jax.simple.StateSequence
)
type AugmentedStateSequence = types.augmented.State[
    PhysicalStateSequence, VirtualStateSequence
]
type PathParameters = types.numpy.PathParameters
type ObstaclePoseValues = Float[Array, " K"] | Float[JaxArray, " K"]
type PositionCovariances = Float[Array, "H 2 2 K"] | Float[JaxArray, "H 2 2 K"]

MINIMUM_PLOTTED_RISK = 1e-10


class ObstaclePoses(Protocol):
    """The poses of the obstacles at one step."""

    def x(self) -> ObstaclePoseValues:
        """Returns the x-coordinates of the obstacles."""
        ...

    def y(self) -> ObstaclePoseValues:
        """Returns the y-coordinates of the obstacles."""
        ...

    def heading(self) -> ObstaclePoseValues:
        """Returns the headings of the obstacles."""
        ...


@dataclass(kw_only=True, frozen=True)
class MpccPlots:
    """The plots `MpccVisualizer` creates for one visualization description.

    Attributes:
        progress: The path parameter, with the path length as a bound.
        tracking_errors: The chart of the contouring and lag errors.
        contouring_error: The contouring error. The plot has bounds when the
            description sets `max_contouring_error`.
        lag_error: The lag error. The plot has bounds when the description sets
            `max_lag_error`.
        risk: The risk of the selected and median rollouts. Every frame must contain a
            control and a risk when the risk plot is shown.
    """

    progress: Plot
    tracking_errors: Plot.Chart
    contouring_error: Plot
    lag_error: Plot
    risk: Plot

    @property
    def default(self) -> list[Plot | Plot.Chart]:
        """The plots `MpccVisualizer` shows by default, in order."""
        return [self.progress, self.tracking_errors]


class PlotSelection(Protocol):
    def __call__(self, plots: MpccPlots, /) -> Plots:
        """Returns the plots to show, in order, given the `plots` that `MpccVisualizer`
        creates.

        Example:
            Show the risk plot and the speed of the ego after the default plots:

            ```python
            speed = Plot.Line(label="Speed")

            MpccVisualizationDescription(
                ...,
                plots=lambda plots: [
                    *plots.default,
                    plots.risk,
                    Plot(name="Speed", lines=[speed], unit="m/s"),
                ],
            )
            ```
        """
        ...


def default_plots(plots: MpccPlots) -> Plots:
    return plots.default


def no_position_covariances(forecast: object) -> None:
    return None


@dataclass(kw_only=True, frozen=True)
class MpccVisualizationDescription[StateT: AugmentedState, ForecastT = None]:
    """What to show for a simulation where an MPCC problem formulation was used for the
    trajectory planning of an automated driving vehicle.

    Attributes:
        reference: The reference path the ego follows.
        time_step_size: The time between two steps, in seconds.
        frames: Provides one frame per step.
        path_parameter: Extracts the path parameter from a state of the ego, such as
            `extract.mpcc.path_parameters().of_state`.
        forecast_positions: Extracts the positions of a forecast, such as
            `extract.planar.obstacle_positions().of_states`. Required when the
            frames contain forecasts.
        forecast_position_covariances: Extracts the covariances of the positions of
            a forecast, such as `extract.planar.obstacle_position_covariances()`.
            Uncertainty ellipses are rendered only when an extractor is given.
        wheelbase: The length of the boxes rendered for the ego and the obstacles, in
            meters. Required when the ego or the obstacles are rendered as boxes.
        vehicle_width: The width of the boxes rendered for the ego and the obstacles,
            in meters. Required when the ego or the obstacles are rendered as boxes.
        max_contouring_error: The maximum contouring error, in meters. The contouring
            error plot shows the maximum as an upper bound and the negated maximum as
            a lower bound.
        max_lag_error: The maximum lag error, in meters. The lag error plot shows the
            maximum as an upper bound and the negated maximum as a lower bound.
        vehicle_type: `"car"` and `"triangle"` render the ego as a box, and
            `"circle"` renders the ego as a circle.
        obstacle_shape: `"rectangle"` renders the obstacles as boxes, and `"circle"`
            renders the obstacles as circles.
        vehicle_radius: The radius of the ego, in meters. Required when
            `vehicle_type` is `"circle"`.
        obstacle_radius: The radius of the obstacles, in meters. Required when
            `obstacle_shape` is `"circle"`.
        network: The lanes to render.
        boundary: The corridor boundary to render.
        plots: Chooses the plots to show.
        retention: Determines which frames are kept.
    """

    reference: Path[PathParameters, ReferencePoints]
    time_step_size: float
    frames: "FrameProvider[MpccVisualizationDescription.Frame[StateT, ForecastT]]"
    path_parameter: Callable[[StateT], float]
    forecast_positions: Callable[[ForecastT], ObstaclePositions] | None = None
    forecast_position_covariances: Callable[[ForecastT], PositionCovariances | None] = (
        no_position_covariances
    )
    wheelbase: float | None = None
    vehicle_width: float | None = None
    max_contouring_error: float | None = None
    max_lag_error: float | None = None
    vehicle_type: Types.Vehicle = "car"
    obstacle_shape: Types.ObstacleShape = "rectangle"
    vehicle_radius: float | None = None
    obstacle_radius: float | None = None
    network: Road.Network = field(default_factory=Road.Network.empty)
    boundary: ExplicitBoundary | None = None
    plots: PlotSelection = default_plots
    retention: FrameRetention = field(default_factory=default_retention)

    @dataclass(kw_only=True, frozen=True)
    class Frame[FrameStateT: AugmentedState, FrameForecastT = None]:
        """A description of one simulation step. Each optional part that is rendered,
        such as `optimal` or `obstacles`, must be given either in every frame or in no
        frame.

        Attributes:
            state: The state of the ego.
            traveled: The states of the ego up to and including the step.
            contouring_error: The contouring error of the ego, in meters.
            lag_error: The lag error of the ego, in meters.
            optimal: The optimal plan of the step.
            nominal: The nominal plan of the step. The nominal plan is rendered only
                when `optimal` is given.
            obstacles: The poses of the obstacles at the step.
            observations: The observed poses of the obstacles at the step. The
                observations are rendered only when `obstacles` is given.
            forecast: The forecast of the poses of the obstacles over the horizon.
                The forecast is rendered only when `obstacles` is given.
            control: The control of the step. The risk plot uses the trajectory
                weights of the control.
            risk: The risk of each rollout over the horizon, for the risk plot.
            lines: The sample of each line of the added plots.
            bands: The lower and upper sample of each band of the added plots.
            bounds: The sample of each bound of the added plots.
        """

        state: FrameStateT
        traveled: Sequence[FrameStateT]
        contouring_error: float
        lag_error: float
        optimal: AugmentedStateSequence | None = None
        nominal: AugmentedStateSequence | None = None
        obstacles: ObstaclePoses | None = None
        observations: ObstaclePoses | None = None
        forecast: FrameForecastT | None = None
        control: Control[ControlInputSequence, Weights] | None = None
        risk: Risk | None = None
        lines: Mapping[Plot.Line, float] = field(default_factory=dict)
        bands: Mapping[Plot.Band, tuple[float, float]] = field(default_factory=dict)
        bounds: Mapping[Plot.Bound, float] = field(default_factory=dict)


@dataclass(kw_only=True, frozen=True)
class PlotParts:
    plots: MpccPlots
    progress: Plot.Line
    path_length: Plot.Bound
    contouring_error: Plot.Line
    contouring_bounds: Mapping[Plot.Bound, float]
    lag_error: Plot.Line
    lag_bounds: Mapping[Plot.Bound, float]
    selected_risk: Plot.Line
    median_risk: Plot.Line
    wide_risk_band: Plot.Band
    narrow_risk_band: Plot.Band

    @staticmethod
    def of(description: MpccVisualizationDescription) -> "PlotParts":
        contouring_bounds = symmetric_bounds(description.max_contouring_error)
        lag_bounds = symmetric_bounds(description.max_lag_error)
        plots = MpccPlots(
            progress=Plot(
                name="Path Progress",
                unit="m",
                lines=[progress := Plot.Line(label="Progress")],
                bounds=[path_length := Plot.Bound(label="Path Length")],
            ),
            tracking_errors=Plot.Chart(
                name="Tracking Errors",
                unit="m",
                plots=[
                    contouring_error := Plot(
                        name="Contouring Error",
                        lines=[contouring_line := Plot.Line(label="Contouring Error")],
                        bounds=list(contouring_bounds),
                    ),
                    lag_error := Plot(
                        name="Lag Error",
                        lines=[lag_line := Plot.Line(label="Lag Error")],
                        bounds=list(lag_bounds),
                    ),
                ],
            ),
            contouring_error=contouring_error,
            lag_error=lag_error,
            risk=Plot(
                name="Risk",
                scale="log",
                lines=[
                    selected_risk := Plot.Line(label="Selected"),
                    median_risk := Plot.Line(label="Median"),
                ],
                bands=[
                    wide_risk_band := Plot.Band(label="10-90%"),
                    narrow_risk_band := Plot.Band(label="25-75%"),
                ],
            ),
        )
        return PlotParts(
            plots=plots,
            progress=progress,
            path_length=path_length,
            contouring_error=contouring_line,
            contouring_bounds=contouring_bounds,
            lag_error=lag_line,
            lag_bounds=lag_bounds,
            selected_risk=selected_risk,
            median_risk=median_risk,
            wide_risk_band=wide_risk_band,
            narrow_risk_band=narrow_risk_band,
        )


@dataclass(kw_only=True, frozen=True)
class MpccVisualizer:
    """A visualizer for MPCC simulations.

    Attributes:
        inner: The visualizer that saves the converted visualization description.
        reference_sample_count: The number of points rendered along the reference path.
        boundary_sample_count: The number of points rendered along each corridor
            boundary.
        styles: How each part of the scene is drawn.
        geometry: Computes the positions and outlines that are rendered.
    """

    inner: SimulationVisualizer
    reference_sample_count: int
    boundary_sample_count: int
    styles: Styles
    geometry: DrivingGeometry = field(default_factory=DrivingGeometry.create)

    @staticmethod
    def create(
        *,
        output: str = "mpcc-simulation",
        reference_sample_count: int = 200,
        boundary_sample_count: int = 100,
        output_directory: OutputPath | None = None,
        theme: Theme | None = None,
        renderer: Renderer | None = None,
        view: bool | None = None,
    ) -> "MpccVisualizer":
        """Creates a visualizer that saves visualizations in
        `<output_directory>/<output>`, in the colors of `theme`, with `renderer`, and
        opens the renderer's viewer if `view` is true. Omitted configuration values
        are taken from the global configuration."""
        inner = SimulationVisualizer.create(
            output=output,
            output_directory=output_directory,
            theme=theme,
            renderer=renderer,
            view=view,
        )
        return MpccVisualizer(
            inner=inner,
            reference_sample_count=reference_sample_count,
            boundary_sample_count=boundary_sample_count,
            styles=Styles.of(inner.theme),
        )

    async def __call__(
        self, description: MpccVisualizationDescription, *, key: str
    ) -> None:
        """Saves the simulation in the directory `<output_directory>/<output>`, as a
        visualization file named after `key`. Each frame is saved as soon as the frame
        is provided."""
        await self.inner(self.description_of(description), key=key)

    async def can_visualize(self, data: object) -> bool:
        return isinstance(data, MpccVisualizationDescription)

    def plots_from(self, description: MpccVisualizationDescription) -> MpccPlots:
        """Returns the plots that the visualizer creates for `description`."""
        return PlotParts.of(description).plots

    def description_of(
        self, description: MpccVisualizationDescription
    ) -> VisualizationDescription:
        """Converts the MPCC visualization description into the visualization
        description that `SimulationVisualizer` saves. Each frame is converted as soon
        as the frame is provided."""
        parts = PlotParts.of(description)
        return VisualizationDescription(
            time_step_size=description.time_step_size,
            frames=MpccFrames(visualizer=self, description=description, parts=parts),
            background=self._background_from(description),
            plots=description.plots(parts.plots),
            info=list(ego_info.rows),
            retention=description.retention,
        )

    def frame_of(
        self,
        frame: MpccVisualizationDescription.Frame,
        *,
        description: MpccVisualizationDescription,
        parts: "PlotParts",
        step: int,
    ) -> VisualizationDescription.Frame:
        """Converts one MPCC frame into a frame of the visualization description."""
        risk = risk_samples(frame, parts=parts)
        return VisualizationDescription.Frame(
            renderings=[
                traveled_path(positions_traveled(frame), styles=self.styles),
                *self._plans_of(frame),
                *self._obstacles_of(frame, description=description),
                self._ghost_of(frame, description=description),
                *self._ego_of(frame, description=description),
            ],
            lines={
                **tracking_samples(frame, description=description, parts=parts),
                **risk.lines,
                **frame.lines,
            },
            bands={**risk.bands, **frame.bands},
            bounds={**guide_samples(description, parts=parts), **frame.bounds},
            info=info_samples(frame, description=description, step=step),
        )

    def _ghost_of(
        self,
        frame: MpccVisualizationDescription.Frame,
        *,
        description: MpccVisualizationDescription,
    ) -> Rendering:
        return ghost(
            self.geometry.positions_on(
                description.reference,
                path_parameters=np.array([description.path_parameter(frame.state)]),
            ),
            styles=self.styles,
        )

    def _ego_of(
        self,
        frame: MpccVisualizationDescription.Frame,
        *,
        description: MpccVisualizationDescription,
    ) -> list[Rendering]:
        x, y, heading = pose_of(frame.state)
        return ego_body(
            Poses(x=np.array([x]), y=np.array([y]), heading=np.array([heading])),
            shape=self.geometry.vehicle_shape(
                description.vehicle_type, sizes=sizes_of(description)
            ),
            styles=self.styles,
        )

    def _background_from(
        self, description: MpccVisualizationDescription
    ) -> list[Rendering]:
        return [
            *road(
                surfaces=[
                    self.geometry.lane_surface(lane)
                    for lane in description.network.lanes
                ],
                edges_by_pattern=self.geometry.marked_edges(description.network),
                styles=self.styles,
            ),
            reference(
                self.geometry.samples_of(
                    description.reference, sample_count=self.reference_sample_count
                ),
                styles=self.styles,
            ),
            *self._boundaries_from(description),
        ]

    def _boundaries_from(
        self, description: MpccVisualizationDescription
    ) -> list[Rendering]:
        if (boundary := description.boundary) is None:
            return []

        return [
            boundaries(
                left=positions_in(
                    boundary.left(sample_count=self.boundary_sample_count)
                ),
                right=positions_in(
                    boundary.right(sample_count=self.boundary_sample_count)
                ),
                styles=self.styles,
            )
        ]

    def _plans_of(self, frame: MpccVisualizationDescription.Frame) -> list[Rendering]:
        if (optimal := frame.optimal) is None:
            return []

        return [
            *optimal_plan(positions_of(optimal), styles=self.styles),
            *(
                nominal_plan(positions_of(nominal), styles=self.styles)
                if (nominal := frame.nominal) is not None
                else []
            ),
        ]

    def _obstacles_of(
        self,
        frame: MpccVisualizationDescription.Frame,
        *,
        description: MpccVisualizationDescription,
    ) -> list[Rendering]:
        if (obstacles := frame.obstacles) is None:
            return []

        return [
            *self._forecast_of(frame, description=description),
            *obstacle_bodies(
                self._present(obstacles),
                shape=self.geometry.obstacle_shape(
                    description.obstacle_shape, sizes=sizes_of(description)
                ),
                styles=self.styles,
            ),
            *(
                observations(self._present(observed), styles=self.styles)
                if (observed := frame.observations) is not None
                else []
            ),
        ]

    def _forecast_of(
        self,
        frame: MpccVisualizationDescription.Frame,
        *,
        description: MpccVisualizationDescription,
    ) -> list[Rendering]:
        if (forecast := frame.forecast) is None:
            return []

        assert description.forecast_positions is not None, (
            "The frame contains a forecast, but the description has no "
            "`forecast_positions` to extract the positions of the forecast."
        )
        positions = np.asarray(description.forecast_positions(forecast))
        covariances = description.forecast_position_covariances(forecast)

        return [
            uncertainties(
                self._ellipses_of(positions, covariances=covariances),
                styles=self.styles,
            ),
            *forecasts(self.geometry.forecast_paths(positions), styles=self.styles),
        ]

    def _present(self, obstacles: ObstaclePoses) -> Poses:
        return self.geometry.present(
            x=np.asarray(obstacles.x()),
            y=np.asarray(obstacles.y()),
            heading=np.asarray(obstacles.heading()),
        )

    def _ellipses_of(
        self,
        positions: Float[Array, "H 2 K"],
        *,
        covariances: PositionCovariances | None,
    ) -> Strips:
        if covariances is None:
            return np.empty((0, 0, 2))

        return self.geometry.uncertainty_ellipses(
            positions, covariances=np.asarray(covariances)
        )


@dataclass(frozen=True)
class MpccFrames:
    """Converts each MPCC frame of a description into a frame of a visualization
    description as soon as the MPCC frame is provided."""

    visualizer: MpccVisualizer
    description: MpccVisualizationDescription
    parts: PlotParts

    async def __call__(self) -> AsyncIterator[VisualizationDescription.Frame]:
        async for step, frame in numbered(self.description.frames()):
            yield self.visualizer.frame_of(
                frame, description=self.description, parts=self.parts, step=step
            )


@dataclass(kw_only=True, frozen=True)
class RiskSamples:
    lines: Mapping[Plot.Line, float]
    bands: Mapping[Plot.Band, tuple[float, float]]


def risk_samples(
    frame: MpccVisualizationDescription.Frame, *, parts: PlotParts
) -> RiskSamples:
    if frame.risk is None or frame.control is None:
        return RiskSamples(lines={}, bands={})

    risks = np.maximum(np.asarray(frame.risk).sum(axis=0), MINIMUM_PLOTTED_RISK)
    weights = np.asarray(frame.control.debug.trajectory_weights)
    return RiskSamples(
        lines={
            parts.selected_risk: float((risks * weights).sum()),
            parts.median_risk: float(np.median(risks)),
        },
        bands={
            parts.wide_risk_band: percentiles(risks, lower=10, upper=90),
            parts.narrow_risk_band: percentiles(risks, lower=25, upper=75),
        },
    )


def percentiles(
    risks: Float[Array, " M"], *, lower: float, upper: float
) -> tuple[float, float]:
    return (float(np.percentile(risks, lower)), float(np.percentile(risks, upper)))


def tracking_samples(
    frame: MpccVisualizationDescription.Frame,
    *,
    description: MpccVisualizationDescription,
    parts: PlotParts,
) -> dict[Plot.Line, float]:
    return {
        parts.progress: description.path_parameter(frame.state),
        parts.contouring_error: frame.contouring_error,
        parts.lag_error: frame.lag_error,
    }


def guide_samples(
    description: MpccVisualizationDescription, *, parts: PlotParts
) -> dict[Plot.Bound, float]:
    return {
        parts.path_length: description.reference.path_length,
        **parts.contouring_bounds,
        **parts.lag_bounds,
    }


def info_samples(
    frame: MpccVisualizationDescription.Frame,
    *,
    description: MpccVisualizationDescription,
    step: int,
) -> dict[Info, float]:
    x, y, heading = pose_of(frame.state)
    return ego_info.samples(
        x=x,
        y=y,
        heading=heading,
        path_parameter=description.path_parameter(frame.state),
        path_length=description.reference.path_length,
        time=step * description.time_step_size,
    )


def positions_traveled(frame: MpccVisualizationDescription.Frame) -> Points:
    return np.array([pose_of(state)[:2] for state in frame.traveled])


def pose_of(state: AugmentedState) -> tuple[float, float, float]:
    return state.physical.x, state.physical.y, state.physical.heading


def symmetric_bounds(maximum: float | None) -> dict[Plot.Bound, float]:
    if maximum is None:
        return {}

    return {
        Plot.Bound(label="Upper Bound"): maximum,
        Plot.Bound(label="Lower Bound"): -maximum,
    }


def sizes_of(description: MpccVisualizationDescription) -> Sizes:
    return Sizes(
        wheelbase=description.wheelbase,
        vehicle_width=description.vehicle_width,
        vehicle_radius=description.vehicle_radius,
        obstacle_radius=description.obstacle_radius,
    )


def positions_of(trajectory: AugmentedStateSequence) -> Points:
    return points_from(
        np.asarray(trajectory.physical.x()), np.asarray(trajectory.physical.y())
    )


def positions_in(points: BoundaryPoints) -> Points:
    return np.asarray(points)[:, :2]
