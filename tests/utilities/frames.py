from typing import Any, Protocol, Sequence

from faran import Control, MpccErrorMetricResult, PathParameterSequence, Risk
from faran.types import StateTrajectories
from faran_visualizer import (
    AugmentedState,
    FrameProvider,
    MpccVisualizationDescription,
    ObstacleForecast,
    ObstaclePoses,
    PlotSelection,
    frames,
)


class MpccStates(Protocol):
    @property
    def horizon(self) -> int:
        """Returns the number of collected states."""
        ...

    def step(self, index: int) -> AugmentedState:
        """Returns the state at the given time step index."""
        ...


class MpccPathParameterExtractor[StatesT](Protocol):
    def of_sequence(self, states: StatesT, /) -> PathParameterSequence:
        """Returns the path parameter at each time step of a state sequence."""
        ...


class ObstacleHistory(Protocol):
    def at(self, *, time_step: int) -> ObstaclePoses:
        """Returns the obstacle poses at the step."""
        ...


def mpcc_frames(
    *,
    states: MpccStates,
    path_parameters: PathParameterSequence,
    errors: MpccErrorMetricResult,
    trajectories: Sequence[StateTrajectories[Any]],
    obstacles: ObstacleHistory | None = None,
    obstacle_observations: ObstacleHistory | None = None,
    obstacle_forecasts: Sequence[ObstacleForecast] | None = None,
    controls: Sequence[Control[Any, Any]] | None = None,
    risks: Sequence[Risk] | None = None,
) -> FrameProvider[MpccVisualizationDescription.Frame]:
    """Provides one MPCC frame per planner step of a finished run, from the data that
    was collected during the run."""
    collected = [states.step(it) for it in range(states.horizon)]
    return frames.of(
        MpccVisualizationDescription.Frame(
            state=state,
            path_parameter=path_parameters.step(step),
            traveled=collected[: step + 1],
            contouring_error=float(errors.contouring[step]),
            lag_error=float(errors.lag[step]),
            optimal=trajectory.optimal,
            nominal=trajectory.nominal,
            obstacles=obstacles.at(time_step=step) if obstacles is not None else None,
            observations=(
                obstacle_observations.at(time_step=step)
                if obstacle_observations is not None
                else None
            ),
            forecast=(
                obstacle_forecasts[step] if obstacle_forecasts is not None else None
            ),
            control=controls[step] if controls is not None else None,
            risk=risks[step] if risks is not None else None,
        )
        for step, (state, trajectory) in enumerate(zip(collected, trajectories))
    )


def mpcc_plots(*, with_risk: bool) -> PlotSelection:
    """Returns a selection of the default MPCC plots, with the risk plot if `with_risk`."""
    if with_risk:
        return lambda plots: [*plots.default, plots.risk]

    return lambda plots: plots.default
