from typing import Any, Protocol, Sequence

from faran import Control, Risk
from faran.types import StateTrajectories
from faran_visualizer import (
    AugmentedState,
    MpccVisualizationDescription,
    ObstaclePoses,
    ObstacleStates,
    PlotSelection,
)


class ObstacleHistory(Protocol):
    def at(self, *, time_step: int) -> ObstaclePoses:
        """Returns the obstacle poses at the step."""
        ...


def mpcc_frames(
    states: Sequence[AugmentedState],
    trajectories: Sequence[StateTrajectories[Any]],
    *,
    obstacles: ObstacleHistory | None = None,
    obstacle_observations: ObstacleHistory | None = None,
    obstacle_forecasts: Sequence[ObstacleStates] | None = None,
    controls: Sequence[Control[Any, Any]] | None = None,
    risks: Sequence[Risk] | None = None,
) -> list[MpccVisualizationDescription.Frame]:
    """Returns one MPCC frame per planning step of a finished run, from the state before
    each step and the data a metric registry collected."""
    return [
        MpccVisualizationDescription.Frame(
            state=state,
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
        for step, (state, trajectory) in enumerate(zip(states, trajectories))
    ]


def mpcc_plots(*, with_risk: bool) -> PlotSelection:
    """Returns a selection of the default MPCC plots, with the risk plot if `with_risk`."""
    if with_risk:
        return lambda plots: [*plots.all, plots.risk]

    return lambda plots: plots.all
