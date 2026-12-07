from typing import Sequence

from faran import (
    PlanarPoseReference,
    PlanarPoseTrajectory,
    PoseTrackingErrorMetricResult,
    StateSequence,
)
from faran.types import PlanarFramePoses, PlanarFramePoseExtractor, StateTrajectories

from faran_visualizer import Info, Plot, VisualizationDescription, frames, render

from jaxtyping import Float
from numtypes import Array

import numpy as np


def arm_visualization[StateBatchT](
    *,
    states: StateSequence[StateBatchT],
    trajectories: Sequence[StateTrajectories[StateSequence[StateBatchT]]],
    joints: Sequence[PlanarFramePoseExtractor[StateBatchT]],
    tip: PlanarFramePoseExtractor[StateBatchT],
    circle: PlanarPoseTrajectory[PlanarPoseReference],
    errors: PoseTrackingErrorMetricResult,
    time_step_size: float,
) -> VisualizationDescription:
    batch = states.batched()
    chain = np.stack(
        [positions_of(frame.poses(batch)) for frame in [*joints, tip]], axis=1
    )
    plans = [
        positions_of(tip.poses(trajectory.optimal.batched()))
        for trajectory in trajectories
    ]
    references = circle.query(time_step_size * np.arange(len(chain))).poses()

    return describe(
        chain=chain,
        plans=plans,
        references=np.stack([references.x(), references.y()], axis=1),
        errors=errors.position,
        time_step_size=time_step_size,
    )


def positions_of(poses: PlanarFramePoses) -> Float[Array, "T 2"]:
    return np.stack([poses.x()[:, 0], poses.y()[:, 0]], axis=1)


def describe(
    *,
    chain: Float[Array, "T F 2"],
    plans: Sequence[Float[Array, "H 2"]],
    references: Float[Array, "T 2"],
    errors: Float[Array, " T"],
    time_step_size: float,
) -> VisualizationDescription:
    error = Plot.Line(label="Tip position error")
    time = Info(label="Time", unit="s")

    return VisualizationDescription(
        time_step_size=time_step_size,
        frames=frames.of(
            VisualizationDescription.Frame(
                renderings=[
                    render.lines(
                        name="arm", label="Arm", strips=[chain[step]], color="#7f83f0"
                    ),
                    render.lines(
                        name="tip/path",
                        label="Tip path",
                        strips=[chain[: step + 1, -1]],
                        color="#ffd2c299",
                        width=1.0,
                    ),
                    render.lines(
                        name="tip/optimal",
                        label="Optimal plan of the tip",
                        strips=[plan],
                        color="#ffd2c2",
                        width=1.5,
                    ),
                    render.dots(
                        name="tip/reference",
                        label="Tip reference",
                        positions=references[step : step + 1],
                        color="#ffa487",
                        size=6.0,
                    ),
                ],
                lines={error: float(errors[step])},
                info={time: step * time_step_size},
            )
            for step, plan in enumerate(plans)
        ),
        background=[
            render.lines(
                name="circle",
                label="Circle",
                strips=[references],
                color="#a3a6ff99",
                width=1.0,
                pattern="dashed",
            )
        ],
        plots=[Plot(name="Tracking error", lines=[error], unit="m")],
        info=[time],
    )
