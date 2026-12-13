from typing import Sequence
from dataclasses import dataclass

from faran import (
    Mppi,
    MetricRegistry,
    PlanarPoint,
    PlanarPose,
    PlanarPoseTrackingErrorMetric,
    metrics,
)
from faran.numpy import (
    collectors,
    costs,
    extract,
    model,
    mppi,
    sampler,
    temperature,
    trajectory,
    types,
)
from faran.costs import NumPyExternalPlanarPoseReference
from faran.models import NumPySerialFrameExtractor, NumPySerialModel
from faran.trajectories import NumPyPlanarPoseTrajectory

import numpy as np

type State = types.serial.State
type StateBatch = types.serial.StateBatch
type InputSequence = types.serial.ControlInputSequence


@dataclass(kw_only=True, frozen=True)
class NumPyArmPlannerConfiguration:
    planner: Mppi[State, InputSequence]
    model: NumPySerialModel
    time: types.Time
    trajectory: NumPyPlanarPoseTrajectory
    reference: NumPyExternalPlanarPoseReference
    tip: NumPySerialFrameExtractor
    joints: Sequence[NumPySerialFrameExtractor]
    registry: MetricRegistry
    error_metric: PlanarPoseTrackingErrorMetric[StateBatch]
    initial_state: State
    nominal_input: InputSequence


class configure:
    @staticmethod
    def tip_following_circle() -> NumPyArmPlannerConfiguration:
        serial = model.serial
        time = types.time(step_size=0.02)
        arm = serial.dynamical(
            mount=serial.mount.fixed(),
            links=[
                types.serial.link.create(
                    joint=types.serial.joint.revolute(effort_limits=(-30.0, 30.0)),
                    mass=1.0,
                    center_of_mass=PlanarPoint.of(x=0.25),
                    inertia=0.02,
                ),
                types.serial.link.create(
                    joint=types.serial.joint.revolute(
                        origin=PlanarPose.of(x=0.5), effort_limits=(-15.0, 15.0)
                    ),
                    mass=0.6,
                    center_of_mass=PlanarPoint.of(x=0.2),
                    inertia=0.008,
                ),
            ],
            tip_wrench=serial.tip_wrench.none(),
            gravity=9.81,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=2
            ),
        )
        circle = trajectory.planar.pose.circle(
            center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
        )
        reference = costs.tracking.reference.external(
            circle.query(time.at(np.arange(1, (horizon := 30) + 1)))
        )
        tip = extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0))
        planner = (
            trajectories_collector := collectors.trajectories.decorating(
                state_collector := collectors.states.decorating(
                    mppi.base(
                        model=arm,
                        cost_function=costs.combined(
                            costs.tracking.planar_pose(
                                reference=reference,
                                frame=tip,
                                time=time,
                                position_weights={"along": 2000.0, "across": 2000.0},
                                velocity_weights={"x": 20.0, "y": 20.0},
                            ),
                            costs.comfort.control_effort(
                                weights=np.array([0.001, 0.001])
                            ),
                        ),
                        sampler=sampler.gaussian(
                            standard_deviation=np.array([1.0, 0.5]),
                            rollout_count=512,
                            to_batch=types.simple.control_input_batch.create,
                            seed=0,
                        ),
                        temperature=temperature.constant(10.0),
                    ),
                    transformer=types.serial.state_sequence.of_states,
                ),
                model=arm,
            )
        )

        return NumPyArmPlannerConfiguration(
            planner=planner,
            model=arm,
            time=time,
            trajectory=circle,
            reference=reference,
            tip=tip,
            joints=[extract.serial.frame(arm, link=link) for link in (1, 2)],
            registry=metrics.registry(
                error_metric := metrics.planar_pose_tracking_error(
                    reference=circle, frame=tip, time=time
                ),
                collectors=collectors.registry(state_collector, trajectories_collector),
            ),
            error_metric=error_metric,
            initial_state=types.serial.state.create(
                # The tip starts on the circle, at (0.55, 0.3)
                positions=np.array([-0.193, 1.616]),
                velocities=np.zeros(2),
            ),
            nominal_input=types.serial.control_input_sequence.create(
                efforts=np.zeros((horizon, 2))
            ),
        )
