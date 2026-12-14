from typing import Sequence
from dataclasses import dataclass

from faran import (
    MetricRegistry,
    PlanarPoint,
    PlanarPose,
    PlanarPoseTrackingErrorMetric,
    Planner,
    PlannerControl,
    metrics,
)
from faran.numpy import (
    collectors,
    costs,
    extract,
    ilqr,
    model,
    mppi,
    sampler,
    temperature,
    trajectory,
    types,
)
from faran.costs import NumPyFollowingPlanarPoseReference
from faran.models import NumPySerialFrameExtractor, NumPySerialModel
from faran.trajectories import NumPyPlanarPoseTrajectory
from faran.types import NumPyCostFunction, NumPyControlInputBatch, NumPyCosts

import numpy as np

type State = types.serial.State
type StateBatch = types.serial.StateBatch
type InputSequence = types.serial.ControlInputSequence


@dataclass(kw_only=True, frozen=True)
class NumPyArmPlannerConfiguration:
    planner: Planner[State, InputSequence, PlannerControl[InputSequence]]
    model: NumPySerialModel
    time: types.Time
    reference: NumPyFollowingPlanarPoseReference
    tip: NumPySerialFrameExtractor
    joints: Sequence[NumPySerialFrameExtractor]
    registry: MetricRegistry
    error_metric: PlanarPoseTrackingErrorMetric[StateBatch]
    initial_state: State
    nominal_input: InputSequence


@dataclass(kw_only=True, frozen=True)
class NumPyArmTipFollowingCircle:
    arm: NumPySerialModel
    time: types.Time
    circle: NumPyPlanarPoseTrajectory
    reference: NumPyFollowingPlanarPoseReference
    tip: NumPySerialFrameExtractor
    cost_function: NumPyCostFunction[NumPyControlInputBatch, StateBatch, NumPyCosts]
    horizon: int

    @staticmethod
    def create() -> "NumPyArmTipFollowingCircle":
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
            tip=serial.tip.free(),
            gravity=9.81,
            integration_scheme=serial.integration_scheme.semi_implicit_euler(
                time=time, substep_count=2
            ),
        )
        circle = trajectory.planar.pose.circle(
            center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
        )
        reference = costs.tracking.reference.following(
            circle, horizon=(horizon := 30), time=time
        )
        tip = extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0))

        return NumPyArmTipFollowingCircle(
            arm=arm,
            time=time,
            circle=circle,
            reference=reference,
            tip=tip,
            cost_function=costs.combined(
                costs.tracking.planar_pose(
                    reference=reference,
                    frame=tip,
                    time=time,
                    position_weights={"along": 2000.0, "across": 2000.0},
                    velocity_weights={"x": 20.0, "y": 20.0},
                ),
                costs.comfort.control_effort(weights=np.array([0.001, 0.001])),
            ),
            horizon=horizon,
        )

    def configuration_with[C: PlannerControl[InputSequence]](
        self, planner: Planner[State, InputSequence, C]
    ) -> NumPyArmPlannerConfiguration:
        trajectories_collector = collectors.trajectories.decorating(
            state_collector := collectors.states.planner.decorating(
                planner, transformer=types.serial.state_sequence.of_states
            ),
            model=self.arm,
        )

        return NumPyArmPlannerConfiguration(
            planner=trajectories_collector,
            model=self.arm,
            time=self.time,
            reference=self.reference,
            tip=self.tip,
            joints=[extract.serial.frame(self.arm, link=link) for link in (1, 2)],
            registry=metrics.registry(
                error_metric := metrics.planar_pose_tracking_error(
                    reference=self.circle,
                    frame=self.tip,
                    time=self.time,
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
                efforts=np.zeros((self.horizon, 2))
            ),
        )


class configure:
    @staticmethod
    def tip_following_circle_with_mppi() -> NumPyArmPlannerConfiguration:
        task = NumPyArmTipFollowingCircle.create()

        return task.configuration_with(
            mppi.base(
                model=task.arm,
                cost_function=task.cost_function,
                sampler=sampler.gaussian(
                    standard_deviation=np.array([1.0, 0.5]),
                    rollout_count=512,
                    to_batch=types.simple.control_input_batch.create,
                    seed=0,
                ),
                temperature=temperature.constant(10.0),
            )
        )

    @staticmethod
    def tip_following_circle_with_ilqr() -> NumPyArmPlannerConfiguration:
        task = NumPyArmTipFollowingCircle.create()

        return task.configuration_with(
            ilqr.base(
                model=task.arm,
                cost_function=task.cost_function,
                to_states=types.serial.state_batch.wrap,
                to_inputs=types.simple.control_input_batch.create,
            )
        )
