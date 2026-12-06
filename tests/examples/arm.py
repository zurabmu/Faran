from typing import Sequence
from dataclasses import dataclass

from faran import (
    DynamicalModel,
    collectors as create_collectors,
    costs as create_costs,
    extract as create_extract,
    model as create_model,
    mppi as create_mppi,
    sampler as create_sampler,
    trajectory as create_trajectory,
    types as create_types,
    ExternalPoseReference,
    MetricRegistry,
    Mppi,
    PlanarPoint,
    PlanarPose,
    PlanarPoseTrajectory,
    metrics,
)
from faran.models import NumPySerialFrameExtractor

import numpy as np
from needy import needs
from tests.dsl import probe

with needs.modules(probe.jax):
    from faran.models import JaxSerialFrameExtractor


@dataclass(kw_only=True, frozen=True)
class ArmPlannerConfiguration[
    StateT,
    StateSequenceT,
    StateBatchT,
    InputSequenceT,
    InputBatchT,
    ReferenceT,
]:
    planner: Mppi[StateT, InputSequenceT]
    model: DynamicalModel[
        StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT
    ]
    circle: PlanarPoseTrajectory[ReferenceT]
    reference: ExternalPoseReference[ReferenceT]
    tip: "NumPySerialFrameExtractor | JaxSerialFrameExtractor"
    joints: "Sequence[NumPySerialFrameExtractor | JaxSerialFrameExtractor]"
    registry: MetricRegistry
    temperature: float
    initial_state: StateT
    nominal_input: InputSequenceT


class numpy:
    @staticmethod
    def tip_following_circle() -> ArmPlannerConfiguration:
        return tip_following_circle(
            mppi=create_mppi.numpy,
            model=create_model.numpy,
            costs=create_costs.numpy,
            extract=create_extract.numpy,
            trajectory=create_trajectory.numpy,
            sampler=create_sampler.numpy,
            collectors=create_collectors.numpy,
            types=create_types.numpy,
        )


class jax:
    @staticmethod
    def tip_following_circle() -> ArmPlannerConfiguration:
        return tip_following_circle(
            mppi=create_mppi.jax,
            model=create_model.jax,
            costs=create_costs.jax,
            extract=create_extract.jax,
            trajectory=create_trajectory.jax,
            sampler=create_sampler.jax,
            collectors=create_collectors.jax,
            types=create_types.jax,
        )


def tip_following_circle(
    *, mppi, model, costs, extract, trajectory, sampler, collectors, types
) -> ArmPlannerConfiguration:
    serial = model.serial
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
            time_step_size=(time_step_size := 0.02), substep_count=2
        ),
    )
    circle = trajectory.planar.pose.circle(
        center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
    )
    reference = costs.tracking.reference.external(
        circle.query(time_step_size * np.arange(1, (horizon := 30) + 1))
    )
    tip = extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0))
    planner = (
        trajectories_collector := collectors.trajectories.decorating(
            state_collector := collectors.states.decorating(
                mppi.base(
                    model=arm,
                    cost_function=costs.combined(
                        costs.tracking.pose(
                            reference=reference,
                            frame=tip,
                            time_step_size=time_step_size,
                            position_weights={"along": 2000.0, "across": 2000.0},
                            velocity_weights={"x": 20.0, "y": 20.0},
                        ),
                        costs.comfort.control_effort(weights=np.array([0.001, 0.001])),
                    ),
                    sampler=sampler.gaussian(
                        standard_deviation=np.array([1.0, 0.5]),
                        rollout_count=512,
                        to_batch=types.simple.control_input_batch.create,
                        seed=0,
                    ),
                ),
                transformer=types.serial.state_sequence.of_states,
            ),
            model=arm,
        )
    )

    return ArmPlannerConfiguration(
        planner=planner,
        model=arm,
        circle=circle,
        reference=reference,
        tip=tip,
        joints=[extract.serial.frame(arm, link=link) for link in (1, 2)],
        registry=metrics.registry(
            collectors=collectors.registry(state_collector, trajectories_collector)
        ),
        temperature=10.0,
        initial_state=types.serial.state.create(
            # The tip starts on the circle, at (0.55, 0.3)
            positions=np.array([-0.193, 1.616]),
            velocities=np.zeros(2),
        ),
        nominal_input=types.serial.control_input_sequence.create(
            efforts=np.zeros((horizon, 2))
        ),
    )
