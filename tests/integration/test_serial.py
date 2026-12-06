from typing import Sequence

from faran import (
    PlanarPoint,
    PlanarPose,
    costs,
    extract,
    model as create_model,
    mppi as create_mppi,
    sampler,
    trajectory,
    types,
)

import numpy as np
from pytest import mark

from tests.dsl import backends


@mark.integration
class test_that_planner_makes_tip_of_arm_follow_circle:
    @staticmethod
    def cases(
        create_mppi, create_model, costs, extract, trajectory, sampler, types
    ) -> Sequence[tuple]:
        serial = create_model.serial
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
        reference = costs.tracking.reference.external(
            (
                circle := trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=4.0
                )
            ).query(time_step_size * np.arange(1, (horizon := 30) + 1))
        )
        tip = extract.serial.frame(arm, link=2, point=PlanarPoint.of(x=0.4, y=0.0))

        return [
            (
                planner := create_mppi.base(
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
                arm,
                tip,
                circle,
                reference,
                time_step_size,
                initial_state := types.serial.state.create(
                    # The tip starts on the circle, at (0.55, 0.3)
                    positions=np.array([-0.193, 1.616]),
                    velocities=np.zeros(2),
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 2))
                ),
                state_sequence := types.serial.state_sequence.of_states,
            ),
        ]

    @backends.parametrize(
        [
            "planner",
            "arm",
            "tip",
            "circle",
            "reference",
            "time_step_size",
            "initial_state",
            "nominal_input",
            "state_sequence",
        ],
        numpy=cases(
            create_mppi=create_mppi.numpy,
            create_model=create_model.numpy,
            costs=costs.numpy,
            extract=extract.numpy,
            trajectory=trajectory.numpy,
            sampler=sampler.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            create_mppi=create_mppi.jax,
            create_model=create_model.jax,
            costs=costs.jax,
            extract=extract.jax,
            trajectory=trajectory.jax,
            sampler=sampler.jax,
            types=types.jax,
        ),
    )
    def test(
        self,
        planner,
        arm,
        tip,
        circle,
        reference,
        time_step_size: float,
        initial_state,
        nominal_input,
        state_sequence,
    ) -> None:
        state, states = initial_state, []
        horizon_times = time_step_size * np.arange(1, nominal_input.horizon + 1)

        for step in range(400):
            reference.replace(circle.query(step * time_step_size + horizon_times))
            control = planner.step(
                temperature=10.0, nominal_input=nominal_input, initial_state=state
            )
            nominal_input = control.nominal
            state = arm.step(control.optimal, state)
            states.append(state)

        tip_poses = tip.poses(state_sequence(states).batched())
        targets = circle.query(time_step_size * np.arange(1, 401)).poses()
        errors = np.hypot(
            tip_poses.x()[:, 0] - targets.x(), tip_poses.y()[:, 0] - targets.y()
        )

        # The second revolution, in m, on a circle with a radius of 0.15 m
        assert errors[200:].mean() < 0.04
