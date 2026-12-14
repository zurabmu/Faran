import asyncio

import numpy as np
from faran import PlanarPoint, PlanarPose
from faran.numpy import costs, extract, ilqr, model, trajectory, types
from faran_visualizer import (
    Plot,
    VisualizationDescription,
    frames,
    render,
    visualizer,
)

HORIZON = 15  # Time steps of each plan. Try 30.
STEPS = 200
TIME = types.time(step_size=0.02)


def link(*, origin: float, length: float, mass: float) -> types.serial.Link:
    return types.serial.link.create(
        joint=types.serial.joint.revolute(
            origin=PlanarPose.of(x=origin), effort_limits=(-30.0, 30.0)
        ),
        mass=mass,
        center_of_mass=PlanarPoint.of(x=length / 2),
        inertia=mass * length**2 / 12.0,
    )


serial = model.serial
arm = serial.dynamical(
    mount=serial.mount.fixed(),
    links=[
        link(origin=0.0, length=0.5, mass=1.0),
        link(origin=0.5, length=0.4, mass=0.6),
    ],
    tip=serial.tip.free(),
    gravity=9.81,
    integration_scheme=serial.integration_scheme.semi_implicit_euler(
        time=TIME, substep_count=1
    ),
)
tip_point = PlanarPoint.of(x=0.4)
tip = extract.serial.frame(arm, link=2, point=tip_point)
circle_period = 4.0
circle = trajectory.planar.pose.circle(
    center=PlanarPoint.of(x=0.4, y=0.3), radius=0.15, period=circle_period
)
reference = costs.tracking.reference.following(circle, horizon=HORIZON, time=TIME)
planner = ilqr.base(
    model=arm,
    cost_function=costs.combined(
        costs.tracking.planar_pose(
            reference=reference,
            frame=tip,
            time=TIME,
            position_weights={"along": 2000.0, "across": 2000.0},
            velocity_weights={"x": 20.0, "y": 20.0},
        ),
        costs.comfort.control_effort(weights=np.array([0.001, 0.001])),
    ),
    to_states=types.serial.state_batch.wrap,
    to_inputs=types.simple.control_input_batch.create,
)

# The tip starts on the circle, at (0.55, 0.3)
state = types.serial.state.create(
    positions=np.array([-0.193, 1.616]), velocities=np.zeros(2)
)
nominal = types.serial.control_input_sequence.create(efforts=np.zeros((HORIZON, 2)))
chains, plans, nominal_costs, optimal_costs = [], [], [], []
for step in range(STEPS):
    reference.start_at(step=step)
    control = planner.step(nominal_input=nominal, initial_state=state)
    planned = arm.forward(control.optimal, state)
    chains.append(
        np.array(
            [
                [pose.x, pose.y]
                for pose in (
                    arm.pose.state(state, link=1),
                    arm.pose.state(state, link=2),
                    arm.pose.state(state, link=2, point=tip_point),
                )
            ]
        )
    )
    plan = arm.pose.sequence(planned, link=2, point=tip_point)
    plans.append(np.column_stack([plan.x(), plan.y()]))
    nominal_costs.append(float(control.debug.costs[0].sum()))
    optimal_costs.append(float(control.debug.costs[-1].sum()))
    nominal = control.nominal
    state = arm.step(inputs=control.optimal, state=state)

circle_poses = circle.query(np.linspace(0.0, circle_period, 100)).poses()

asyncio.run(
    visualizer.simulation()(
        VisualizationDescription(
            time=TIME,
            background=[
                render.lines(
                    name="reference",
                    label="Reference circle",
                    strips=[np.column_stack([circle_poses.x(), circle_poses.y()])],
                    color="#f1e4ecaa",
                )
            ],
            plots=[
                Plot(
                    name="Cost",
                    lines=[
                        before := Plot.Line(label="Nominal inputs"),
                        after := Plot.Line(label="Optimal inputs"),
                    ],
                ),
            ],
            frames=frames.of(
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="plan",
                            label="Planned tip path",
                            strips=[plans[step]],
                            color="#a3a6ff",
                            width=2.0,
                        ),
                        render.lines(
                            name="links",
                            label="Links",
                            strips=[chains[step]],
                            color="#ffa487",
                            width=4.0,
                        ),
                        render.dots(
                            name="joints",
                            label="Joints",
                            positions=chains[step][:2],
                            color="#ffd2c2",
                            size=8.0,
                        ),
                    ],
                    lines={before: nominal_costs[step], after: optimal_costs[step]},
                )
                for step in range(STEPS)
            ),
        ),
        key="ilqr",
    )
)
