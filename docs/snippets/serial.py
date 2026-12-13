import asyncio

import numpy as np
from faran import PlanarPoint, PlanarPose
from faran.numpy import model, types
from faran_visualizer import (
    Plot,
    VisualizationDescription,
    frames,
    render,
    visualizer,
)

INITIAL_ANGLES = [0.0, 0.0]  # Joint angles in radians. Try [-1.0, 0.5].
SUBSTEP_COUNT = 4  # Try 1 to see the total energy drift.
STEPS = 250
TIME = types.time(step_size=0.02)


def rod(*, origin: float) -> types.serial.Link:
    # A uniform rod with a length of 1 m and a mass of 1 kg
    return types.serial.link.create(
        joint=types.serial.joint.revolute(origin=PlanarPose.of(x=origin)),
        mass=1.0,
        center_of_mass=PlanarPoint.of(x=0.5),
        inertia=1.0 / 12.0,
    )


serial = model.serial
pendulum = serial.dynamical(
    mount=serial.mount.fixed(),
    links=[rod(origin=0.0), rod(origin=1.0)],
    tip_wrench=serial.tip_wrench.none(),
    gravity=9.81,
    integration_scheme=serial.integration_scheme.semi_implicit_euler(
        time=TIME, substep_count=SUBSTEP_COUNT
    ),
)
states = pendulum.forward(
    types.serial.control_input_sequence.create(efforts=np.zeros((STEPS, 2))),
    types.serial.state.create(
        positions=np.array(INITIAL_ANGLES), velocities=np.zeros(2)
    ),
)
shoulder = pendulum.pose.sequence(states, link=1)
elbow = pendulum.pose.sequence(states, link=2)
tip = pendulum.pose.sequence(states, link=2, point=PlanarPoint.of(x=1.0))
chain = np.stack(
    [np.column_stack([pose.x(), pose.y()]) for pose in (shoulder, elbow, tip)],
    axis=1,
)
energy = pendulum.energy.sequence(states)

asyncio.run(
    visualizer.simulation()(
        VisualizationDescription(
            time=TIME,
            plots=[
                Plot(
                    name="Energy",
                    lines=[
                        kinetic := Plot.Line(label="Kinetic"),
                        potential := Plot.Line(label="Potential"),
                        total := Plot.Line(label="Total"),
                    ],
                    unit="J",
                ),
            ],
            frames=frames.of(
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="tip-path",
                            label="Tip path",
                            strips=[chain[: step + 1, -1]],
                            color="#7f83f040",
                        ),
                        render.lines(
                            name="links",
                            label="Links",
                            strips=[chain[step]],
                            color="#ffa487",
                            width=4.0,
                        ),
                        render.dots(
                            name="joints",
                            label="Joints",
                            positions=chain[step, :2],
                            color="#ffd2c2",
                            size=8.0,
                        ),
                    ],
                    lines={
                        kinetic: energy.kinetic()[step],
                        potential: energy.potential()[step],
                        total: energy.total()[step],
                    },
                )
                for step in range(STEPS)
            ),
        ),
        key="serial",
    )
)
