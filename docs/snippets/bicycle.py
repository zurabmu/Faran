import asyncio

import numpy as np
from faran.numpy import model, types
from faran_visualizer import (
    Plot,
    VisualizationDescription,
    frames,
    render,
    visualizer,
)

STEERING_ANGLE = 0.3  # Try -0.3 or 0.0 radians.
REAR_AXLE_DISTANCE = 1.0  # Try 0.0 meters.
STEPS = 80
TIME_STEP_SIZE = 0.1

bicycle = model.bicycle.dynamical(
    time_step_size=TIME_STEP_SIZE,
    wheelbase=2.5,
    rear_axle_distance=REAR_AXLE_DISTANCE,
    steering_limits=(-0.5, 0.5),
)
time = np.arange(STEPS) * TIME_STEP_SIZE
inputs = types.bicycle.control_input_sequence.zeroes(horizon=STEPS).similar(
    array=np.stack(
        [np.where(time < 3.0, 1.0, 0.0), np.full(STEPS, STEERING_ANGLE)], axis=1
    )
)
states = bicycle.forward(
    inputs=inputs,
    state=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=2.0),
)
path = np.column_stack([states.x(), states.y()])

asyncio.run(
    visualizer.simulation()(
        VisualizationDescription(
            time_step_size=TIME_STEP_SIZE,
            plots=[
                Plot(
                    name="Speed", lines=[speed := Plot.Line(label="Speed")], unit="m/s"
                ),
                Plot(
                    name="Heading",
                    lines=[heading := Plot.Line(label="Heading")],
                    unit="rad",
                ),
            ],
            frames=frames.of(
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="path",
                            label="Traveled path",
                            strips=[path[: step + 2]],
                            color="#ffa487",
                        ),
                        render.dots(
                            name="vehicle",
                            label="Vehicle",
                            positions=path[step : step + 1],
                            color="#ffd2c2",
                            size=8.0,
                        ),
                    ],
                    lines={
                        speed: states.speed()[step],
                        heading: states.heading()[step],
                    },
                )
                for step in range(STEPS)
            ),
        ),
        key="bicycle",
    )
)
