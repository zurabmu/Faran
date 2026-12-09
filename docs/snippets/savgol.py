import asyncio

import numpy as np
from faran.numpy import filters, model, sampler, types
from faran_visualizer import (
    Plot,
    VisualizationDescription,
    frames,
    render,
    visualizer,
)

WINDOW_LENGTH = 11  # Try 5 or 21 time steps. The window length must be odd.
POLYNOMIAL_ORDER = 3  # Try 1. The order must be less than the window length.
STEPS = 60
TIME_STEP_SIZE = 0.1

noisy = sampler.gaussian(
    standard_deviation=[0.3, 0.1],
    rollout_count=1,
    to_batch=types.bicycle.control_input_batch.create,
    seed=7,
).sample(around=types.bicycle.control_input_sequence.zeroes(horizon=STEPS))
sampled = types.bicycle.control_input_sequence.zeroes(horizon=STEPS).similar(
    array=noisy.array[:, :, 0]
)
smoothed = filters.savgol(
    window_length=WINDOW_LENGTH, polynomial_order=POLYNOMIAL_ORDER
)(optimal_input=sampled)

bicycle = model.bicycle.dynamical(time_step_size=TIME_STEP_SIZE, wheelbase=2.5)
start = types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=5.0)
paths = {
    name: np.column_stack([states.x(), states.y()])
    for name, states in (
        ("sampled", bicycle.forward(inputs=sampled, state=start)),
        ("smoothed", bicycle.forward(inputs=smoothed, state=start)),
    )
}

asyncio.run(
    visualizer.simulation()(
        VisualizationDescription(
            time_step_size=TIME_STEP_SIZE,
            plots=[
                Plot.Chart(
                    name="Steering angle",
                    plots=[
                        Plot(
                            name="sampled",
                            lines=[
                                sampled_angle := Plot.Line(
                                    label="sampled", color="#7f83f0"
                                )
                            ],
                        ),
                        Plot(
                            name="smoothed",
                            lines=[
                                smoothed_angle := Plot.Line(
                                    label="smoothed", color="#ffa487"
                                )
                            ],
                        ),
                    ],
                    unit="rad",
                )
            ],
            frames=frames.of(
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="sampled",
                            label="Sampled path",
                            strips=[paths["sampled"][: step + 2]],
                            color="#7f83f0",
                        ),
                        render.lines(
                            name="smoothed",
                            label="Smoothed path",
                            strips=[paths["smoothed"][: step + 2]],
                            color="#ffa487",
                        ),
                    ],
                    lines={
                        sampled_angle: sampled.steering_angles()[step],
                        smoothed_angle: smoothed.steering_angles()[step],
                    },
                )
                for step in range(STEPS)
            ),
        ),
        key="savgol",
    )
)
