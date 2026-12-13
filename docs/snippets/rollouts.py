import asyncio

import numpy as np
from faran.numpy import (
    collectors,
    extract,
    filters,
    model,
    mppi,
    sampler,
    temperature,
    path,
    types,
)
from faran_visualizer import (
    Plot,
    VisualizationDescription,
    frames,
    render,
    visualizer,
)

TEMPERATURE = 50.0  # Try 5.0 or 5000.0.
HORIZON = 30
STEPS = 60
TIME = types.time(step_size=0.1)


bicycle = model.bicycle.dynamical(
    time=TIME,
    wheelbase=2.5,
    speed_limits=(0.0, 15.0),
    steering_limits=(-0.5, 0.5),
    acceleration_limits=(-3.0, 3.0),
)
samples = collectors.samples.decorating(
    sampler.gaussian(
        standard_deviation=[0.5, 0.2],
        rollout_count=256,
        to_batch=types.bicycle.control_input_batch.create,
        seed=42,
    )
)
reference = path.waypoints(
    points=[(0.0, 0.0), (10.0, 0.0), (20.0, 10.0), (10.0, 20.0), (0.0, 20.0)],
    path_length=30.0,
)
planner, augmented_model, _, _ = mppi.mpcc(
    model=bicycle,
    time=TIME,
    sampler=samples,
    temperature=temperature.constant(TEMPERATURE),
    reference=reference,
    position_extractor=extract.from_physical(extract.planar.positions()),
    config={"weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0}},
    filter_function=filters.savgol(window_length=11, polynomial_order=3),
)
planner = (
    rollout_collector := collectors.rollouts.decorating(
        planner,
        model=bicycle,
        samples=samples,
        model_state=lambda state: state.physical,
    )
)

state = types.augmented.state.of(
    physical=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=0.0),
    virtual=types.simple.state.zeroes(dimension=1),
)
nominal = types.augmented.control_input_sequence.of(
    physical=types.bicycle.control_input_sequence.zeroes(horizon=HORIZON),
    virtual=types.simple.control_input_sequence.zeroes(horizon=HORIZON, dimension=1),
)
positions, above_average, plans = [], [], []
for _ in range(STEPS):
    control = planner.step(nominal_input=nominal, initial_state=state)
    weights = np.asarray(control.debug.trajectory_weights.array)
    positions.append(np.array([state.physical.x, state.physical.y]))
    average_weight = 1.0 / len(weights)
    above_average.append(weights > average_weight)
    plan = bicycle.forward(inputs=control.optimal.physical, state=state.physical)
    plans.append(np.column_stack([plan.x(), plan.y()]))
    nominal = control.nominal
    state = augmented_model.step(inputs=control.optimal, state=state)

rollout_positions = [
    rollouts.positions.array for rollouts in rollout_collector.head(steps=STEPS)
]
reference_points = reference.query(
    types.path_parameters(np.linspace(0, reference.path_length, 200)[:, None])
).positions


asyncio.run(
    visualizer.simulation()(
        VisualizationDescription(
            time=TIME,
            background=[
                render.lines(
                    name="reference",
                    label="Reference path",
                    strips=[reference_points[:, :, 0]],
                    color="#f1e4ecaa",
                )
            ],
            plots=[
                Plot(
                    name="Rollouts above average weight",
                    lines=[
                        above_average_count := Plot.Line(
                            label="Rollouts above average weight"
                        )
                    ],
                )
            ],
            frames=frames.of(
                VisualizationDescription.Frame(
                    renderings=[
                        render.lines(
                            name="rollouts/light",
                            label="Rollouts at or below average weight",
                            strips=[
                                rollout_positions[step][:, :, m]
                                for m in np.flatnonzero(~above_average[step])
                            ],
                            color="#7f83f040",
                            width=1.0,
                        ),
                        render.lines(
                            name="rollouts/heavy",
                            label="Rollouts above average weight",
                            strips=[
                                rollout_positions[step][:, :, m]
                                for m in np.flatnonzero(above_average[step])
                            ],
                            color="#ffa487",
                            width=1.0,
                        ),
                        render.lines(
                            name="optimal plan",
                            label="Optimal plan",
                            strips=[plans[step]],
                            color="#a3a6ff",
                            width=3.0,
                        ),
                        render.dots(
                            name="vehicle",
                            label="Vehicle",
                            positions=positions[step][None],
                            color="#ffd2c2",
                            size=8.0,
                        ),
                    ],
                    lines={above_average_count: float(above_average[step].sum())},
                )
                for step in range(STEPS)
            ),
        ),
        key="rollouts",
    )
)
