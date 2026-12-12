import asyncio

from faran import access, metrics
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
from faran_visualizer import MpccVisualizationDescription, frames, visualizer

HORIZON = 30  # Try 10 or 50 planning steps.
TIME = types.time(step_size=0.1)
WHEELBASE = 2.5

reference = path.waypoints(
    points=[(0.0, 0.0), (10.0, 0.0), (20.0, 10.0), (10.0, 20.0), (0.0, 20.0)],
    path_length=30.0,
)
planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
    time=TIME,
    model=model.bicycle.dynamical(
        time=TIME,
        wheelbase=WHEELBASE,
        speed_limits=(0.0, 15.0),
        steering_limits=(-0.5, 0.5),
        acceleration_limits=(-3.0, 3.0),
    ),
    sampler=sampler.gaussian(
        standard_deviation=[0.5, 0.2],
        rollout_count=128,
        to_batch=types.bicycle.control_input_batch.create,
        seed=42,
    ),
    temperature=temperature.constant(50.0),
    reference=reference,
    position_extractor=extract.from_physical(extract.planar.positions()),
    config={
        "weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0},
        "virtual": {"velocity_limits": (0.0, 15.0)},
    },
    filter_function=filters.savgol(window_length=11, polynomial_order=3),
)
planner = state_collector = collectors.states.planner.decorating(
    planner,
    transformer=types.augmented.state_sequence.of_states(
        physical=types.bicycle.state_sequence.of_states,
        virtual=types.simple.state_sequence.of_states,
    ),
)
planner = trajectories_collector = collectors.trajectories.decorating(
    planner, model=augmented_model
)
registry = metrics.registry(
    error_metric := metrics.mpcc_error(contouring=contouring_cost, lag=lag_cost),
    collectors=collectors.registry(state_collector, trajectories_collector),
)

state = types.augmented.state.of(
    physical=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=0.0),
    virtual=types.simple.state.zeroes(dimension=1),
)
nominal = types.augmented.control_input_sequence.of(
    physical=types.bicycle.control_input_sequence.zeroes(horizon=HORIZON),
    virtual=types.simple.control_input_sequence.zeroes(horizon=HORIZON, dimension=1),
)
for _ in range(100):
    control = planner.step(nominal_input=nominal, initial_state=state)
    nominal = control.nominal
    state = augmented_model.step(inputs=control.optimal, state=state)
    if state.virtual.array[0] >= 0.95 * reference.path_length:
        break

plans = registry.data(access.trajectories.require())
errors = registry.get(error_metric)
state_sequence = registry.data(access.states.require())
visited = [state_sequence.step(index) for index in range(state_sequence.horizon)]
asyncio.run(
    visualizer.mpcc()(
        MpccVisualizationDescription(
            reference=reference,
            time=TIME,
            path_parameter=extract.mpcc.path_parameters().of_state,
            frames=frames.of(
                MpccVisualizationDescription.Frame(
                    state=state,
                    traveled=visited[: step + 1],
                    contouring_error=float(errors.contouring[step]),
                    lag_error=float(errors.lag[step]),
                    optimal=plan.optimal,
                    nominal=plan.nominal,
                )
                for step, (state, plan) in enumerate(zip(visited, plans))
            ),
            wheelbase=WHEELBASE,
            vehicle_width=1.2,
        ),
        key="horizon",
    )
)
