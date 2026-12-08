"""Basic MPCC path following with a kinematic bicycle model.

The planner tracks an S-curve reference path using contouring, lag,
and progress costs with a Savitzky-Golay filter for control smoothing.
"""


# ── Constants ─────────────────────────────────────────────────────────────── #

# --8<-- [start:reference]
from faran.numpy import path

REFERENCE = path.waypoints(
    points=[
        (0.0, 0.0),
        (10.0, 0.0),
        (20.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
        (-10.0, 20.0),
        (-20.0, 30.0),
        (-10.0, 40.0),
        (0.0, 40.0),
    ],
    path_length=50.0,
)
# --8<-- [end:reference]

# --8<-- [start:constants]

HORIZON = 30
TIME_STEP = 0.1
WHEELBASE = 2.5
VEHICLE_WIDTH = 1.2
TEMPERATURE = 50.0
ROLLOUT_COUNT = 256
STEP_LIMIT = 150

# --8<-- [end:constants]

# ── Extractors ────────────────────────────────────────────────────────────── #

from faran.numpy import types


# ── Setup ─────────────────────────────────────────────────────────────────── #


# --8<-- [start:setup]

from faran import metrics
from faran.numpy import collectors, extract, filters, model, mppi, sampler
from tqdm.auto import tqdm


def create():
    planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
        model=model.bicycle.dynamical(
            time_step_size=TIME_STEP,
            wheelbase=WHEELBASE,
            speed_limits=(0.0, 15.0),
            steering_limits=(-0.5, 0.5),
            acceleration_limits=(-3.0, 3.0),
        ),
        sampler=sampler.gaussian(
            standard_deviation=[0.5, 0.2],
            rollout_count=ROLLOUT_COUNT,
            to_batch=types.bicycle.control_input_batch.create,
            seed=42,
        ),
        reference=REFERENCE,
        position_extractor=extract.from_physical(extract.planar.positions()),
        config={
            "weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0},
            "virtual": {"velocity_limits": (0.0, 15.0)},
        },
        filter_function=filters.savgol(window_length=11, polynomial_order=3),
    )

    planner = (
        trajectories_collector := collectors.trajectories.decorating(
            state_collector := collectors.states.decorating(
                planner,
                transformer=types.augmented.state_sequence.of_states(
                    physical=types.bicycle.state_sequence.of_states,
                    virtual=types.simple.state_sequence.of_states,
                ),
            ),
            model=augmented_model,
        )
    )

    registry = metrics.registry(
        error_metric := metrics.mpcc_error(contouring=contouring_cost, lag=lag_cost),
        collectors=collectors.registry(state_collector, trajectories_collector),
    )

    return planner, augmented_model, registry, error_metric


# --8<-- [end:setup]

# ── Result ────────────────────────────────────────────────────────────────── #

# --8<-- [start:result]

from dataclasses import dataclass

from faran import MpccErrorMetricResult, access
from faran_visualizer import MpccVisualizationDescription, frames

type AugmentedState = types.augmented.State[
    types.bicycle.State,
    types.simple.State,
]


@dataclass(frozen=True)
class Result:
    """Outcome of a planning simulation."""

    final_state: AugmentedState
    visualization: MpccVisualizationDescription
    tracking_errors: MpccErrorMetricResult

    # --8<-- [end:result]

    @property
    def progress(self) -> float:
        return float(self.final_state.virtual.array[0])

    @property
    def reached_goal(self) -> bool:
        return self.progress >= REFERENCE.path_length * 0.9

    @property
    def collision_detected(self) -> bool:
        # This example doesn't have any obstacles, so we'll just return False here.
        return False


# --8<-- [start:extract]
def extract_simulation_results(current_state, registry, error_metric):
    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)
    state_sequence = registry.data(access.states.require())
    states = [state_sequence.step(it) for it in range(state_sequence.horizon)]
    path_parameters = extract.mpcc.path_parameters().of_sequence(state_sequence)

    visualization = MpccVisualizationDescription(
        reference=REFERENCE,
        time_step_size=TIME_STEP,
        frames=frames.of(
            MpccVisualizationDescription.Frame(
                state=state,
                path_parameter=path_parameters.step(step),
                traveled=states[: step + 1],
                contouring_error=float(errors.contouring[step]),
                lag_error=float(errors.lag[step]),
                optimal=trajectory.optimal,
                nominal=trajectory.nominal,
            )
            for step, (state, trajectory) in enumerate(zip(states, trajectories))
        ),
        wheelbase=WHEELBASE,
        vehicle_width=VEHICLE_WIDTH,
        max_contouring_error=2.5,
        max_lag_error=5.0,
    )

    return Result(
        final_state=current_state, visualization=visualization, tracking_errors=errors
    )


# --8<-- [end:extract]

# ── Simulation loop ───────────────────────────────────────────────────────── #


# --8<-- [start:loop]
def run(planner, augmented_model, registry, error_metric):
    current_state = types.augmented.state.of(
        physical=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=0.0),
        virtual=types.simple.state.zeroes(dimension=1),
    )
    nominal = types.augmented.control_input_sequence.of(
        physical=types.bicycle.control_input_sequence.zeroes(horizon=HORIZON),
        virtual=types.simple.control_input_sequence.zeroes(
            horizon=HORIZON, dimension=1
        ),
    )

    bar = tqdm(range(STEP_LIMIT), desc="Simulation", unit="step")
    for step in bar:
        control = planner.step(
            temperature=TEMPERATURE,
            nominal_input=nominal,
            initial_state=current_state,
        )
        nominal = control.nominal
        current_state = augmented_model.step(
            inputs=control.optimal, state=current_state
        )

        if current_state.virtual.array[0] >= REFERENCE.path_length * 0.9:
            bar.write(f"Reached goal at step {step + 1}.")
            break

        bar.set_postfix(progress=f"{current_state.virtual.array[0]:.2f}%")

    return extract_simulation_results(current_state, registry, error_metric)


# --8<-- [end:loop]


SEED = "doc-basic-path-following"
MAX_CONTOURING_ERROR = 2.5
MAX_LAG_ERROR = 5.0
GOAL_FRACTION = 0.9


# ── Visualization ──────────────────────────────────────────────────────────────────────────── #


# --8<-- [start:visualize]
from faran_visualizer import configure, visualizer


async def visualize(result: Result) -> None:
    configure(output_directory=".")
    await visualizer.mpcc()(result.visualization, key="visualization")


# --8<-- [end:visualize]


if __name__ == "__main__":
    import asyncio

    planner, augmented_model, registry, error_metric = create()
    result = run(planner, augmented_model, registry, error_metric)
    print(f"Path progress: {result.progress:.1f} / {REFERENCE.path_length}")
    print(f"Reached goal: {result.reached_goal}")
    print(f"Collision detected: {result.collision_detected}")
    asyncio.run(visualize(result))
