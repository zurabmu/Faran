"""MPCC path following with a fixed-width corridor boundary.

Extends the basic path following example by adding a boundary cost that
penalises the vehicle when it approaches the corridor edge.
"""

from dataclasses import dataclass

from numtypes import array
from tqdm.auto import tqdm

from faran import MpccErrorMetricResult, access, metrics
from faran.numpy import (
    collectors,
    boundary,
    costs,
    extract,
    filters,
    model,
    mppi,
    sampler,
    path,
    types,
)
from faran_visualizer import MpccVisualizationDescription, frames

# ── Type aliases ──────────────────────────────────────────────────────────── #

type BicycleState = types.bicycle.State
type AugmentedState = types.augmented.State[BicycleState, types.simple.State]

# ── Constants ─────────────────────────────────────────────────────────────── #

HORIZON = 30
DT = 0.1
WHEELBASE = 2.5
VEHICLE_WIDTH = 1.2
TEMPERATURE = 50.0
ROLLOUT_COUNT = 256
STEP_LIMIT = 150

# ── Reference ─────────────────────────────────────────────────────────────── #

REFERENCE = path.waypoints(
    points=array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
            [20.0, 5.0],
            [15.0, 10.0],
            [15.0, 15.0],
            [10.0, 20.0],
        ],
        shape=(7, 2),
    ),
    path_length=50.0,
)

# ── Result ────────────────────────────────────────────────────────────────── #


@dataclass(frozen=True)
class Result:
    """Outcome of a planning simulation with boundaries."""

    final_state: AugmentedState
    visualization: MpccVisualizationDescription
    tracking_errors: MpccErrorMetricResult
    collision_detected: bool

    @property
    def progress(self) -> float:
        return float(self.final_state.virtual.array[0])

    @property
    def reached_goal(self) -> bool:
        return self.progress >= REFERENCE.path_length * 0.9


# ── Setup & run ───────────────────────────────────────────────────────────── #


# --8<-- [start:setup]
def create():
    position_extractor = extract.from_physical(extract.planar.positions())

    corridor = boundary.fixed_width(
        reference=REFERENCE,
        position_extractor=position_extractor,
        left=1.5,
        right=1.5,
    )

    planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
        model=model.bicycle.dynamical(
            time_step_size=DT,
            wheelbase=WHEELBASE,
            speed_limits=(0.0, 15.0),
            steering_limits=(-0.5, 0.5),
            acceleration_limits=(-3.0, 3.0),
        ),
        sampler=sampler.gaussian(
            standard_deviation=array([0.5, 0.2], shape=(2,)),
            rollout_count=ROLLOUT_COUNT,
            to_batch=types.bicycle.control_input_batch.create,
            seed=42,
        ),
        costs=(
            costs.comfort.control_smoothing(
                weights=array([5.0, 20.0, 5.0], shape=(3,)),
            ),
            costs.safety.boundary(
                distance=corridor,
                distance_threshold=1.0,
                weight=1000.0,
            ),
        ),
        reference=REFERENCE,
        position_extractor=position_extractor,
        config={
            "weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0},
            "virtual": {"velocity_limits": (0.0, 15.0)},
        },
        filter_function=filters.savgol(window_length=11, polynomial_order=3),
    )
    # --8<-- [end:setup]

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

    return planner, augmented_model, registry, error_metric, corridor


# --8<-- [start:loop]
def run(planner, augmented_model, registry, error_metric, corridor) -> Result:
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
    # --8<-- [end:loop]

    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)
    state_sequence = registry.data(access.states.require())
    states = [state_sequence.step(it) for it in range(state_sequence.horizon)]
    path_parameters = extract.mpcc.path_parameters().of_sequence(state_sequence)

    return Result(
        final_state=current_state,
        visualization=MpccVisualizationDescription(
            reference=REFERENCE,
            time_step_size=DT,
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
            boundary=corridor,
        ),
        tracking_errors=errors,
        collision_detected=False,
    )


SEED = "doc-path-following-with-boundary"
MAX_CONTOURING_ERROR = 2.5
MAX_LAG_ERROR = 5.0
GOAL_FRACTION = 0.9


# ── Visualization ──────────────────────────────────────────────────────────────────────────── #


# --8<-- [start:visualize]
async def visualize(result: Result) -> None:
    from faran_visualizer import configure, visualizer

    configure(output_directory=".")
    await visualizer.mpcc()(result.visualization, key="visualization")


# --8<-- [end:visualize]


if __name__ == "__main__":
    import asyncio

    planner, augmented_model, registry, error_metric, corridor = create()
    result = run(planner, augmented_model, registry, error_metric, corridor)
    print(f"Path progress: {result.progress:.1f} / {REFERENCE.path_length}")
    print(f"Reached goal: {result.reached_goal}")
    print(f"Collision detected: {result.collision_detected}")
    asyncio.run(visualize(result))
