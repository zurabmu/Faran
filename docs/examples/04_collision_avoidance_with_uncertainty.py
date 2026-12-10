"""MPCC path following around moving obstacles with uncertain predictions.

An extended Kalman filter estimates the mean and the covariance of each obstacle state.
The collision cost uses a mean-variance risk metric, which accounts for the uncertainty
of the predicted obstacle states.
"""

from dataclasses import dataclass

from numtypes import array
from tqdm.auto import tqdm

from faran import Circles, MpccErrorMetricResult, access, metrics
from faran.numpy import (
    collectors,
    boundary,
    costs,
    distance,
    extract,
    filters,
    model,
    mppi,
    obstacles as create_obstacles,
    predictor,
    risk,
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
TIME_STEP_SIZE = 0.1
WHEELBASE = 2.5
VEHICLE_WIDTH = 1.2
TEMPERATURE = 50.0
ROLLOUT_COUNT = 512
STEP_LIMIT = 350

# ── Reference ─────────────────────────────────────────────────────────────── #

# --8<-- [start:reference]
REFERENCE = path.waypoints(
    points=array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 5.0],
            [30.0, 10.0],
            [40.0, 5.0],
            [50.0, 0.0],
            [60.0, 0.0],
            [70.0, 0.0],
        ],
        shape=(8, 2),
    ),
    path_length=100.0,
)
# --8<-- [end:reference]

GOAL_FRACTION = 0.7
GOAL_PROGRESS = REFERENCE.path_length * GOAL_FRACTION


# ── Result ────────────────────────────────────────────────────────────────── #


@dataclass(frozen=True)
class Result:
    final_state: AugmentedState
    visualization: MpccVisualizationDescription
    tracking_errors: MpccErrorMetricResult
    collision_detected: bool

    @property
    def progress(self) -> float:
        return float(self.final_state.virtual.array[0])

    @property
    def reached_goal(self) -> bool:
        return self.progress >= GOAL_PROGRESS


# ── Setup & run ───────────────────────────────────────────────────────────── #


# --8<-- [start:setup]
def create():
    position_extractor = extract.from_physical(extract.planar.positions())

    obstacle_simulator = create_obstacles.dynamic(
        positions=array(
            [
                [25.0, 22.5],
                [55.0, 0.0],
                [15.0, -5.0],
                [42.0, 2.0],
            ],
            shape=(4, 2),
        ),
        velocities=array(
            [
                [0.0, -1.5],
                [-2.5, 0.0],
                [0.5, 1.5],
                [0.0, 0.0],
            ],
            shape=(4, 2),
        ),
    )

    obstacles_provider = create_obstacles.provider.predicting(
        predictor=predictor.curvilinear(
            horizon=HORIZON,
            model=model.bicycle.obstacle(
                time_step_size=TIME_STEP_SIZE, wheelbase=WHEELBASE
            ),
            estimator=model.bicycle.estimator.ekf(
                time_step_size=TIME_STEP_SIZE,
                wheelbase=WHEELBASE,
                process_noise_covariance=1e-4,
                observation_noise_covariance=1e-8,
            ),
            prediction=model.bicycle.obstacle_prediction(),
        ),
        history=types.obstacle_states_running_history.empty(
            creator=types.planar_obstacle_poses,
            horizon=10,
            obstacle_count=obstacle_simulator.obstacle_count,
        ),
        id_assignment=create_obstacles.id_assignment.hungarian(
            position_extractor=extract.planar.obstacle_positions(),
            cutoff=10.0,
        ),
    )

    circles = Circles(
        origins=array(
            [[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]], shape=(circle_count := 3, 2)
        ),
        radii=array([0.8, 0.8, 0.8], shape=(circle_count,)),
    )

    circles_distance = distance.circles(
        ego=circles,
        obstacle=circles,
        position_extractor=position_extractor,
        heading_extractor=extract.from_physical(extract.planar.headings()),
        obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
        obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
    )

    corridor = boundary.fixed_width(
        reference=REFERENCE,
        position_extractor=position_extractor,
        left=3.0,
        right=3.0,
    )

    risk_metric = risk.mean_variance(gamma=0.5, sample_count=10)

    planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
        model=model.bicycle.dynamical(
            time_step_size=TIME_STEP_SIZE,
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
            costs.safety.collision(
                obstacle_states=(
                    forecasts_collector := collectors.obstacle_forecasts.decorating(
                        obstacles_provider
                    )
                ),
                sampler=create_obstacles.sampler.gaussian(seed=44),
                distance=circles_distance,
                distance_threshold=array([0.5, 0.5, 0.5], shape=(circle_count,)),
                weight=1500.0,
                metric=(risk_collector := collectors.risk.decorating(risk_metric)),
            ),
            costs.safety.boundary(
                distance=corridor,
                distance_threshold=0.25,
                weight=1000.0,
            ),
        ),
        reference=REFERENCE,
        position_extractor=position_extractor,
        config={
            "weights": {"contouring": 50.0, "lag": 100.0, "progress": 1000.0},
            "virtual": {"velocity_limits": (1.0, 15.0)},
        },
        filter_function=filters.savgol(window_length=11, polynomial_order=3),
    )
    # --8<-- [end:setup]

    obstacle_collector = collectors.obstacle_states.decorating(
        obstacles_provider, transformer=types.planar_obstacle_poses.of_states
    )

    planner = (
        trajectories_collector := collectors.trajectories.decorating(
            control_collector := collectors.controls.decorating(
                state_collector := collectors.states.decorating(
                    planner,
                    transformer=types.augmented.state_sequence.of_states(
                        physical=types.bicycle.state_sequence.of_states,
                        virtual=types.simple.state_sequence.of_states,
                    ),
                )
            ),
            model=augmented_model,
        )
    )

    registry = metrics.registry(
        error_metric := metrics.mpcc_error(contouring=contouring_cost, lag=lag_cost),
        collision_metric := metrics.collision(
            distance_threshold=0.0, distance=circles_distance
        ),
        collectors=collectors.registry(
            state_collector,
            control_collector,
            risk_collector,
            trajectories_collector,
            obstacle_collector,
            forecasts_collector,
        ),
    )

    return (
        planner,
        augmented_model,
        registry,
        error_metric,
        collision_metric,
        obstacle_simulator.with_time_step_size(TIME_STEP_SIZE),
        obstacle_collector,
        corridor,
    )


# --8<-- [start:loop]
def run(
    planner,
    augmented_model,
    registry,
    error_metric,
    collision_metric,
    obstacle_simulator,
    obstacle_observer,
    corridor,
) -> Result:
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
        obstacle_observer.observe(obstacle_simulator.step())

        if current_state.virtual.array[0] >= GOAL_PROGRESS:
            bar.write(f"Reached goal at step {step + 1}.")
            break

        bar.set_postfix(progress=f"{current_state.virtual.array[0]:.2f}")
    # --8<-- [end:loop]

    trajectories = registry.data(access.trajectories.require())
    obstacles = registry.data(access.obstacle_states.require())
    forecasts = registry.data(access.obstacle_forecasts.require())
    controls = registry.data(access.controls.require())
    risks = registry.data(access.risks.require())
    errors = registry.get(error_metric)
    state_sequence = registry.data(access.states.require())
    states = [state_sequence.step(index) for index in range(state_sequence.horizon)]

    return Result(
        final_state=current_state,
        visualization=MpccVisualizationDescription(
            reference=REFERENCE,
            time_step_size=TIME_STEP_SIZE,
            path_parameter=extract.mpcc.path_parameters().of_state,
            forecast_positions=extract.planar.obstacle_positions().of_states,
            forecast_position_covariances=(
                extract.planar.obstacle_position_covariances()
            ),
            frames=frames.of(
                MpccVisualizationDescription.Frame(
                    state=state,
                    traveled=states[: step + 1],
                    contouring_error=float(errors.contouring[step]),
                    lag_error=float(errors.lag[step]),
                    optimal=trajectory.optimal,
                    nominal=trajectory.nominal,
                    obstacles=obstacles.at(time_step=step),
                    forecast=forecasts[step],
                    control=controls[step],
                    risk=risks[step],
                )
                for step, (state, trajectory) in enumerate(zip(states, trajectories))
            ),
            wheelbase=WHEELBASE,
            vehicle_width=VEHICLE_WIDTH,
            max_contouring_error=5.0,
            max_lag_error=7.5,
            boundary=corridor,
            plots=lambda plots: [*plots.default, plots.risk],
        ),
        tracking_errors=errors,
        collision_detected=registry.get(collision_metric).collision_detected,
    )


SEED = "doc-dynamic-obstacles-uncertain"
MAX_CONTOURING_ERROR = 5.0
MAX_LAG_ERROR = 12.0


# ── Visualization ──────────────────────────────────────────────────────────────────────────── #


# --8<-- [start:visualize]
async def visualize(result: Result) -> None:
    from faran_visualizer import configure, visualizer

    configure(output_directory=".")
    await visualizer.mpcc()(result.visualization, key="visualization")


# --8<-- [end:visualize]


if __name__ == "__main__":
    import asyncio

    components = create()
    result = run(*components)
    print(f"Path progress: {result.progress:.1f} / {REFERENCE.path_length}")
    print(f"Reached goal: {result.reached_goal}")
    print(f"Collision detected: {result.collision_detected}")
    asyncio.run(visualize(result))
