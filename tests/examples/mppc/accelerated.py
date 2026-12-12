from typing import Final, Callable
from dataclasses import dataclass, field

from faran import (
    Mppi,
    AugmentedModel,
    DynamicalModel,
    AugmentedSampler,
    Path,
    ExplicitBoundary,
    Circles,
    ConvexPolygon,
    ObstacleStateObserver,
    ObstacleSimulator,
    MetricRegistry,
    MpccErrorMetric,
    CollisionMetric,
    metrics,
)
from faran.jax import (
    collectors,
    mppi,
    filters,
    model,
    sampler,
    costs,
    distance,
    boundary,
    path,
    types,
    extract,
    predictor,
    obstacles as create_obstacles,
    risk,
    noise,
    temperature as create_temperature,
)
from faran.states import JaxMpccState

from numtypes import array, Array
from jaxtyping import Array as JaxArray, Float

import numpy as np


type PhysicalBicycleState = types.bicycle.State
type PhysicalBicycleStateBatch = types.bicycle.StateBatch
type PhysicalBicycleInputSequence = types.bicycle.ControlInputSequence
type PhysicalBicycleInputBatch = types.bicycle.ControlInputBatch
type PhysicalUnicycleState = types.unicycle.State
type PhysicalUnicycleStateBatch = types.unicycle.StateBatch
type PhysicalUnicycleInputSequence = types.unicycle.ControlInputSequence
type PhysicalUnicycleInputBatch = types.unicycle.ControlInputBatch

type VirtualState = types.simple.State
type VirtualStateBatch = types.simple.StateBatch
type VirtualInputSequence = types.simple.ControlInputSequence
type VirtualInputBatch = types.simple.ControlInputBatch

type MpccBicycleState = types.augmented.State[PhysicalBicycleState, VirtualState]
type MpccBicycleStateBatch = types.augmented.StateBatch[
    PhysicalBicycleStateBatch, VirtualStateBatch
]
type MpccBicycleInputSequence = types.augmented.ControlInputSequence[
    PhysicalBicycleInputSequence, VirtualInputSequence
]
type MpccBicycleInputBatch = types.augmented.ControlInputBatch[
    PhysicalBicycleInputBatch, VirtualInputBatch
]
type BicycleRiskMetric = types.RiskMetric[
    MpccBicycleStateBatch, ObstacleStatesForTimeStep, SampledObstacleStates
]
type BicyclePlanner = Mppi[MpccBicycleState, MpccBicycleInputSequence]

type MpccUnicycleState = types.augmented.State[PhysicalUnicycleState, VirtualState]
type MpccUnicycleStateBatch = types.augmented.StateBatch[
    PhysicalUnicycleStateBatch, VirtualStateBatch
]
type MpccUnicycleInputSequence = types.augmented.ControlInputSequence[
    PhysicalUnicycleInputSequence, VirtualInputSequence
]
type MpccUnicycleInputBatch = types.augmented.ControlInputBatch[
    PhysicalUnicycleInputBatch, VirtualInputBatch
]
type UnicyclePlanner = Mppi[MpccUnicycleState, MpccUnicycleInputSequence]
type UnicycleRiskMetric = types.RiskMetric[
    MpccUnicycleStateBatch, ObstacleStatesForTimeStep, SampledObstacleStates
]
type ObstacleStates = types.PlanarObstaclePoses
type ObstacleStatesForTimeStep = types.PlanarObstaclePosesForTimeStep
type SampledObstacleStates = types.SampledPlanarObstaclePoses
type ObstaclePositions = types.PlanarObstaclePositions
type ObstaclePositionsForTimeStep = types.PlanarObstaclePositionsForTimeStep
type ObstacleSimulatorProvider = Callable[[], ObstacleSimulator]


def path_parameter(states: VirtualStateBatch) -> types.PathParameters:
    return types.path_parameters(states.array[:, 0, :])


def path_velocity(inputs: VirtualInputBatch) -> Float[JaxArray, "T M"]:
    return inputs.array[:, 0, :]


class IntegratorPredictionCreator:
    def __call__(
        self, *, states: types.integrator.ObstacleStateSequences
    ) -> ObstacleStates:
        return types.planar_obstacle_poses.create(
            x=states.array[:, 0, :],
            y=states.array[:, 1, :],
            heading=states.array[:, 2, :],
            covariance=states.covariance_array[:, :3, :3],
        )

    def empty(self, *, horizon: int) -> ObstacleStates:
        return types.planar_obstacle_poses.empty(horizon=horizon)


@dataclass(kw_only=True, frozen=True)
class JaxMpccBicyclePlannerConfiguration:
    horizon: int
    time: types.Time

    reference: Path
    planner: BicyclePlanner
    model: DynamicalModel
    wheelbase: float
    vehicle_width: float
    registry: MetricRegistry
    metrics: tuple[MpccErrorMetric, CollisionMetric | None]

    obstacle_simulator: ObstacleSimulator | None = None
    obstacle_state_observer: ObstacleStateObserver | None = None
    boundary: ExplicitBoundary | None = None

    @property
    def initial_state(self) -> MpccBicycleState:
        return types.augmented.state.of(
            physical=types.bicycle.state.create(x=0.0, y=0.0, heading=0.0, speed=0.0),
            virtual=types.simple.state.zeroes(dimension=1),
        )

    @property
    def nominal_input(self) -> MpccBicycleInputSequence:
        return types.augmented.control_input_sequence.of(
            physical=types.bicycle.control_input_sequence.zeroes(horizon=self.horizon),
            virtual=types.simple.control_input_sequence.zeroes(
                horizon=self.horizon, dimension=1
            ),
        )

    @property
    def path_parameter_extractor(self) -> Callable[[JaxMpccState], float]:
        return extract.mpcc.path_parameters().of_state

    @property
    def forecast_position_extractor(
        self,
    ) -> Callable[[ObstacleStates], types.PlanarObstaclePositions]:
        return extract.planar.obstacle_positions().of_states

    @property
    def forecast_position_covariance_extractor(
        self,
    ) -> Callable[[ObstacleStates], Float[JaxArray, "T 2 2 K"] | None]:
        return extract.planar.obstacle_position_covariances()


@dataclass(kw_only=True, frozen=True)
class JaxMpccUnicyclePlannerConfiguration:
    horizon: int
    time: types.Time

    reference: Path
    planner: UnicyclePlanner
    model: DynamicalModel
    vehicle_radius: float
    obstacle_radius: float
    registry: MetricRegistry
    metrics: tuple[MpccErrorMetric, CollisionMetric | None]

    obstacle_simulator: ObstacleSimulator | None = None
    obstacle_state_observer: ObstacleStateObserver | None = None
    boundary: ExplicitBoundary | None = None

    @property
    def initial_state(self) -> MpccUnicycleState:
        return types.augmented.state.of(
            physical=types.unicycle.state.create(x=0.0, y=0.0, heading=0.0),
            virtual=types.simple.state.zeroes(dimension=1),
        )

    @property
    def nominal_input(self) -> MpccUnicycleInputSequence:
        return types.augmented.control_input_sequence.of(
            physical=types.unicycle.control_input_sequence.zeroes(horizon=self.horizon),
            virtual=types.simple.control_input_sequence.zeroes(
                horizon=self.horizon, dimension=1
            ),
        )

    @property
    def path_parameter_extractor(self) -> Callable[[JaxMpccState], float]:
        return extract.mpcc.path_parameters().of_state

    @property
    def forecast_position_extractor(
        self,
    ) -> Callable[[ObstacleStates], types.PlanarObstaclePositions]:
        return extract.planar.obstacle_positions().of_states

    @property
    def forecast_position_covariance_extractor(
        self,
    ) -> Callable[[ObstacleStates], Float[JaxArray, "T 2 2 K"] | None]:
        return extract.planar.obstacle_position_covariances()


@dataclass(frozen=True)
class JaxMpccPlannerWeights:
    contouring: float = 50.0
    lag: float = 100.0
    progress: float = 1000.0
    control_smoothing: Float[Array, " 3"] = field(
        default_factory=lambda: array([5.0, 20.0, 5.0], shape=(3,))
    )
    control_effort: Float[Array, " 3"] = field(
        default_factory=lambda: array([0.1, 0.5, 0.1], shape=(3,))
    )
    collision: float = 1500.0
    boundary: float = 1000.0

    @staticmethod
    def modified(*, contouring: float) -> "JaxMpccPlannerWeights":
        return JaxMpccPlannerWeights(contouring=contouring)


@dataclass(frozen=True)
class JaxSamplingOptions:
    physical_standard_deviation: Float[Array, " 2"] = field(
        default_factory=lambda: array([0.5, 0.2], shape=(2,))
    )
    virtual_standard_deviation: float = 2.0
    rollout_count: int = 512
    physical_seed: int = 42
    virtual_seed: int = 43
    obstacle_seed: int = 44

    @staticmethod
    def modified(*, steering_standard_deviation: float) -> "JaxSamplingOptions":
        return JaxSamplingOptions(
            physical_standard_deviation=array(
                [0.5, steering_standard_deviation], shape=(2,)
            )
        )


class reference:
    small_circle: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [3.0, 1.0],
                [4.0, 2.0],
                [5.0, 5.0],
                [4.0, 8.0],
                [3.0, 9.0],
                [0.0, 10.0],
                [-3.0, 9.0],
                [-4.0, 8.0],
                [-5.0, 5.0],
                [-4.0, 2.0],
                [-3.0, 1.0],
                [0.0, 0.0],
            ],
            shape=(13, 2),
        ),
        path_length=30.0,
    )

    short_loop: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 5.0],
                [25.0, 15.0],
                [20.0, 25.0],
                [10.0, 25.0],
                [5.0, 15.0],
                [10.0, 5.0],
            ],
            shape=(8, 2),
        ),
        path_length=70.0,
    )

    loop: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 5.0],
                [25.0, 15.0],
                [20.0, 25.0],
                [10.0, 25.0],
                [5.0, 15.0],
                [10.0, 5.0],
                [20.0, 0.0],
                [30.0, 0.0],
                [40.0, 5.0],
                [50.0, 5.0],
                [60.0, 0.0],
                [70.0, 0.0],
            ],
            shape=(14, 2),
        ),
        path_length=120.0,
    )

    slalom: Final = path.waypoints(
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

    short: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 5.0],
                [30.0, 5.0],
            ],
            shape=(4, 2),
        ),
        path_length=35.0,
    )

    cyclic: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 0.0],
                [28.0, 8.0],
                [28.0, 20.0],
                [20.0, 28.0],
                [10.0, 28.0],
                [0.0, 28.0],
                [-8.0, 20.0],
                [-8.0, 8.0],
                [0.0, 0.0],
            ],
            shape=(11, 2),
        ),
        path_length=100.0,
    )

    highway: Final = path.waypoints(
        points=array(
            [
                [0.0, 0.0],
                [20.0, 1.0],
                [40.0, 3.0],
                [60.0, 4.0],
                [80.0, 4.0],
                [100.0, 3.0],
                [120.0, 1.0],
                [140.0, 0.0],
                [160.0, -1.0],
                [180.0, -1.5],
                [200.0, -1.0],
            ],
            shape=(11, 2),
        ),
        path_length=200.0,
    )


class obstacles:
    @staticmethod
    def none() -> ObstacleSimulator:
        return create_obstacles.empty()

    class static:
        @staticmethod
        def loop() -> ObstacleSimulator:
            return create_obstacles.static(
                positions=array(
                    [
                        [15.0, 2.5],
                        [17.0, 20.0],
                        [8.0, 12.0],
                        [12.0, 4.0],
                        [32.0, 1.5],
                        [42.0, 7.0],
                        [57.0, 3.0],
                    ],
                    shape=(7, 2),
                ),
                headings=array(
                    [
                        np.pi / 6,
                        -np.pi / 4,
                        np.pi / 3,
                        0.0,
                        np.pi / 8,
                        -np.pi / 6,
                        np.pi / 2,
                    ],
                    shape=(7,),
                ),
            )

        @staticmethod
        def cyclic() -> ObstacleSimulator:
            return create_obstacles.static(
                positions=array(
                    [
                        [15.0, 0.5],
                        [28.0, 14.0],
                        [10.0, 27.5],
                        [-7.5, 14.0],
                    ],
                    shape=(4, 2),
                ),
                headings=array(
                    [
                        0.0,
                        np.pi / 2,
                        0.0,
                        np.pi / 2,
                    ],
                    shape=(4,),
                ),
            )

    class dynamic:
        @staticmethod
        def slalom() -> ObstacleSimulator:
            return create_obstacles.dynamic(
                positions=array(
                    [
                        [25.0, 22.5],
                        [55.0, 0.0],
                        [15.0, -5.0],
                        [42.0, 4.0],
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

        @staticmethod
        def short() -> ObstacleSimulator:
            return create_obstacles.dynamic(
                positions=array(
                    [[15.0, 10.0]],
                    shape=(1, 2),
                ),
                velocities=array(
                    [[0.0, -1.5]],
                    shape=(1, 2),
                ),
            )

        @staticmethod
        def highway() -> ObstacleSimulator:
            return create_obstacles.dynamic(
                positions=array(
                    [
                        [30.0, 5.0],
                        [95.0, 4.0],
                        [10.0, 7.0],
                    ],
                    shape=(3, 2),
                ),
                velocities=array(
                    [
                        [2.0, 0.1],
                        [-3.0, -0.1],
                        [3.0, 0.1],
                    ],
                    shape=(3, 2),
                ),
            )

    class pedestrian:
        @staticmethod
        def crossing() -> ObstacleSimulator:
            return create_obstacles.dynamic(
                positions=array(
                    [
                        [8.0, 5.0],
                        [18.0, -3.0],
                    ],
                    shape=(2, 2),
                ),
                velocities=array(
                    [
                        [0.0, -1.2],
                        [0.0, 1.0],
                    ],
                    shape=(2, 2),
                ),
            )


class configure:
    @staticmethod
    def planner_from_base(
        *,
        horizon: int = 30,
        temperature: float = 50.0,
        reference: Path = reference.small_circle,
        weights: JaxMpccPlannerWeights = JaxMpccPlannerWeights(),
        sampling: JaxSamplingOptions = JaxSamplingOptions(),
    ) -> JaxMpccBicyclePlannerConfiguration:
        time = types.time(step_size=0.1)
        # NOTE: Type Checkers like Pyright won't be able to infer complex types, so you may
        # need to help them with an explicit annotation.
        planner: BicyclePlanner = mppi.base(
            model=(
                augmented_model := AugmentedModel.of(
                    physical=model.bicycle.dynamical(
                        time=time,
                        wheelbase=(L := 2.5),
                        speed_limits=(0.0, 15.0),
                        steering_limits=(-0.5, 0.5),
                        acceleration_limits=(-3.0, 3.0),
                    ),
                    virtual=model.integrator.dynamical(
                        time=time,
                        state_limits=(0, reference.path_length),
                        velocity_limits=(1.0, 15.0),
                    ),
                    state=types.augmented.state,
                    sequence=types.augmented.state_sequence,
                    batch=types.augmented.state_batch,
                )
            ),
            cost_function=costs.combined(
                contouring_cost := costs.tracking.contouring(
                    reference=reference,
                    path_parameter_extractor=(
                        path_extractor := extract.from_virtual(path_parameter)
                    ),
                    position_extractor=(
                        position_extractor := extract.from_physical(
                            extract.planar.positions()
                        )
                    ),
                    weight=weights.contouring,
                ),
                lag_cost := costs.tracking.lag(
                    reference=reference,
                    path_parameter_extractor=path_extractor,
                    position_extractor=position_extractor,
                    weight=weights.lag,
                ),
                costs.tracking.progress(
                    path_velocity_extractor=extract.from_virtual(path_velocity),
                    time=time,
                    weight=weights.progress,
                ),
                costs.comfort.control_smoothing(weights=weights.control_smoothing),
            ),
            sampler=AugmentedSampler.of(
                physical=sampler.gaussian(
                    standard_deviation=sampling.physical_standard_deviation,
                    rollout_count=sampling.rollout_count,
                    to_batch=types.bicycle.control_input_batch.create,
                    seed=sampling.physical_seed,
                ),
                virtual=sampler.gaussian(
                    standard_deviation=array(
                        [sampling.virtual_standard_deviation], shape=(1,)
                    ),
                    rollout_count=sampling.rollout_count,
                    to_batch=types.simple.control_input_batch.create,
                    seed=sampling.virtual_seed,
                ),
                batch=types.augmented.control_input_batch,
            ),
            temperature=create_temperature.constant(temperature),
            filter_function=filters.savgol(window_length=11, polynomial_order=3),
        )

        planner = (
            trajectories_collector := collectors.trajectories.decorating(
                control_collector := collectors.controls.decorating(
                    state_collector := collectors.states.planner.decorating(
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

        return JaxMpccBicyclePlannerConfiguration(
            horizon=horizon,
            time=time,
            reference=reference,
            planner=planner,
            model=augmented_model,
            wheelbase=L,
            vehicle_width=1.2,
            registry=metrics.registry(
                mpcc_error_metrics := metrics.mpcc_error(
                    contouring=contouring_cost, lag=lag_cost
                ),
                collectors=collectors.registry(
                    state_collector, control_collector, trajectories_collector
                ),
            ),
            metrics=(mpcc_error_metrics, None),
        )

    @staticmethod
    def planner_from_augmented(
        *,
        horizon: int = 30,
        temperature: float = 50.0,
        reference: Path = reference.small_circle,
        obstacles: ObstacleSimulatorProvider = obstacles.none,
        weights: JaxMpccPlannerWeights = JaxMpccPlannerWeights(),
        sampling: JaxSamplingOptions = JaxSamplingOptions(),
    ) -> JaxMpccBicyclePlannerConfiguration:
        time = types.time(step_size=0.1)
        obstacle_simulator = obstacles()

        planner, augmented_model = mppi.augmented(
            models=(
                model.bicycle.dynamical(
                    time=time,
                    wheelbase=(L := 2.5),
                    speed_limits=(0.0, 15.0),
                    steering_limits=(-0.5, 0.5),
                    acceleration_limits=(-3.0, 3.0),
                ),
                model.integrator.dynamical(
                    time=time,
                    state_limits=(0, reference.path_length),
                    velocity_limits=(1.0, 15.0),
                ),
            ),
            samplers=(
                sampler.gaussian(
                    standard_deviation=sampling.physical_standard_deviation,
                    rollout_count=sampling.rollout_count,
                    to_batch=types.bicycle.control_input_batch.create,
                    seed=sampling.physical_seed,
                ),
                sampler.gaussian(
                    standard_deviation=array(
                        [sampling.virtual_standard_deviation], shape=(1,)
                    ),
                    rollout_count=sampling.rollout_count,
                    to_batch=types.simple.control_input_batch.create,
                    seed=sampling.virtual_seed,
                ),
            ),
            cost=costs.combined(
                contouring_cost := costs.tracking.contouring(
                    reference=reference,
                    path_parameter_extractor=(
                        path_extractor := extract.from_virtual(path_parameter)
                    ),
                    position_extractor=(
                        position_extractor := extract.from_physical(
                            extract.planar.positions()
                        )
                    ),
                    weight=weights.contouring,
                ),
                lag_cost := costs.tracking.lag(
                    reference=reference,
                    path_parameter_extractor=path_extractor,
                    position_extractor=position_extractor,
                    weight=weights.lag,
                ),
                costs.tracking.progress(
                    path_velocity_extractor=extract.from_virtual(path_velocity),
                    time=time,
                    weight=weights.progress,
                ),
                costs.comfort.control_smoothing(weights=weights.control_smoothing),
                costs.safety.collision(
                    obstacle_states=(
                        forecasts_collector := collectors.obstacle_forecasts.decorating(
                            obstacles_provider := create_obstacles.provider.predicting(
                                predictor=predictor.curvilinear(
                                    horizon=horizon,
                                    model=model.bicycle.obstacle(
                                        time=time, wheelbase=L
                                    ),
                                    estimator=(
                                        model.bicycle.estimator.finite_difference(
                                            time=time, wheelbase=L
                                        )
                                    ),
                                    prediction=model.bicycle.obstacle_prediction(),
                                ),
                                history=types.obstacle_states_running_history.empty(
                                    creator=types.planar_obstacle_poses,
                                    horizon=2,
                                    obstacle_count=obstacle_simulator.obstacle_count,
                                ),
                                id_assignment=create_obstacles.id_assignment.hungarian(
                                    position_extractor=extract.planar.obstacle_positions(),
                                    cutoff=10.0,
                                ),
                            )
                        )
                    ),
                    sampler=create_obstacles.sampler.gaussian(
                        seed=sampling.obstacle_seed
                    ),
                    distance=(
                        circles_distance := distance.circles(
                            ego=Circles(
                                origins=array(
                                    [[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]],
                                    shape=(V := 3, 2),
                                ),
                                radii=array([0.8, 0.8, 0.8], shape=(V,)),
                            ),
                            obstacle=Circles(
                                origins=array(
                                    [[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]],
                                    shape=(C := 3, 2),
                                ),
                                radii=array([0.8, 0.8, 0.8], shape=(C,)),
                            ),
                            position_extractor=position_extractor,
                            heading_extractor=extract.from_physical(
                                extract.planar.headings()
                            ),
                            obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
                            obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
                        )
                    ),
                    distance_threshold=array([0.5, 0.5, 0.5], shape=(V,)),
                    weight=weights.collision,
                    metric=(risk_collector := None),
                ),
            ),
            state=types.augmented.state,
            state_sequence=types.augmented.state_sequence,
            state_batch=types.augmented.state_batch,
            input_batch=types.augmented.control_input_batch,
            temperature=create_temperature.constant(temperature),
            filter_function=filters.savgol(window_length=11, polynomial_order=3),
        )

        planner = (
            trajectories_collector := collectors.trajectories.decorating(
                control_collector := collectors.controls.decorating(
                    state_collector := collectors.states.planner.decorating(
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

        obstacle_collector = collectors.obstacle_states.decorating(
            obstacles_provider, transformer=types.planar_obstacle_poses.of_states
        )

        return JaxMpccBicyclePlannerConfiguration(
            horizon=horizon,
            time=time,
            reference=reference,
            planner=planner,
            model=augmented_model,
            wheelbase=L,
            vehicle_width=1.2,
            registry=metrics.registry(
                mpcc_error_metrics := metrics.mpcc_error(
                    contouring=contouring_cost, lag=lag_cost
                ),
                collision_metrics := metrics.collision(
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
            ),
            metrics=(mpcc_error_metrics, collision_metrics),
            obstacle_simulator=obstacle_simulator.with_time(time),
            obstacle_state_observer=obstacle_collector,
        )

    @staticmethod
    def planner_from_mpcc(
        *,
        horizon: int = 30,
        temperature: float = 50.0,
        reference: Path = reference.small_circle,
        obstacles: ObstacleSimulatorProvider = obstacles.none,
        weights: JaxMpccPlannerWeights = JaxMpccPlannerWeights(),
        sampling: JaxSamplingOptions = JaxSamplingOptions(),
        risk_metric: BicycleRiskMetric = risk.mean_variance(gamma=0.1, sample_count=10),
        use_risk_metric: bool = False,
        use_boundary: bool = False,
        use_halton: bool = False,
        use_kalman_filters: bool = False,
        use_observation_noise: bool = False,
        cyclic_reference: bool = False,
    ) -> JaxMpccBicyclePlannerConfiguration:
        time = types.time(step_size=0.1)
        obstacle_simulator = obstacles()
        position_extractor = extract.from_physical(extract.planar.positions())
        fixed_boundary = boundary.fixed_width(
            reference=reference,
            position_extractor=position_extractor,
            left=2.5,
            right=2.5,
        )

        planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
            time=time,
            model=model.bicycle.dynamical(
                time=time,
                wheelbase=(L := 2.5),
                speed_limits=(0.0, 15.0),
                steering_limits=(-0.5, 0.5),
                acceleration_limits=(-3.0, 3.0),
            ),
            sampler=sampler.halton(
                standard_deviation=sampling.physical_standard_deviation,
                rollout_count=sampling.rollout_count,
                knot_count=horizon // 5,
                to_batch=types.bicycle.control_input_batch.create,
                seed=sampling.physical_seed,
            )
            if use_halton
            else sampler.gaussian(
                standard_deviation=sampling.physical_standard_deviation,
                rollout_count=sampling.rollout_count,
                to_batch=types.bicycle.control_input_batch.create,
                seed=sampling.physical_seed,
            ),
            costs=(
                costs.comfort.control_smoothing(weights=weights.control_smoothing),
                costs.comfort.control_effort(weights=weights.control_effort),
                costs.safety.collision(
                    obstacle_states=(
                        forecasts_collector := collectors.obstacle_forecasts.decorating(
                            obstacles_provider := create_obstacles.provider.predicting(
                                predictor=predictor.curvilinear(
                                    horizon=horizon,
                                    model=model.bicycle.obstacle(
                                        time=time, wheelbase=L
                                    ),
                                    estimator=(
                                        model.bicycle.estimator.ukf(
                                            time=time,
                                            wheelbase=L,
                                            process_noise_covariance=array(
                                                [1e-8, 1e-8, 1e-8, 1e-8, 1e-2, 1e-2],
                                                shape=(6,),
                                            ),
                                            observation_noise_covariance=array(
                                                [0.1, 0.1, 0.05], shape=(3,)
                                            ),
                                            noise_model=noise.clamped(
                                                noise.adaptive(window_size=10),
                                                floor=noise.covariance_bounds(
                                                    process=1e-8, observation=1e-2
                                                ),
                                            ),
                                        )
                                        if use_kalman_filters
                                        else model.bicycle.estimator.finite_difference(
                                            time=time, wheelbase=L
                                        )
                                    ),
                                    prediction=model.bicycle.obstacle_prediction(),
                                ),
                                history=types.obstacle_states_running_history.empty(
                                    creator=types.planar_obstacle_poses,
                                    horizon=32,
                                    obstacle_count=obstacle_simulator.obstacle_count,
                                ),
                                id_assignment=create_obstacles.id_assignment.hungarian(
                                    position_extractor=extract.planar.obstacle_positions(),
                                    cutoff=10.0,
                                ),
                            )
                        )
                    ),
                    sampler=create_obstacles.sampler.gaussian(
                        seed=sampling.obstacle_seed
                    ),
                    distance=(
                        circles_distance := distance.circles(
                            ego=Circles(
                                origins=array(
                                    [[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]],
                                    shape=(V := 3, 2),
                                ),
                                radii=array([0.8, 0.8, 0.8], shape=(V,)),
                            ),
                            obstacle=Circles(
                                origins=array(
                                    [[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]],
                                    shape=(C := 3, 2),
                                ),
                                radii=array([0.8, 0.8, 0.8], shape=(C,)),
                            ),
                            position_extractor=position_extractor,
                            heading_extractor=extract.from_physical(
                                extract.planar.headings()
                            ),
                            obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
                            obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
                        )
                    ),
                    distance_threshold=array([0.5, 0.5, 0.5], shape=(V,)),
                    weight=weights.collision,
                    metric=(
                        risk_collector := (
                            collectors.risk.decorating(risk_metric)
                            if use_risk_metric
                            else None
                        )
                    ),
                ),
            )
            + (
                (
                    costs.safety.boundary(
                        distance=fixed_boundary,
                        distance_threshold=0.25,
                        weight=weights.boundary,
                    ),
                )
                if use_boundary
                else ()
            ),
            reference=reference,
            position_extractor=position_extractor,
            config={
                "weights": {
                    "contouring": weights.contouring,
                    "lag": weights.lag,
                    "progress": weights.progress,
                },
                "virtual": {
                    "velocity_limits": (1.0, 15.0),
                    "sampling_standard_deviation": sampling.virtual_standard_deviation,
                    "sampling_seed": sampling.virtual_seed,
                    "periodic": cyclic_reference,
                },
            },
            temperature=create_temperature.constant(temperature),
            filter_function=filters.savgol(window_length=15, polynomial_order=3),
        )

        planner = (
            trajectories_collector := collectors.trajectories.decorating(
                control_collector := collectors.controls.decorating(
                    state_collector := collectors.states.planner.decorating(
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

        observation_collector = collectors.obstacle_observations.decorating(
            obstacles_provider,
            transformer=types.planar_obstacle_poses.of_states,
        )
        obstacle_collector = collectors.obstacle_states.decorating(
            create_obstacles.observer.noisy(
                observation_collector,
                to_states=types.planar_obstacle_poses_for_time_step.wrap,
                sigma=array([0.1, 0.1, 0.05], shape=(3,)),
                seed=sampling.obstacle_seed,
            )
            if use_observation_noise
            else observation_collector,
            transformer=types.planar_obstacle_poses.of_states,
        )

        return JaxMpccBicyclePlannerConfiguration(
            horizon=horizon,
            time=time,
            reference=reference,
            planner=planner,
            model=augmented_model,
            wheelbase=L,
            vehicle_width=(W := 1.2),
            registry=metrics.registry(
                mpcc_error_metrics := metrics.mpcc_error(
                    contouring=contouring_cost, lag=lag_cost
                ),
                collision_metrics := metrics.collision(
                    distance_threshold=0.0,
                    distance=distance.sat(
                        ego=ConvexPolygon.rectangle(length=L, width=W),
                        obstacle=ConvexPolygon.rectangle(length=L, width=W),
                        position_extractor=position_extractor,
                        heading_extractor=extract.from_physical(
                            extract.planar.headings()
                        ),
                        obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
                        obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
                    ),
                ),
                collectors=collectors.registry(
                    state_collector,
                    control_collector,
                    risk_collector,
                    trajectories_collector,
                    obstacle_collector,
                    observation_collector,
                    forecasts_collector,
                ),
            ),
            metrics=(mpcc_error_metrics, collision_metrics),
            obstacle_simulator=obstacle_simulator.with_time(time),
            obstacle_state_observer=obstacle_collector,
            boundary=fixed_boundary if use_boundary else None,
        )

    @staticmethod
    def planner_from_mpcc_unicycle(
        *,
        horizon: int = 30,
        temperature: float = 50.0,
        reference: Path = reference.small_circle,
        obstacles: ObstacleSimulatorProvider = obstacles.none,
        weights: JaxMpccPlannerWeights = JaxMpccPlannerWeights(),
        sampling: JaxSamplingOptions = JaxSamplingOptions(),
        risk_metric: UnicycleRiskMetric = risk.mean_variance(
            gamma=0.1, sample_count=10
        ),
    ) -> JaxMpccUnicyclePlannerConfiguration:
        time = types.time(step_size=0.1)
        obstacle_simulator = obstacles()
        position_extractor = extract.from_physical(extract.planar.positions())

        planner, augmented_model, contouring_cost, lag_cost = mppi.mpcc(
            time=time,
            model=model.unicycle.dynamical(
                time=time,
                speed_limits=(0.0, 5.0),
                angular_velocity_limits=(-1.5, 1.5),
            ),
            sampler=sampler.gaussian(
                standard_deviation=sampling.physical_standard_deviation,
                rollout_count=sampling.rollout_count,
                to_batch=types.unicycle.control_input_batch.create,
                seed=sampling.physical_seed,
            ),
            costs=(
                costs.comfort.control_smoothing(weights=weights.control_smoothing),
                costs.comfort.control_effort(weights=weights.control_effort),
                costs.safety.collision(
                    obstacle_states=(
                        forecasts_collector := collectors.obstacle_forecasts.decorating(
                            obstacles_provider := create_obstacles.provider.predicting(
                                predictor=predictor.curvilinear(
                                    horizon=horizon,
                                    model=model.integrator.obstacle(
                                        time=time, state_dimension=3
                                    ),
                                    estimator=(
                                        model.integrator.estimator.kf(
                                            time=time,
                                            process_noise_covariance=1e-4,
                                            observation_noise_covariance=1e-8,
                                            observation_dimension=3,
                                        )
                                    ),
                                    prediction=IntegratorPredictionCreator(),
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
                        )
                    ),
                    sampler=create_obstacles.sampler.gaussian(
                        seed=sampling.obstacle_seed
                    ),
                    distance=(
                        circles_distance := distance.circles(
                            ego=Circles(
                                origins=array([[0.0, 0.0]], shape=(V := 1, 2)),
                                radii=array([vehicle_radius := 0.25], shape=(V,)),
                            ),
                            obstacle=Circles(
                                origins=array([[0.0, 0.0]], shape=(C := 1, 2)),
                                radii=array([obstacle_radius := 0.15], shape=(C,)),
                            ),
                            position_extractor=position_extractor,
                            heading_extractor=extract.from_physical(
                                extract.planar.headings()
                            ),
                            obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
                            obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
                        )
                    ),
                    distance_threshold=array([0.5], shape=(V,)),
                    weight=weights.collision,
                    metric=(risk_collector := collectors.risk.decorating(risk_metric)),
                ),
            ),
            reference=reference,
            position_extractor=position_extractor,
            config={
                "weights": {
                    "contouring": weights.contouring,
                    "lag": weights.lag,
                    "progress": weights.progress,
                },
                "virtual": {
                    "velocity_limits": (0.5, 5.0),
                    "sampling_standard_deviation": sampling.virtual_standard_deviation,
                    "sampling_seed": sampling.virtual_seed,
                },
            },
            temperature=create_temperature.constant(temperature),
            filter_function=filters.savgol(window_length=15, polynomial_order=3),
        )

        planner = (
            trajectories_collector := collectors.trajectories.decorating(
                control_collector := collectors.controls.decorating(
                    state_collector := collectors.states.planner.decorating(
                        planner,
                        transformer=types.augmented.state_sequence.of_states(
                            physical=types.unicycle.state_sequence.of_states,
                            virtual=types.simple.state_sequence.of_states,
                        ),
                    )
                ),
                model=augmented_model,
            )
        )

        obstacle_collector = collectors.obstacle_states.decorating(
            obstacles_provider, transformer=types.planar_obstacle_poses.of_states
        )

        return JaxMpccUnicyclePlannerConfiguration(
            horizon=horizon,
            time=time,
            reference=reference,
            planner=planner,
            model=augmented_model,
            vehicle_radius=vehicle_radius,
            obstacle_radius=obstacle_radius,
            registry=metrics.registry(
                mpcc_error_metrics := metrics.mpcc_error(
                    contouring=contouring_cost, lag=lag_cost
                ),
                collision_metrics := metrics.collision(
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
            ),
            metrics=(mpcc_error_metrics, collision_metrics),
            obstacle_simulator=obstacle_simulator.with_time(time),
            obstacle_state_observer=obstacle_collector,
        )
