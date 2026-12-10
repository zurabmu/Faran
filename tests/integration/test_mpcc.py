from typing import Callable, Protocol, Sequence

from faran import (
    AugmentedState,
    StateSequence,
    StateBatch,
    ControlInputSequence,
    ControlInputBatch,
    DynamicalModel,
    Path,
    ExplicitBoundary,
    ObstacleStates,
    ObstacleStateObserver,
    ObstacleSimulator,
    Weights,
    Mppi,
    MetricRegistry,
    CollisionMetric,
    MpccErrorMetric,
    Time,
    access,
    risk,
)
from faran.types import ObstaclePositions
from faran_visualizer import (
    MpccVisualizationDescription,
    PositionCovariances,
    visualizer,
    configure as configure_visualizer,
)

from tests.utilities import (
    MpccStates,
    VisualizationData,
    mpcc_frames,
    mpcc_plots,
    project_root,
)
from tests.examples import mpcc, reference, obstacles, sampling, weights
from pytest import mark, fixture
from tests.dsl import backends


@fixture(scope="session", autouse=True)
def configure_visualizer_output_directory() -> None:
    configure_visualizer(output_directory=project_root() / "tests" / "visualizations")


class MpccBicyclePlannerConfiguration[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesForTimeStepT: ObstacleStates,
    ForecastT,
](Protocol):
    @property
    def reference(self) -> Path:
        """Returns the reference path."""
        ...

    @property
    def boundary(self) -> ExplicitBoundary | None:
        """Returns the explicit boundary, if any."""
        ...

    @property
    def planner(self) -> Mppi[StateT, InputSequenceT, Weights]:
        """Returns the MPCC planner."""
        ...

    @property
    def model(
        self,
    ) -> DynamicalModel[
        StateT, StateSequence, StateBatchT, InputSequenceT, InputBatchT
    ]:
        """Returns the augmented dynamical model."""
        ...

    @property
    def time(self) -> Time:
        """Returns the time configuration of the model."""
        ...

    @property
    def wheelbase(self) -> float:
        """Returns the vehicle wheelbase (to be used in the visualization)."""
        ...

    @property
    def vehicle_width(self) -> float:
        """Returns the vehicle width (to be used in the visualization)."""
        ...

    @property
    def registry(self) -> MetricRegistry:
        """Returns the metric registry used by the planner."""
        ...

    @property
    def metrics(self) -> tuple[MpccErrorMetric, CollisionMetric | None]:
        """Returns the metrics used by the planner."""
        ...

    @property
    def obstacle_simulator(
        self,
    ) -> ObstacleSimulator[ObstacleStatesForTimeStepT] | None:
        """Returns the obstacle simulator, if any."""
        ...

    @property
    def obstacle_state_observer(
        self,
    ) -> ObstacleStateObserver[ObstacleStatesForTimeStepT] | None:
        """Returns the obstacle state observer, if any."""
        ...

    @property
    def initial_state(self) -> StateT:
        """Returns the initial augmented state."""
        ...

    @property
    def nominal_input(self) -> InputSequenceT:
        """Returns the nominal control input sequence."""
        ...

    @property
    def path_parameter_extractor(self) -> Callable[[StateT], float]:
        """Returns the extractor of the path parameter of a state."""
        ...

    @property
    def forecast_position_extractor(
        self,
    ) -> Callable[[ForecastT], ObstaclePositions]:
        """Returns the extractor of the positions of an obstacle forecast."""
        ...

    @property
    def forecast_position_covariance_extractor(
        self,
    ) -> Callable[[ForecastT], PositionCovariances | None]:
        """Returns the extractor of the position covariances of an obstacle forecast."""
        ...


class MpccUnicyclePlannerConfiguration[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesForTimeStepT: ObstacleStates,
    ForecastT,
](Protocol):
    @property
    def reference(self) -> Path:
        """Returns the reference path."""
        ...

    @property
    def boundary(self) -> ExplicitBoundary | None:
        """Returns the explicit boundary, if any."""
        ...

    @property
    def planner(self) -> Mppi[StateT, InputSequenceT, Weights]:
        """Returns the MPCC planner."""
        ...

    @property
    def model(
        self,
    ) -> DynamicalModel[
        StateT, StateSequence, StateBatchT, InputSequenceT, InputBatchT
    ]:
        """Returns the augmented dynamical model."""
        ...

    @property
    def time(self) -> Time:
        """Returns the time configuration of the model."""
        ...

    @property
    def vehicle_radius(self) -> float:
        """Returns the vehicle radius (to be used in the visualization)."""
        ...

    @property
    def obstacle_radius(self) -> float:
        """Returns the obstacle radius (to be used in the visualization)."""
        ...

    @property
    def registry(self) -> MetricRegistry:
        """Returns the metric registry used by the planner."""
        ...

    @property
    def metrics(self) -> tuple[MpccErrorMetric, CollisionMetric | None]:
        """Returns the metrics used by the planner."""
        ...

    @property
    def obstacle_simulator(
        self,
    ) -> ObstacleSimulator[ObstacleStatesForTimeStepT] | None:
        """Returns the obstacle simulator, if any."""
        ...

    @property
    def obstacle_state_observer(
        self,
    ) -> ObstacleStateObserver[ObstacleStatesForTimeStepT] | None:
        """Returns the obstacle state observer, if any."""
        ...

    @property
    def initial_state(self) -> StateT:
        """Returns the initial augmented state."""
        ...

    @property
    def nominal_input(self) -> InputSequenceT:
        """Returns the nominal control input sequence."""
        ...

    @property
    def path_parameter_extractor(self) -> Callable[[StateT], float]:
        """Returns the extractor of the path parameter of a state."""
        ...

    @property
    def forecast_position_extractor(
        self,
    ) -> Callable[[ForecastT], ObstaclePositions]:
        """Returns the extractor of the positions of an obstacle forecast."""
        ...

    @property
    def forecast_position_covariance_extractor(
        self,
    ) -> Callable[[ForecastT], PositionCovariances | None]:
        """Returns the extractor of the position covariances of an obstacle forecast."""
        ...


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[
        (
            mpcc.numpy.planner_from_base(temperature=50.0),
            "numpy-from-base",
        ),
        (
            mpcc.numpy.planner_from_augmented(temperature=50.0),
            "numpy-from-augmented",
        ),
        (
            mpcc.numpy.planner_from_mpcc(temperature=50.0),
            "numpy-from-mpcc",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.short_loop,
                use_boundary=True,
            ),
            "numpy-from-mpcc-with-boundary",
        ),
    ],
    jax=lambda: [
        (
            mpcc.jax.planner_from_base(temperature=50.0),
            "jax-from-base",
        ),
        (
            mpcc.jax.planner_from_augmented(temperature=50.0),
            "jax-from-augmented",
        ),
        (
            mpcc.jax.planner_from_mpcc(temperature=50.0),
            "jax-from-mpcc",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0, reference=reference.jax.short_loop, use_boundary=True
            ),
            "jax-from-mpcc-with-boundary",
        ),
    ],
)
@mark.visualize.with_args(visualizer.mpcc, lambda seed: seed)
@mark.filterwarnings("ignore:.*'obstacle_states'.*not.*data.*")
@mark.filterwarnings("ignore:.*'obstacle_observations'.*not.*data.*")
@mark.filterwarnings("error")
@mark.integration
def test_that_mpcc_planner_follows_path_without_excessive_deviation[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesT: ObstacleStates,
    ForecastT,
](
    visualization: VisualizationData[MpccVisualizationDescription],
    configuration: MpccBicyclePlannerConfiguration[
        StateT, StateBatchT, InputSequenceT, InputBatchT, ObstacleStatesT, ForecastT
    ],
    configuration_name: str,
) -> None:
    reference = configuration.reference
    planner = configuration.planner
    model = configuration.model
    registry = configuration.registry
    error_metric, _ = configuration.metrics

    current_state = configuration.initial_state
    nominal_input = configuration.nominal_input

    min_progress = reference.path_length * 0.9
    progress = 0.0

    for t in range(max_steps := 150):
        control = planner.step(
            nominal_input=nominal_input,
            initial_state=current_state,
        )

        nominal_input = control.nominal
        current_state = model.step(inputs=control.optimal, state=current_state)

        if (progress := current_state.virtual.array[0]) >= min_progress:
            break

    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)

    visualization.data_is(
        MpccVisualizationDescription(
            reference=reference,
            time=configuration.time,
            frames=mpcc_frames(
                states=registry.data(access.states.assume(MpccStates).require()),
                errors=errors,
                trajectories=trajectories,
            ),
            path_parameter=configuration.path_parameter_extractor,
            wheelbase=configuration.wheelbase,
            vehicle_width=configuration.vehicle_width,
            max_contouring_error=(max_contouring_error := 2.5),
            max_lag_error=(max_lag_error := 5.0),
            boundary=configuration.boundary,
        )
    ).seed_is(configuration_name)

    assert progress >= min_progress, (
        f"Vehicle did not make sufficient progress along the path in {max_steps} steps. "
        f"Final path parameter: {progress:.1f}, expected > {min_progress:.1f}"
    )

    assert (max_contouring := errors.max_contouring) < max_contouring_error, (
        f"Vehicle deviated too far from the reference path. "
        f"Max contouring error: {max_contouring:.2f} m, expected < {max_contouring_error:.2f} m"
    )

    assert (max_lag := errors.max_lag) < max_lag_error, (
        f"Vehicle had excessive lag error along the reference path. "
        f"Max lag error: {max_lag:.2f} m, expected < {max_lag_error:.2f} m"
    )

    assert len(trajectories) == t + 1, (
        f"Expected {t + 1} collected trajectories, but found {len(trajectories)}."
    )


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[
        (
            mpcc.numpy.planner_from_augmented(
                temperature=50.0,
                reference=reference.numpy.loop,
                obstacles=obstacles.numpy.static.loop,
            ),
            "numpy-from-augmented-static",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.loop,
                obstacles=obstacles.numpy.static.loop,
            ),
            "numpy-from-mpcc-static",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.loop,
                obstacles=obstacles.numpy.static.loop,
                use_halton=True,
            ),
            "numpy-from-mpcc-halton-static",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.slalom,
                obstacles=obstacles.numpy.dynamic.slalom,
            ),
            "numpy-from-mpcc-dynamic",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.short,
                obstacles=obstacles.numpy.dynamic.short,
                use_risk_metric=True,
            ),
            "numpy-from-mpcc-dynamic-uncertain",
        ),
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.short,
                obstacles=obstacles.numpy.dynamic.short,
                use_kalman_filters=True,
                use_observation_noise=True,
                use_risk_metric=True,
            ),
            "numpy-from-mpcc-kalman-noisy-observations",
        ),
    ],
    jax=lambda: [
        (
            mpcc.jax.planner_from_augmented(
                temperature=50.0,
                reference=reference.jax.loop,
                obstacles=obstacles.jax.static.loop,
            ),
            "jax-from-augmented-static",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.loop,
                obstacles=obstacles.jax.static.loop,
            ),
            "jax-from-mpcc-static",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.loop,
                obstacles=obstacles.jax.static.loop,
                use_halton=True,
            ),
            "jax-from-mpcc-halton-static",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.slalom,
                obstacles=obstacles.jax.dynamic.slalom,
            ),
            "jax-from-mpcc-dynamic",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.short,
                obstacles=obstacles.jax.dynamic.short,
                use_risk_metric=True,
            ),
            "jax-from-mpcc-dynamic-uncertain",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.highway,
                obstacles=obstacles.jax.dynamic.highway,
                sampling=sampling.jax.modified(steering_standard_deviation=0.025),
                weights=weights.jax.modified(contouring=75.0),
                risk_metric=risk.jax.entropic_risk(theta=1.0, sample_count=25),
                horizon=35,
                use_risk_metric=True,
                use_halton=True,
            ),
            "jax-from-mpcc-highway-uncertain",
        ),
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.highway,
                obstacles=obstacles.jax.dynamic.highway,
                use_kalman_filters=True,
                use_observation_noise=True,
                use_risk_metric=True,
            ),
            "jax-from-mpcc-kalman-noisy-observations",
        ),
    ],
)
@mark.visualize.with_args(visualizer.mpcc, lambda seed: f"{seed}-obstacles")
@mark.filterwarnings("error")
@mark.integration
def test_that_mpcc_planner_follows_path_without_collision_when_obstacles_are_present[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesT: ObstacleStates,
    ForecastT,
](
    visualization: VisualizationData[MpccVisualizationDescription],
    configuration: MpccBicyclePlannerConfiguration[
        StateT, StateBatchT, InputSequenceT, InputBatchT, ObstacleStatesT, ForecastT
    ],
    configuration_name: str,
) -> None:
    reference = configuration.reference
    planner = configuration.planner
    model = configuration.model
    registry = configuration.registry
    error_metric, collision_metric = configuration.metrics
    obstacle_simulator = configuration.obstacle_simulator
    obstacle_state_observer = configuration.obstacle_state_observer

    current_state = configuration.initial_state
    nominal_input = configuration.nominal_input

    assert collision_metric is not None, (
        "Collision metric must be provided for this test."
    )
    assert obstacle_simulator is not None, (
        "Obstacle simulator must be provided for this test."
    )
    assert obstacle_state_observer is not None, (
        "Obstacle state observer must be provided for this test."
    )

    min_progress = reference.path_length * 0.7
    progress = 0.0

    for t in range(max_steps := 350):
        control = planner.step(
            nominal_input=nominal_input,
            initial_state=current_state,
        )

        nominal_input = control.nominal
        current_state = model.step(inputs=control.optimal, state=current_state)
        obstacle_state_observer.observe(obstacle_simulator.step())

        if (progress := current_state.virtual.array[0]) >= min_progress:
            break

    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)
    collision = registry.get(collision_metric)

    visualization.data_is(
        MpccVisualizationDescription(
            reference=reference,
            time=configuration.time,
            frames=mpcc_frames(
                states=registry.data(access.states.assume(MpccStates).require()),
                errors=errors,
                trajectories=trajectories,
                obstacles=registry.data(access.obstacle_states.require()),
                obstacle_observations=registry.data(access.obstacle_observations),
                obstacle_forecasts=registry.data(
                    access.obstacle_forecasts.assume(Sequence[ForecastT]).require()
                ),
                controls=registry.data(access.controls.require()),
                risks=registry.data(access.risks),
            ),
            path_parameter=configuration.path_parameter_extractor,
            forecast_positions=configuration.forecast_position_extractor,
            forecast_position_covariances=(
                configuration.forecast_position_covariance_extractor
            ),
            wheelbase=configuration.wheelbase,
            vehicle_width=configuration.vehicle_width,
            max_contouring_error=(max_contouring_error := 5.0),
            max_lag_error=(max_lag_error := 7.5),
            boundary=configuration.boundary,
            plots=mpcc_plots(with_risk=registry.data(access.risks) is not None),
        )
    ).seed_is(configuration_name)

    assert progress >= min_progress, (
        f"Vehicle did not make sufficient progress along the path in {max_steps} steps. "
        f"Final path parameter: {progress:.1f}, expected >= {min_progress:.1f}"
    )

    assert (max_contouring := errors.max_contouring) < max_contouring_error, (
        f"Vehicle deviated too far from the reference path. "
        f"Max lateral deviation: {max_contouring:.2f} m, expected < {max_contouring_error:.2f} m"
    )

    assert (max_lag := errors.max_lag) < max_lag_error, (
        f"Vehicle had excessive lag error along the reference path. "
        f"Max lag error: {max_lag:.2f} m, expected < {max_lag_error:.2f} m"
    )

    assert (min_distance := collision.min_distances.min()) > (safe_distance := 0.0), (
        f"Vehicle came too close to obstacles. "
        f"Min distance to obstacles: {min_distance:.2f} m, expected > {safe_distance:.2f} m"
    )

    assert len(trajectories) == t + 1, (
        f"Expected {t + 1} collected trajectories, but found {len(trajectories)}."
    )


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[
        (
            mpcc.numpy.planner_from_mpcc(
                temperature=50.0,
                reference=reference.numpy.cyclic,
                obstacles=obstacles.numpy.static.cyclic,
                cyclic_reference=True,
            ),
            "numpy-from-mpcc",
        ),
    ],
    jax=lambda: [
        (
            mpcc.jax.planner_from_mpcc(
                temperature=50.0,
                reference=reference.jax.cyclic,
                obstacles=obstacles.jax.static.cyclic,
                cyclic_reference=True,
            ),
            "jax-from-mpcc",
        )
    ],
)
@mark.visualize.with_args(visualizer.mpcc, lambda seed: f"{seed}-three-laps")
@mark.filterwarnings("error")
@mark.integration
def test_that_mpcc_planner_completes_three_laps_without_collision[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesT: ObstacleStates,
    ForecastT,
](
    visualization: VisualizationData[MpccVisualizationDescription],
    configuration: MpccBicyclePlannerConfiguration[
        StateT, StateBatchT, InputSequenceT, InputBatchT, ObstacleStatesT, ForecastT
    ],
    configuration_name: str,
) -> None:
    reference = configuration.reference
    planner = configuration.planner
    model = configuration.model
    registry = configuration.registry
    error_metric, collision_metric = configuration.metrics
    obstacle_simulator = configuration.obstacle_simulator
    obstacle_state_observer = configuration.obstacle_state_observer

    current_state = configuration.initial_state
    nominal_input = configuration.nominal_input

    assert collision_metric is not None, "Collision metric must be provided."
    assert obstacle_simulator is not None, "Obstacle simulator must be provided."
    assert obstacle_state_observer is not None, (
        "Obstacle state observer must be provided."
    )

    target_laps = 3
    path_length = reference.path_length
    previous_progress = float(current_state.virtual.array[0])
    completed_laps = 0

    for t in range(max_steps := 450):
        control = planner.step(
            nominal_input=nominal_input,
            initial_state=current_state,
        )

        nominal_input = control.nominal
        current_state = model.step(inputs=control.optimal, state=current_state)
        obstacle_state_observer.observe(obstacle_simulator.step())

        progress = float(current_state.virtual.array[0])

        if (progress - previous_progress) < (-0.5 * path_length):
            completed_laps += 1

        previous_progress = progress

        if completed_laps >= target_laps:
            break

    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)
    collision = registry.get(collision_metric)

    visualization.data_is(
        MpccVisualizationDescription(
            reference=reference,
            time=configuration.time,
            frames=mpcc_frames(
                states=registry.data(access.states.assume(MpccStates).require()),
                errors=errors,
                trajectories=trajectories,
                obstacles=registry.data(access.obstacle_states.require()),
                obstacle_forecasts=registry.data(
                    access.obstacle_forecasts.assume(Sequence[ForecastT]).require()
                ),
                controls=registry.data(access.controls.require()),
                risks=registry.data(access.risks),
            ),
            path_parameter=configuration.path_parameter_extractor,
            forecast_positions=configuration.forecast_position_extractor,
            forecast_position_covariances=(
                configuration.forecast_position_covariance_extractor
            ),
            wheelbase=configuration.wheelbase,
            vehicle_width=configuration.vehicle_width,
            max_contouring_error=(max_contouring_error := 5.0),
            max_lag_error=(max_lag_error := 7.0),
            boundary=configuration.boundary,
            plots=mpcc_plots(with_risk=registry.data(access.risks) is not None),
        )
    ).seed_is(configuration_name)

    assert completed_laps == target_laps, (
        f"Vehicle did not complete the required number of laps in {max_steps} steps. "
        f"Completed: {completed_laps}, expected: {target_laps}"
    )

    assert (max_contouring := errors.max_contouring) < max_contouring_error, (
        f"Vehicle deviated too far from the reference path. "
        f"Max contouring error: {max_contouring:.2f} m, expected < {max_contouring_error:.2f} m"
    )

    assert (max_lag := errors.max_lag) < max_lag_error, (
        f"Vehicle had excessive lag error along the reference path. "
        f"Max lag error: {max_lag:.2f} m, expected < {max_lag_error:.2f} m"
    )

    assert (min_distance := collision.min_distances.min()) > (safe_distance := 0.0), (
        f"Vehicle came too close to obstacles. "
        f"Min distance to obstacles: {min_distance:.2f} m, expected > {safe_distance:.2f} m"
    )

    assert len(trajectories) == t + 1, (
        f"Expected {t + 1} collected trajectories, but found {len(trajectories)}."
    )


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[
        (
            mpcc.numpy.planner_from_mpcc_unicycle(
                temperature=50.0,
                reference=reference.numpy.short,
                obstacles=obstacles.numpy.pedestrian.crossing,
            ),
            "numpy-unicycle-pedestrian",
        ),
    ],
    jax=lambda: [
        (
            mpcc.jax.planner_from_mpcc_unicycle(
                temperature=50.0,
                reference=reference.jax.short,
                obstacles=obstacles.jax.pedestrian.crossing,
            ),
            "jax-unicycle-pedestrian",
        )
    ],
)
@mark.visualize.with_args(visualizer.mpcc, lambda seed: f"{seed}-pedestrian")
@mark.filterwarnings("error")
@mark.integration
def test_that_planner_avoids_pedestrians[
    StateT: AugmentedState,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
    ObstacleStatesT: ObstacleStates,
    ForecastT,
](
    visualization: VisualizationData[MpccVisualizationDescription],
    configuration: MpccUnicyclePlannerConfiguration[
        StateT, StateBatchT, InputSequenceT, InputBatchT, ObstacleStatesT, ForecastT
    ],
    configuration_name: str,
) -> None:
    reference = configuration.reference
    planner = configuration.planner
    model = configuration.model
    registry = configuration.registry
    error_metric, collision_metric = configuration.metrics
    obstacle_simulator = configuration.obstacle_simulator
    obstacle_state_observer = configuration.obstacle_state_observer

    current_state = configuration.initial_state
    nominal_input = configuration.nominal_input

    assert collision_metric is not None, (
        "Collision metric must be provided for this test."
    )
    assert obstacle_simulator is not None, (
        "Obstacle simulator must be provided for this test."
    )
    assert obstacle_state_observer is not None, (
        "Obstacle state observer must be provided for this test."
    )

    min_progress = reference.path_length * 0.7
    progress = 0.0

    for t in range(max_steps := 350):
        control = planner.step(
            nominal_input=nominal_input,
            initial_state=current_state,
        )

        nominal_input = control.nominal
        current_state = model.step(inputs=control.optimal, state=current_state)
        obstacle_state_observer.observe(obstacle_simulator.step())

        if (progress := current_state.virtual.array[0]) >= min_progress:
            break

    trajectories = registry.data(access.trajectories.require())
    errors = registry.get(error_metric)
    collision = registry.get(collision_metric)

    visualization.data_is(
        MpccVisualizationDescription(
            reference=reference,
            time=configuration.time,
            frames=mpcc_frames(
                states=registry.data(access.states.assume(MpccStates).require()),
                errors=errors,
                trajectories=trajectories,
                obstacles=registry.data(access.obstacle_states.require()),
                obstacle_forecasts=registry.data(
                    access.obstacle_forecasts.assume(Sequence[ForecastT]).require()
                ),
                controls=registry.data(access.controls.require()),
                risks=registry.data(access.risks),
            ),
            path_parameter=configuration.path_parameter_extractor,
            forecast_positions=configuration.forecast_position_extractor,
            forecast_position_covariances=(
                configuration.forecast_position_covariance_extractor
            ),
            vehicle_type="circle",
            vehicle_radius=configuration.vehicle_radius,
            obstacle_shape="circle",
            obstacle_radius=configuration.obstacle_radius,
            max_contouring_error=(max_contouring_error := 5.0),
            max_lag_error=(max_lag_error := 7.5),
            boundary=configuration.boundary,
            plots=mpcc_plots(with_risk=registry.data(access.risks) is not None),
        )
    ).seed_is(configuration_name)

    assert progress >= min_progress, (
        f"Unicycle did not make sufficient progress along the path in {max_steps} steps. "
        f"Final path parameter: {progress:.1f}, expected >= {min_progress:.1f}"
    )

    assert (max_contouring := errors.max_contouring) < max_contouring_error, (
        f"Unicycle deviated too far from the reference path. "
        f"Max lateral deviation: {max_contouring:.2f} m, expected < {max_contouring_error:.2f} m"
    )

    assert (max_lag := errors.max_lag) < max_lag_error, (
        f"Unicycle had excessive lag error along the reference path. "
        f"Max lag error: {max_lag:.2f} m, expected < {max_lag_error:.2f} m"
    )

    assert (min_distance := collision.min_distances.min()) > (safe_distance := 0.0), (
        f"Unicycle came too close to pedestrians. "
        f"Min distance to obstacles: {min_distance:.2f} m, expected > {safe_distance:.2f} m"
    )

    assert len(trajectories) == t + 1, (
        f"Expected {t + 1} collected trajectories, but found {len(trajectories)}."
    )
