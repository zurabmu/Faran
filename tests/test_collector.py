from typing import Any, Sequence, Callable

from faran import (
    CollectorRegistry,
    Mppi,
    ObstacleStateObserver,
    StateSequence,
    SimulationDataAccessor,
    NoCollectedDataWarning,
    collectors,
    access,
    types,
    model,
    obstacles,
    mppi as create_mppi,
)
from faran.collectors import EveryStep, Retention

from numtypes import array

import numpy as np

from tests.dsl import stubs, costs, planners, memory, mppi as data
from pytest import mark, warns
from pytest_subtests import SubTests
from tests.dsl import backends


class test_that_collector_registry_discards_incomplete_data_for_time_step:
    @staticmethod
    def cases(data, types, collectors) -> Sequence[tuple]:
        states = data.state_batch(
            np.random.rand(T := 4, D_x := 5, M := 1),
        )
        obstacle_states = data.planar_obstacle_poses(
            x=(x_data := np.random.rand(T, K := 3)),
            y=(y_data := np.random.rand(T, K)),
            heading=(heading_data := np.random.rand(T, K)),
        )

        return [
            (
                registry := collectors.registry(
                    mppi := collectors.states.decorating(
                        stubs.Mppi.create(),
                        transformer=types.simple.state_sequence.of_states,
                    ),
                    # Can also be collected without a transformer
                    observer := collectors.obstacle_states.decorating(
                        stubs.ObstacleStateObserver.create()
                    ),
                ),
                mppi,
                observer,
                horizon := 4,
                nominal_input := data.control_input_sequence(
                    np.random.rand(T, D_u := 2)
                ),
                state_at := lambda t: states.at(time_step=t, rollout=0),
                obstacle_states_at := lambda t: obstacle_states.at(time_step=t),
                expected_states := lambda missing: [
                    states.at(time_step=t, rollout=0) for t in range(T - missing)
                ],
                expected_obstacle_states := lambda missing: [
                    obstacle_states.at(time_step=t) for t in range(T - missing)
                ],
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "mppi",
            "observer",
            "horizon",
            "nominal_input",
            "state_at",
            "obstacle_states_at",
            "expected_states",
            "expected_obstacle_states",
        ],
        numpy=cases(data=data.numpy, types=types.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(
            data=data.jax, types=types.jax, collectors=collectors.jax
        ),
    )
    @mark.filterwarnings("error")
    def test[StateT, InputSequenceT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        mppi: Mppi[StateT, InputSequenceT],
        observer: ObstacleStateObserver[ObstacleStatesForTimeStepT],
        horizon: int,
        nominal_input: InputSequenceT,
        state_at: Callable[[int], StateT],
        obstacle_states_at: Callable[[int], ObstacleStatesForTimeStepT],
        expected_states: Callable[[int], StateSequence],
        expected_obstacle_states: Callable[[int], Sequence[ObstacleStatesForTimeStepT]],
        subtests: SubTests,
    ) -> None:
        def mppi_step(step: int) -> None:
            mppi.step(
                temperature=1.0,
                nominal_input=nominal_input,
                initial_state=state_at(step),
            )

        def observe(step: int) -> None:
            observer.observe(obstacle_states_at(step))

        for step in range(horizon - 2):
            mppi_step(step)
            observe(step)

        with subtests.test("missing obstacle state"):
            mppi_step(horizon - 2)

            assert np.allclose(registry.data(access.states), expected_states(missing=2))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=2),
            )

        with subtests.test("equal number of collected states and obstacle states"):
            observe(horizon - 2)

            assert np.allclose(registry.data(access.states), expected_states(missing=1))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=1),
            )

        with subtests.test("missing state"):
            observe(horizon - 1)

            assert np.allclose(registry.data(access.states), expected_states(missing=1))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=1),
            )

        with subtests.test("complete data"):
            mppi_step(horizon - 1)

            assert np.allclose(registry.data(access.states), expected_states(missing=0))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=0),
            )


class test_that_collector_registry_emits_warnings_when_collectors_do_not_collect_data:
    @staticmethod
    def cases(data, collectors) -> Sequence[tuple]:
        states = data.state_batch(
            np.random.rand(T := 4, D_x := 5, M := 1),
        )

        return [
            (
                registry := collectors.registry(
                    mppi := collectors.states.decorating(stubs.Mppi.create()),
                    # This collector is registered, but it never collects any data.
                    # In such cases, the registry ignores this collector and only issues a warning.
                    collectors.controls.decorating(mppi),
                ),
                mppi,
                horizon := 4,
                nominal_input := data.control_input_sequence(
                    np.random.rand(T, D_u := 2)
                ),
                state_at := lambda t: states.at(time_step=t, rollout=0),
            ),
        ]

    @backends.parametrize(
        ["registry", "mppi", "horizon", "nominal_input", "state_at"],
        numpy=cases(data=data.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(data=data.jax, collectors=collectors.jax),
    )
    def test[StateT, InputSequenceT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        mppi: Mppi[StateT, InputSequenceT],
        horizon: int,
        nominal_input: InputSequenceT,
        state_at: Callable[[int], StateT],
    ) -> None:
        for step in range(horizon):
            mppi.step(
                temperature=1.0,
                nominal_input=nominal_input,
                initial_state=state_at(step),
            )

        with warns(NoCollectedDataWarning):
            registry.data(access.states)


class test_that_obstacle_state_collector_works_when_number_of_obstacles_varies:
    @staticmethod
    def cases(data, types, collectors) -> Sequence[tuple]:
        obstacle_states = [
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0, 1.0], shape=(K_0 := 2,)),
                y=array([1.0, 2.0], shape=(K_0,)),
                heading=array([0.0, 3.0], shape=(K_0,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0, 1.0, 2.0], shape=(K_1 := 3,)),
                y=array([1.0, 2.0, 3.0], shape=(K_1,)),
                heading=array([0.0, 3.0, 6.0], shape=(K_1,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0], shape=(K_2 := 1,)),
                y=array([1.0], shape=(K_2,)),
                heading=array([0.0], shape=(K_2,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([], shape=(K_3 := 0,)),
                y=array([], shape=(K_3,)),
                heading=array([], shape=(K_3,)),
            ),
        ]

        return [
            (
                registry := collectors.registry(
                    observer := collectors.obstacle_states.decorating(
                        stubs.ObstacleStateObserver.create(),
                        transformer=types.planar_obstacle_poses.of_states,
                    ),
                ),
                observer,
                horizon := (T := 4),
                obstacle_states_at := lambda t: obstacle_states[t],
                expected_obstacle_states := array(
                    [
                        [[0.0, 1.0, np.nan], [1.0, 2.0, np.nan], [0.0, 3.0, np.nan]],
                        [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 3.0, 6.0]],
                        [
                            [0.0, np.nan, np.nan],
                            [1.0, np.nan, np.nan],
                            [0.0, np.nan, np.nan],
                        ],
                        [
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                        ],
                    ],
                    shape=(T, D_o := 3, K := 3),
                ),
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "observer",
            "horizon",
            "obstacle_states_at",
            "expected_obstacle_states",
        ],
        numpy=cases(data=data.numpy, types=types.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(
            data=data.jax, types=types.jax, collectors=collectors.jax
        ),
    )
    def test[ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        observer: ObstacleStateObserver[ObstacleStatesForTimeStepT],
        horizon: int,
        obstacle_states_at: Callable[[int], ObstacleStatesForTimeStepT],
        expected_obstacle_states: Sequence[ObstacleStatesForTimeStepT],
    ) -> None:
        for step in range(horizon):
            observer.observe(obstacle_states_at(step))

        assert np.allclose(
            registry.data(access.obstacle_states),
            expected_obstacle_states,
            equal_nan=True,
        )


class test_that_collectors_collect_data:
    @staticmethod
    def cases(
        data, model, types, obstacles, planners, costs, collectors, create_mppi
    ) -> Sequence[tuple]:
        def states() -> tuple:
            nominal_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            positions = [1.0, 2.0, 3.0]

            def create(retention) -> tuple:
                mppi = collectors.states.decorating(
                    stubs.Mppi.create(), retention=retention
                )
                return mppi, lambda step: mppi.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=data.state(
                        array([positions[step]], shape=(D_x := 1,))
                    ),
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.states.require(),
                values_of := lambda states: states,
                expected := [[1.0], [2.0], [3.0]],
            )

        def controls() -> tuple:
            state = data.state(array([0.0], shape=(D_x := 1,)))
            inputs = [
                data.control_input_sequence(np.random.rand(T := 3, D_u := 2))
                for _ in range(3)
            ]

            def create(retention) -> tuple:
                mppi = collectors.controls.decorating(
                    stubs.Mppi.create(), retention=retention
                )
                return mppi, lambda step: mppi.step(
                    temperature=1.0, nominal_input=inputs[step], initial_state=state
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.controls.require(),
                values_of := lambda controls: [it.optimal for it in controls],
                expected := inputs,
            )

        def trajectories() -> tuple:
            no_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            initial_states = [1.0, 2.0, 3.0]

            def create(retention) -> tuple:
                mppi = collectors.trajectories.decorating(
                    stubs.Mppi.create(),
                    model=model.integrator.dynamical(time_step_size=0.1),
                    retention=retention,
                )
                return mppi, lambda step: mppi.step(
                    temperature=1.0,
                    nominal_input=no_input,
                    initial_state=data.state(
                        array([initial_states[step]], shape=(D_x := 1,))
                    ),
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.trajectories.require(),
                values_of := lambda trajectories: [
                    (it.optimal, it.nominal) for it in trajectories
                ],
                expected := [
                    (np.full((T, 1), state), np.full((T, 1), state))
                    for state in initial_states
                ],
            )

        def samples_in_planner() -> tuple:
            samples = data.control_input_batch(np.random.rand(T := 3, D_u := 1, M := 2))
            nominal_input = data.control_input_sequence(np.zeros((T, D_u)))
            initial_state = data.state(array([0.0], shape=(D_x := 1,)))

            def create(retention) -> tuple:
                sampler = collectors.samples.decorating(
                    stubs.Sampler.returns(samples, when_nominal_input_is=nominal_input),
                    retention=retention,
                )
                integrator = model.integrator.dynamical(time_step_size=0.1)
                planner = create_mppi.base(
                    model=integrator, cost_function=costs.energy(), sampler=sampler
                )
                return sampler, lambda step: planner.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=initial_state,
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.samples.require(),
                values_of := lambda samples: samples,
                expected := [samples, samples, samples],
            )

        def rollouts_in_planner() -> tuple:
            samples = data.control_input_batch(np.ones((T := 3, D_u := 1, M := 2)))
            nominal_input = data.control_input_sequence(np.zeros((T, D_u)))
            initial_positions = [1.0, 2.0, 3.0]
            dt = 0.1

            def create(retention) -> tuple:
                sampler = collectors.samples.decorating(
                    stubs.Sampler.returns(samples, when_nominal_input_is=nominal_input)
                )
                integrator = model.integrator.dynamical(time_step_size=dt)
                planner = collectors.rollouts.decorating(
                    create_mppi.base(
                        model=integrator, cost_function=costs.energy(), sampler=sampler
                    ),
                    model=integrator,
                    samples=sampler,
                    retention=retention,
                )
                return planner, lambda step: planner.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=data.state(
                        array([initial_positions[step]], shape=(D_x := 1,))
                    ),
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.rollouts.require(),
                values_of := lambda rollouts: rollouts,
                expected := [
                    np.full((T, 1, M), [[[x + dt]], [[x + 2 * dt]], [[x + 3 * dt]]])
                    for x in initial_positions
                ],
            )

        def risks() -> tuple:
            risk = np.random.rand(T := 3, M := 4)
            states = data.state_batch(np.random.rand(T, D_x := 3, M))
            obstacle_states = data.planar_obstacle_poses(
                x=np.random.rand(T, K := 2), y=np.random.rand(T, K)
            )
            sampler = stubs.ObstacleStateSampler.returns(
                data.planar_obstacle_pose_samples(
                    x=np.random.rand(T, K, N := 1), y=np.random.rand(T, K, N)
                ),
                when_obstacle_states_are=obstacle_states,
                and_sample_count_is=N,
            )

            def cost_function(*, states, samples):
                return np.zeros((T, M, N))

            def create(retention) -> tuple:
                metric = collectors.risk.decorating(
                    stubs.RiskMetric.returns(risk), retention=retention
                )
                return metric, lambda step: metric.compute(
                    cost_function,
                    states=states,
                    obstacle_states=obstacle_states,
                    sampler=sampler,
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.risks.require(),
                values_of := lambda risks: risks,
                expected := [risk, risk, risk],
            )

        def obstacle_states() -> tuple:
            x, y = np.random.rand(T := 3, K := 2), np.random.rand(T, K)

            def create(retention) -> tuple:
                observer = collectors.obstacle_states.decorating(
                    stubs.ObstacleStateObserver.create(), retention=retention
                )
                return observer, lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.obstacle_states.require(),
                values_of := lambda states: states,
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_observations() -> tuple:
            x, y = np.random.rand(T := 3, K := 2), np.random.rand(T, K)

            def create(retention) -> tuple:
                observer = collectors.obstacle_observations.decorating(
                    stubs.ObstacleStateObserver.create(), retention=retention
                )
                return observer, lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                )

            return (
                create,
                retention := collectors.retention,
                accessor := access.obstacle_observations.require(),
                values_of := lambda observations: observations,
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_forecasts() -> tuple:
            forecast = data.planar_obstacle_poses(
                x=np.random.rand(T := 3, K := 2), y=np.random.rand(T, K)
            )

            def create(retention) -> tuple:
                provider = collectors.obstacle_forecasts.decorating(
                    stubs.ObstacleStateProvider.returns(forecast), retention=retention
                )
                return provider, lambda step: provider()

            return (
                create,
                retention := collectors.retention,
                accessor := access.obstacle_forecasts.require(),
                values_of := lambda forecasts: forecasts,
                expected := [forecast, forecast, forecast],
            )

        def risks_in_planner() -> tuple:
            risk = np.random.rand(T := 3, M := 2)

            def create(retention) -> tuple:
                metric = collectors.risk.decorating(
                    stubs.RiskMetric.returns(risk), retention=retention
                )
                step_planner = planners.stepping_with(
                    stubs.RiskComputingCostFunction.wrapping(
                        costs.energy(), computing_risk_with=metric
                    )
                )
                return metric, lambda step: step_planner()

            return (
                create,
                retention := collectors.retention,
                accessor := access.risks.require(),
                values_of := lambda risks: risks,
                expected := [risk, risk, risk],
            )

        def obstacle_forecasts_in_planner() -> tuple:
            poses = [np.random.rand(D_o := 3, K := 2) for _ in range(3)]
            observations = [
                data.planar_obstacle_poses_for_time_step(x=x, y=y, heading=heading)
                for x, y, heading in poses
            ]

            def create(retention) -> tuple:
                provider = obstacles.provider.predicting(
                    predictor=stubs.EchoingObstacleMotionPredictor.create(),
                    history=types.obstacle_states_running_history.empty(
                        creator=types.planar_obstacle_poses,
                        horizon=1,
                        obstacle_count=K,
                    ),
                )
                forecasts = collectors.obstacle_forecasts.decorating(
                    provider, retention=retention
                )
                step_planner = planners.stepping_with(
                    stubs.ObstacleStatesReadingCostFunction.wrapping(
                        costs.energy(), reading_obstacle_states_from=forecasts
                    )
                )

                def observe_and_step(step: int) -> None:
                    provider.observe(observations[step])
                    step_planner()

                return forecasts, observe_and_step

            return (
                create,
                retention := collectors.retention,
                accessor := access.obstacle_forecasts.require(),
                values_of := lambda forecasts: forecasts,
                expected := [
                    data.planar_obstacle_poses(
                        x=x[np.newaxis], y=y[np.newaxis], heading=heading[np.newaxis]
                    )
                    for x, y, heading in poses
                ],
            )

        return [
            states(),
            controls(),
            trajectories(),
            samples_in_planner(),
            rollouts_in_planner(),
            risks(),
            obstacle_states(),
            obstacle_observations(),
            obstacle_forecasts(),
            risks_in_planner(),
            obstacle_forecasts_in_planner(),
        ]

    every_backend = backends.parametrize(
        ["create", "retention", "accessor", "values_of", "expected"],
        numpy=cases(
            data=data.numpy,
            model=model.numpy,
            types=types.numpy,
            obstacles=obstacles.numpy,
            planners=planners.numpy,
            costs=costs.numpy,
            collectors=collectors.numpy,
            create_mppi=create_mppi.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax,
            model=model.jax,
            types=types.jax,
            obstacles=obstacles.jax,
            planners=planners.jax,
            costs=costs.jax,
            collectors=collectors.jax,
            create_mppi=create_mppi.jax,
        ),
    )

    @every_backend
    def test_that_data_from_every_step_is_collected(
        self,
        create: Callable[[Retention], tuple[Any, Callable[[int], Any]]],
        retention: Any,
        accessor: SimulationDataAccessor[Sequence[Any], Any],
        values_of: Callable[[Sequence[Any]], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collector, collect = create(EveryStep())
        registry = CollectorRegistry.of(collector)

        for step in range(len(expected)):
            collect(step)

        assert np.allclose(values_of(registry.data(accessor)), expected)

    @every_backend
    def test_that_new_data_is_collected_in_registry_when_registry_data_was_previously_read(
        self,
        create: Callable[[Retention], tuple[Any, Callable[[int], Any]]],
        retention: Any,
        accessor: SimulationDataAccessor[Sequence[Any], Any],
        values_of: Callable[[Sequence[Any]], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collector, collect = create(EveryStep())
        registry = CollectorRegistry.of(collector)

        for step in range(len(expected)):
            collect(step)
            registry.data(accessor)

        assert np.allclose(values_of(registry.data(accessor)), expected)

    @every_backend
    def test_that_only_the_items_of_the_last_steps_are_kept(
        self,
        create: Callable[[Retention], tuple[Any, Callable[[int], Any]]],
        retention: Any,
        accessor: SimulationDataAccessor[Sequence[Any], Any],
        values_of: Callable[[Sequence[Any]], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collector, collect = create(retention.last(steps=2))

        for step in range(3):
            collect(step)

        assert np.allclose(values_of(collector.tail(steps=3)), expected[1:])

    @every_backend
    def test_that_latest_returns_the_item_of_the_last_step(
        self,
        create: Callable[[Retention], tuple[Any, Callable[[int], Any]]],
        retention: Any,
        accessor: SimulationDataAccessor[Sequence[Any], Any],
        values_of: Callable[[Sequence[Any]], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collector, collect = create(retention.last(steps=2))

        for step in range(3):
            collect(step)

        assert np.allclose(values_of([collector.latest()]), expected[2:])

    @every_backend
    def test_that_the_item_of_a_dropped_step_is_released(
        self,
        create: Callable[[Retention], tuple[Any, Callable[[int], Any]]],
        retention: Any,
        accessor: SimulationDataAccessor[Sequence[Any], Any],
        values_of: Callable[[Sequence[Any]], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collector, collect = create(retention.last(steps=1))
        collect(0)
        item = memory.weak_reference(collector.latest())

        collect(1)

        assert item.is_released()


class test_that_collected_samples_are_released_when_the_planner_is_no_longer_used:
    @staticmethod
    def cases(planners, costs, collectors) -> Sequence[tuple]:
        return [
            (
                create := lambda: planners.stepping_with_sampler(
                    costs.energy(), decorate=collectors.samples.decorating
                ),
            )
        ]

    @backends.parametrize(
        ["create"],
        numpy=cases(
            planners=planners.numpy, costs=costs.numpy, collectors=collectors.numpy
        ),
        jax=lambda cases=cases: cases(
            planners=planners.jax, costs=costs.jax, collectors=collectors.jax
        ),
    )
    def test(self, create: Callable[[], Any]) -> None:
        planner = create()
        planner.step()
        samples = memory.weak_reference(planner.sampler.latest())

        del planner

        assert samples.is_released()
