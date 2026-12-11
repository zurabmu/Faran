from typing import Any, Sequence, Callable

from faran import (
    CollectorRegistry,
    Mppi,
    ObstacleStateObserver,
    StateSequence,
    NoCollectedDataWarning,
    collectors,
    access,
    types,
    model,
    obstacles,
    mppi as create_mppi,
)
from faran.collectors import Retention

from numtypes import array

import numpy as np

from tests.dsl import stubs, costs, planners, memory, mppi as data
from pytest import MarkDecorator, mark, warns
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


class test_that_collector_registry_returns_only_steps_that_every_collector_retained:
    @staticmethod
    def cases(data, collectors) -> Sequence[tuple]:
        nominal_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
        states = [
            data.state(array([position], shape=(D_x := 1,)))
            for position in [1.0, 2.0, 3.0]
        ]
        obstacle_states = [
            data.planar_obstacle_poses_for_time_step(
                x=np.random.rand(K := 2), y=np.random.rand(K)
            )
            for _ in range(2)
        ]
        mppi = collectors.states.decorating(
            stubs.Mppi.create(), retention=collectors.retention.last(steps=2)
        )
        observer = collectors.obstacle_states.decorating(
            stubs.ObstacleStateObserver.create(),
            retention=collectors.retention.last(steps=2),
        )

        def plan_and_observe() -> None:
            for state in states:
                mppi.step(
                    temperature=1.0, nominal_input=nominal_input, initial_state=state
                )

            for obstacle_states_for_step in obstacle_states:
                observer.observe(obstacle_states_for_step)

        return [
            (
                registry := collectors.registry(observer, mppi),
                collect := plan_and_observe,
                expected_states := [states[1]],
                expected_obstacle_states := [obstacle_states[1]],
            ),
        ]

    @backends.parametrize(
        ["registry", "collect", "expected_states", "expected_obstacle_states"],
        numpy=cases(data=data.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(data=data.jax, collectors=collectors.jax),
    )
    def test[StateT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        collect: Callable[[], None],
        expected_states: Sequence[StateT],
        expected_obstacle_states: Sequence[ObstacleStatesForTimeStepT],
    ) -> None:
        collect()

        assert np.allclose(registry.data(access.states.require()), expected_states)
        assert np.allclose(
            registry.data(access.obstacle_states.require()), expected_obstacle_states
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
        data,
        model,
        types,
        obstacles,
        planners,
        costs,
        collectors,
        create_mppi,
        retention,
    ) -> Sequence[tuple]:
        def states() -> tuple:
            mppi = collectors.states.decorating(
                stubs.Mppi.create(), retention=retention
            )
            nominal_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            positions = [1.0, 2.0, 3.0]

            return (
                registry := collectors.registry(mppi),
                collector := mppi,
                collect := lambda step: mppi.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=data.state(
                        array([positions[step]], shape=(D_x := 1,))
                    ),
                ),
                read := lambda registry: registry.data(access.states.require()),
                expected := [[1.0], [2.0], [3.0]],
            )

        def controls() -> tuple:
            mppi = collectors.controls.decorating(
                stubs.Mppi.create(), retention=retention
            )
            state = data.state(array([0.0], shape=(D_x := 1,)))
            inputs = [
                data.control_input_sequence(np.random.rand(T := 3, D_u := 2))
                for _ in range(3)
            ]

            return (
                registry := collectors.registry(mppi),
                collector := mppi,
                collect := lambda step: mppi.step(
                    temperature=1.0, nominal_input=inputs[step], initial_state=state
                ),
                read := lambda registry: [
                    it.optimal for it in registry.data(access.controls.require())
                ],
                expected := inputs,
            )

        def trajectories() -> tuple:
            mppi = collectors.trajectories.decorating(
                stubs.Mppi.create(),
                model=model.integrator.dynamical(time_step_size=0.1),
                retention=retention,
            )
            no_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            initial_states = [1.0, 2.0, 3.0]

            return (
                registry := collectors.registry(mppi),
                collector := mppi,
                collect := lambda step: mppi.step(
                    temperature=1.0,
                    nominal_input=no_input,
                    initial_state=data.state(
                        array([initial_states[step]], shape=(D_x := 1,))
                    ),
                ),
                read := lambda registry: [
                    (it.optimal, it.nominal)
                    for it in registry.data(access.trajectories.require())
                ],
                expected := [
                    (np.full((T, 1), state), np.full((T, 1), state))
                    for state in initial_states
                ],
            )

        def rollouts_in_planner() -> tuple:
            sampler = collectors.samples.decorating(
                stubs.Sampler.returns(
                    data.control_input_batch(np.ones((T := 3, D_u := 1, M := 2))),
                    when_nominal_input_is=(
                        nominal_input := data.control_input_sequence(np.zeros((T, D_u)))
                    ),
                )
            )
            integrator = model.integrator.dynamical(time_step_size=(dt := 0.1))
            planner = collectors.rollouts.decorating(
                create_mppi.base(
                    model=integrator, cost_function=costs.energy(), sampler=sampler
                ),
                model=integrator,
                samples=sampler,
                retention=retention,
            )
            initial_states = [
                data.state(array([x_1 := 1.0], shape=(D_x := 1,))),
                data.state(array([x_2 := 2.0], shape=(D_x,))),
                data.state(array([x_3 := 3.0], shape=(D_x,))),
            ]

            return (
                registry := collectors.registry(planner),
                collector := planner,
                collect := lambda step: planner.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=initial_states[step],
                ),
                read := lambda registry: registry.data(access.rollouts.require()),
                expected := [
                    np.full((T, D_x, M), [[[x + dt]], [[x + 2 * dt]], [[x + 3 * dt]]])
                    for x in [x_1, x_2, x_3]
                ],
            )

        def risks() -> tuple:
            metric = collectors.risk.decorating(
                stubs.RiskMetric.returns(risk := np.random.rand(T := 3, M := 4)),
                retention=retention,
            )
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

            return (
                registry := collectors.registry(metric),
                collector := metric,
                collect := lambda step: metric.compute(
                    cost_function,
                    states=states,
                    obstacle_states=obstacle_states,
                    sampler=sampler,
                ),
                read := lambda registry: registry.data(access.risks.require()),
                expected := [risk, risk, risk],
            )

        def obstacle_states() -> tuple:
            observer = collectors.obstacle_states.decorating(
                stubs.ObstacleStateObserver.create(), retention=retention
            )
            x, y = np.random.rand(T := 3, K := 2), np.random.rand(T, K)

            return (
                registry := collectors.registry(observer),
                collector := observer,
                collect := lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                ),
                read := lambda registry: registry.data(
                    access.obstacle_states.require()
                ),
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_observations() -> tuple:
            observer = collectors.obstacle_observations.decorating(
                stubs.ObstacleStateObserver.create(), retention=retention
            )
            x, y = np.random.rand(T := 3, K := 2), np.random.rand(T, K)

            return (
                registry := collectors.registry(observer),
                collector := observer,
                collect := lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                ),
                read := lambda registry: registry.data(
                    access.obstacle_observations.require()
                ),
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_forecasts() -> tuple:
            provider = collectors.obstacle_forecasts.decorating(
                stubs.ObstacleStateProvider.returns(
                    forecast := data.planar_obstacle_poses(
                        x=np.random.rand(T := 3, K := 2), y=np.random.rand(T, K)
                    )
                ),
                retention=retention,
            )

            return (
                registry := collectors.registry(provider),
                collector := provider,
                collect := lambda step: provider(),
                read := lambda registry: registry.data(
                    access.obstacle_forecasts.require()
                ),
                expected := [forecast, forecast, forecast],
            )

        def risks_in_planner() -> tuple:
            metric = collectors.risk.decorating(
                stubs.RiskMetric.returns(risk := np.random.rand(T := 3, M := 2)),
                retention=retention,
            )
            step_planner = planners.stepping_with(
                stubs.RiskComputingCostFunction.wrapping(
                    costs.energy(), computing_risk_with=metric
                )
            )

            return (
                registry := collectors.registry(metric),
                collector := metric,
                collect := lambda step: step_planner(),
                read := lambda registry: registry.data(access.risks.require()),
                expected := [risk, risk, risk],
            )

        def obstacle_forecasts_in_planner() -> tuple:
            provider = obstacles.provider.predicting(
                predictor=stubs.EchoingObstacleMotionPredictor.create(),
                history=types.obstacle_states_running_history.empty(
                    creator=types.planar_obstacle_poses,
                    horizon=1,
                    obstacle_count=(K := 2),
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
            poses = [np.random.rand(D_o := 3, K) for _ in range(3)]
            observations = [
                data.planar_obstacle_poses_for_time_step(x=x, y=y, heading=heading)
                for x, y, heading in poses
            ]

            def observe_and_step(step: int) -> None:
                provider.observe(observations[step])
                step_planner()

            return (
                registry := collectors.registry(forecasts),
                collector := forecasts,
                collect := observe_and_step,
                read := lambda registry: registry.data(
                    access.obstacle_forecasts.require()
                ),
                expected := [
                    data.planar_obstacle_poses(
                        x=x[np.newaxis], y=y[np.newaxis], heading=heading[np.newaxis]
                    )
                    for x, y, heading in poses
                ],
            )

        def samples_in_planner() -> tuple:
            planner = planners.stepping_with_sampler(
                costs.energy(),
                decorate=lambda sampler: collectors.samples.decorating(
                    sampler, retention=retention
                ),
            )

            return (
                registry := collectors.registry(planner.sampler),
                collector := planner.sampler,
                collect := lambda step: planner.step(),
                read := lambda registry: registry.data(access.samples.require()),
                expected := [planner.samples, planner.samples, planner.samples],
            )

        return [
            states(),
            controls(),
            trajectories(),
            rollouts_in_planner(),
            risks(),
            obstacle_states(),
            obstacle_observations(),
            obstacle_forecasts(),
            risks_in_planner(),
            obstacle_forecasts_in_planner(),
            samples_in_planner(),
        ]

    @staticmethod
    def every_backend(
        *, retention: Callable[[Any], Retention], cases=cases
    ) -> MarkDecorator:
        return backends.parametrize(
            ["registry", "collector", "collect", "read", "expected"],
            numpy=cases(
                data=data.numpy,
                model=model.numpy,
                types=types.numpy,
                obstacles=obstacles.numpy,
                planners=planners.numpy,
                costs=costs.numpy,
                collectors=collectors.numpy,
                create_mppi=create_mppi.numpy,
                retention=retention(collectors.numpy.retention),
            ),
            jax=lambda: cases(
                data=data.jax,
                model=model.jax,
                types=types.jax,
                obstacles=obstacles.jax,
                planners=planners.jax,
                costs=costs.jax,
                collectors=collectors.jax,
                create_mppi=create_mppi.jax,
                retention=retention(collectors.jax.retention),
            ),
        )

    @every_backend(retention=lambda retention: retention.every_step())
    def test_that_data_from_every_step_is_collected(
        self,
        registry: CollectorRegistry,
        collector: Any,
        collect: Callable[[int], Any],
        read: Callable[[CollectorRegistry], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(registry), expected)

    @every_backend(retention=lambda retention: retention.every_step())
    def test_that_new_data_is_collected_in_registry_when_registry_data_was_previously_read(
        self,
        registry: CollectorRegistry,
        collector: Any,
        collect: Callable[[int], Any],
        read: Callable[[CollectorRegistry], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        for step in range(len(expected)):
            collect(step)
            read(registry)

        assert np.allclose(read(registry), expected)

    @every_backend(retention=lambda retention: retention.last(steps=2))
    def test_that_only_data_from_the_last_steps_is_retained(
        self,
        registry: CollectorRegistry,
        collector: Any,
        collect: Callable[[int], Any],
        read: Callable[[CollectorRegistry], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(registry), expected[-2:])

    @every_backend(retention=lambda retention: retention.last(steps=1))
    def test_that_the_item_of_a_discarded_step_is_released(
        self,
        registry: CollectorRegistry,
        collector: Any,
        collect: Callable[[int], Any],
        read: Callable[[CollectorRegistry], Sequence[Any]],
        expected: Sequence[Any],
    ) -> None:
        collect(0)
        item = memory.weak_reference(collector.latest())

        collect(1)

        assert item.is_released()


class test_that_a_collector_returns_the_items_of_the_retained_steps:
    @staticmethod
    def cases(data, collectors) -> Sequence[tuple]:
        nominal_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))

        def state_collector(*, retention: Retention, positions: Sequence[float]) -> Any:
            mppi = collectors.states.decorating(
                stubs.Mppi.create(), retention=retention
            )

            for position in positions:
                mppi.step(
                    temperature=1.0,
                    nominal_input=nominal_input,
                    initial_state=data.state(array([position], shape=(D_x := 1,))),
                )

            return mppi

        return [(state_collector, retention := collectors.retention)]

    every_backend = backends.parametrize(
        ["state_collector", "retention"],
        numpy=cases(data=data.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(data=data.jax, collectors=collectors.jax),
    )

    @every_backend
    def test_that_head_returns_the_items_of_the_first_retained_steps(
        self, state_collector: Callable[..., Any], retention: Any
    ) -> None:
        collector = state_collector(
            retention=retention.last(steps=3), positions=[1.0, 2.0, 3.0, 4.0]
        )

        assert np.allclose(collector.head(steps=2), [[2.0], [3.0]])

    @every_backend
    def test_that_tail_returns_the_items_of_the_last_retained_steps(
        self, state_collector: Callable[..., Any], retention: Any
    ) -> None:
        collector = state_collector(
            retention=retention.last(steps=3), positions=[1.0, 2.0, 3.0, 4.0]
        )

        assert np.allclose(collector.tail(steps=2), [[3.0], [4.0]])

    @every_backend
    def test_that_latest_returns_the_item_of_the_last_step(
        self, state_collector: Callable[..., Any], retention: Any
    ) -> None:
        collector = state_collector(
            retention=retention.last(steps=3), positions=[1.0, 2.0, 3.0, 4.0]
        )

        assert np.allclose(collector.latest(), [4.0])

    @every_backend
    def test_that_count_includes_discarded_steps(
        self, state_collector: Callable[..., Any], retention: Any
    ) -> None:
        collector = state_collector(
            retention=retention.last(steps=3), positions=[1.0, 2.0, 3.0, 4.0]
        )

        assert collector.count == 4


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
